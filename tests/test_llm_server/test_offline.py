from __future__ import annotations

import os

import pytest
from llm_server.engines.hf_engine import _require_local_path


class TestRequireLocalPath:
    def test_accepts_existing_directory(self, tmp_path):
        _require_local_path(str(tmp_path))

    def test_rejects_missing_path(self, tmp_path):
        with pytest.raises(ValueError, match="只加载本地权重"):
            _require_local_path(str(tmp_path / "absent"))

    def test_rejects_hub_repo_id(self):
        with pytest.raises(ValueError, match="只加载本地权重"):
            _require_local_path("Qwen/Qwen3-4B")

    def test_rejects_hub_repo_id_with_tag(self):
        with pytest.raises(ValueError, match="只加载本地权重"):
            _require_local_path("openai/gsm8k")

    def test_error_message_names_the_offending_path(self, tmp_path):
        missing = tmp_path / "Qwen3-4B"
        with pytest.raises(ValueError, match="Qwen3-4B"):
            _require_local_path(str(missing))

    def test_relative_path_that_resolves_is_still_rejected(self):
        with pytest.raises(ValueError):
            _require_local_path("Qwen/Qwen3-4B/")


class TestNoImplicitDownload:
    def test_from_pretrained_is_called_with_local_files_only(self, monkeypatch):
        """HFEngine 不得隐式从 Hub 拉权重。"""
        import llm_server.engines.hf_engine as module

        captured: dict[str, object] = {}

        class _Tokenizer:
            pad_token = "<pad>"
            eos_token = "<eos>"
            pad_token_id = 0
            eos_token_id = 1

            def encode(self, text, add_special_tokens=False):
                return list(range(len(text)))

            def __call__(self, *_args, **_kwargs):
                raise AssertionError("generate 不该被本用例触")

        def fake_tokenizer(path, **kwargs):
            captured["tokenizer_path"] = path
            captured["tokenizer_kwargs"] = kwargs
            return _Tokenizer()

        monkeypatch.setattr(module, "_require_local_path", lambda _p: None)
        monkeypatch.setattr(module.AutoTokenizer, "from_pretrained", staticmethod(fake_tokenizer))

        def fail_model(*_args, **kwargs):
            captured["model_kwargs"] = kwargs
            raise RuntimeError("stop here")

        monkeypatch.setattr(module.AutoModelForCausalLM, "from_pretrained", fail_model)

        engine = module.HFEngine()
        engine._model_path = os.getcwd()
        with pytest.raises(RuntimeError, match="stop here"):
            engine.load_model()

        assert captured["tokenizer_kwargs"]["local_files_only"] is True
        assert captured["model_kwargs"]["local_files_only"] is True


class TestDatasetOffline:
    """评测数据集不得自动下载（阶段 2 起生效，此处锁死设计约束）。"""

    def test_evaluator_does_not_import_download_helpers(self):
        import apps.evaluator  # noqa: F401  确保包可导入

        root = os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
        )
        evaluator_src = os.path.join(root, "apps", "evaluator", "src")
        offenders: list[str] = []
        for dirpath, _dirnames, filenames in os.walk(evaluator_src):
            for name in filenames:
                if not name.endswith(".py"):
                    continue
                path = os.path.join(dirpath, name)
                with open(path, encoding="utf-8") as handle:
                    text = handle.read()
                for forbidden in ("load_dataset", "snapshot_download", "hf_hub_download"):
                    if forbidden in text:
                        offenders.append(f"{path}: {forbidden}")
        assert offenders == []


@pytest.mark.parametrize("repo_id", ["Qwen/Qwen3-4B", "meta-llama/Llama-3-8B"])
def test_repo_ids_never_resolve(repo_id: str):
    with pytest.raises(ValueError):
        _require_local_path(repo_id)


def test_windows_weight_reader_uses_pread_and_restores_on_failure(monkeypatch, tmp_path):
    import safetensors.torch as st
    import torch
    import transformers.modeling_utils as mu
    from llm_server.engines import hf_engine
    monkeypatch.setattr(hf_engine.platform, 'system', lambda: 'Windows')
    shard=tmp_path/'model.safetensors'
    st.save_file({'weight':torch.arange(8)},str(shard))
    original=mu.safe_open
    original_st=st.safe_open
    seen=[]
    def tracked(filename,framework,device='cpu',*,backend='mmap'):
        seen.append(backend)
        return original(filename,framework=framework,device=device,backend=backend)
    monkeypatch.setattr(mu,'safe_open',tracked)
    with pytest.raises(RuntimeError,match='test'):
        with hf_engine.windows_weight_reader():
            with mu.safe_open(str(shard),framework='pt') as handle:
                assert handle.get_slice('weight')[:].tolist()==list(range(8))
            assert st.load_file(str(shard))['weight'].tolist()==list(range(8))
            raise RuntimeError('test')
    assert seen==['pread','pread']
    assert mu.safe_open is tracked and st.safe_open is original_st


def test_linux_weight_reader_keeps_native_backend(monkeypatch):
    import transformers.modeling_utils as mu
    from llm_server.engines import hf_engine
    monkeypatch.setattr(hf_engine.platform,'system',lambda:'Linux')
    original=mu.safe_open
    with hf_engine.windows_weight_reader():
        assert mu.safe_open is original
