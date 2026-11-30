"""启动脚本的契约测试：确保两个平台的脚本与 openeval 命令保持一致。

不实际启动服务，只校验脚本内容与可执行位。
"""

from __future__ import annotations

import os
import re
import stat
import subprocess
from pathlib import Path

import pytest
from common.registry import SERVICES, repo_root

ROOT = repo_root()
BAT = ROOT / "start.bat"
SH = ROOT / "start.sh"


class TestScriptsExist:
    def test_both_platforms_provided(self) -> None:
        assert BAT.is_file(), "缺少 Windows 启动脚本 start.bat"
        assert SH.is_file(), "缺少 Linux 启动脚本 start.sh"

    def test_sh_has_shebang(self) -> None:
        assert SH.read_text(encoding="utf-8").startswith("#!/usr/bin/env bash")

    def test_sh_is_executable_in_index(self) -> None:
        """git index 里的可执行位。

        Windows 检出后本地文件没有执行位，属正常；可执行位必须已提交进
        index，否则 Linux 克隆后无法直接 ``./start.sh``。
        """
        import subprocess

        result = subprocess.run(
            ["git", "ls-files", "-s", "start.sh"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.stdout.strip(), "start.sh 未被 git 跟踪"
        mode = result.stdout.split()[0]
        assert mode == "100755", f"start.sh 的可执行位未提交（当前 {mode}）"

    @pytest.mark.skipif(os.name == "nt", reason="Windows 检出无执行位")
    def test_sh_is_executable_locally(self) -> None:
        assert SH.stat().st_mode & stat.S_IXUSR

    def test_sh_uses_lf_line_endings(self) -> None:
        """CRLF 会导致 Linux 上 shebang 失效。"""
        raw = SH.read_bytes()
        assert b"\r\n" not in raw, "start.sh 必须使用 LF 换行"

    def test_scripts_are_not_ignored(self) -> None:
        ignore = (ROOT / ".gitignore").read_text(encoding="utf-8")
        assert "start.bat" not in ignore
        assert "start.sh" not in ignore


class TestScriptsInvokeOpeneval:
    def test_bat_calls_openeval(self) -> None:
        text = BAT.read_text(encoding="utf-8")
        assert "uv run --frozen --all-packages openeval" in text

    def test_sh_calls_openeval(self) -> None:
        text = SH.read_text(encoding="utf-8")
        assert "uv run --frozen --all-packages openeval" in text

    def test_bat_forwards_arguments(self) -> None:
        assert re.search(r"uv run --frozen --all-packages openeval %\*",
                         BAT.read_text(encoding="utf-8"))

    def test_sh_forwards_arguments(self) -> None:
        assert re.search(r'exec uv run --frozen --all-packages openeval "\$@"',
                         SH.read_text(encoding="utf-8"))

    def test_sh_uses_exec_for_signal_forwarding(self) -> None:
        """必须用 exec，否则 Ctrl+C 不会传给守护进程。"""
        assert "exec uv run" in SH.read_text(encoding="utf-8")


class TestScriptsCheckUv:
    def test_bat_detects_missing_uv(self) -> None:
        text = BAT.read_text(encoding="utf-8")
        assert "where uv" in text
        assert "errorlevel 1" in text

    def test_sh_detects_missing_uv(self) -> None:
        text = SH.read_text(encoding="utf-8")
        assert "command -v uv" in text

    def test_sh_strict_mode(self) -> None:
        assert "set -euo pipefail" in SH.read_text(encoding="utf-8")


class TestScriptsAnchorToRepoRoot:
    def test_bat_cd_to_script_dir(self) -> None:
        assert 'cd /d "%~dp0"' in BAT.read_text(encoding="utf-8")

    def test_sh_cd_to_script_dir(self) -> None:
        assert 'cd "$(dirname "$0")"' in SH.read_text(encoding="utf-8")


class TestScriptsDocumentEveryServiceFlag:
    @pytest.mark.parametrize("text_source", [BAT, SH], ids=["bat", "sh"])
    def test_all_flags_documented(self, text_source: Path) -> None:
        text = text_source.read_text(encoding="utf-8")
        for spec in SERVICES.values():
            assert spec.flag in text, f"{text_source.name} 未提及 {spec.flag}"

    @pytest.mark.parametrize("text_source", [BAT, SH], ids=["bat", "sh"])
    def test_all_ports_documented(self, text_source: Path) -> None:
        text = text_source.read_text(encoding="utf-8")
        for spec in SERVICES.values():
            assert str(spec.port) in text, f"{text_source.name} 未提及 {spec.label} 端口"


class TestNoLegacyEntryPoint:
    """start.py 已在重构中删除，脚本不得再引用它。"""

    @pytest.mark.parametrize("text_source", [BAT, SH], ids=["bat", "sh"])
    def test_does_not_reference_start_py(self, text_source: Path) -> None:
        assert "start.py" not in text_source.read_text(encoding="utf-8")


class TestNoNestedStartScript:
    def test_scripts_are_at_repo_root(self) -> None:
        for script in (BAT, SH):
            assert script.parent == ROOT

    def test_script_names_are_distinct(self) -> None:
        assert BAT.name != SH.name
        assert BAT.suffix == ".bat"
        assert SH.suffix == ".sh"


class TestDocsMentionScripts:
    def test_readme_and_docs_mention_both(self) -> None:
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        assert "start.bat" in readme
        assert "start.sh" in readme

        cli_doc = (ROOT / "docs" / "cli.md").read_text(encoding="utf-8")
        assert "start.bat" in cli_doc
        assert "start.sh" in cli_doc


def test_scripts_are_not_python() -> None:
    """避免脚本被 ruff 当作 Python 扫描。"""
    assert not BAT.name.endswith(".py")
    assert not SH.name.endswith(".py")
    assert os.sep in str(ROOT)


@pytest.mark.skipif(os.name != "nt", reason="Windows cmd 启动验收")
@pytest.mark.parametrize("disable_autorun", [False, True])
@pytest.mark.parametrize("codepage", [936, 65001])
def test_bat_quoted_launch_from_other_directory(
    tmp_path: Path, disable_autorun: bool, codepage: int,
) -> None:
    """覆盖资源管理器式带引号调用及继承/禁用 AutoRun 两种入口。"""
    flags = "/d" if disable_autorun else ""
    command = (f'"{os.environ["COMSPEC"]}" {flags} /s /c '
               f'"chcp {codepage} >nul & call "{BAT}" --help"')
    result = subprocess.run(command, cwd=tmp_path, capture_output=True, timeout=30,
                            check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert b"usage: openeval" in result.stdout
    assert result.stderr == b"", result.stderr
    assert b"recursion" not in result.stdout.lower() + result.stderr.lower()


@pytest.mark.skipif(os.name != "nt", reason="Windows cmd 递归保护")
def test_bat_blocks_recursive_entry_before_setlocal(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["OPE_START_BAT_ACTIVE"] = "1"
    command = f'"{os.environ["COMSPEC"]}" /d /s /c ""{BAT}" --help"'
    result = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True,
                            input=b"\r\n", timeout=10, check=False)
    assert result.returncode == 1
    assert b"Recursive start.bat invocation blocked" in result.stdout
    assert b"Maximum setlocal" not in result.stdout + result.stderr


def test_bat_is_crlf_without_bom() -> None:
    raw = BAT.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    assert b"\n" not in raw.replace(b"\r\n", b"")
    assert raw.isascii(), "切换代码页的批处理必须保持 ASCII，避免注释被误解析为命令"
