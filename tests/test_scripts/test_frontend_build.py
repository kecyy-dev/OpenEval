from __future__ import annotations

from scripts.ensure_frontend import ensure_frontend, source_digest


def test_build_only_when_missing_or_source_changes(tmp_path, monkeypatch):
    frontend = tmp_path
    (frontend / "src").mkdir()
    source = frontend / "src/App.vue"
    source.write_text("first", encoding="utf-8")
    vite = frontend / "node_modules/vite/bin/vite.js"
    vite.parent.mkdir(parents=True)
    vite.touch()
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        assets = frontend / "dist/assets"
        assets.mkdir(parents=True, exist_ok=True)
        (frontend / "dist/index.html").write_text("built")
        (assets / "app.js").write_text("built")

    monkeypatch.setattr("scripts.ensure_frontend.shutil.which", lambda name: name)
    monkeypatch.setattr("scripts.ensure_frontend.subprocess.run", run)
    ensure_frontend(frontend)
    assert len(calls) == 2
    ensure_frontend(frontend)
    assert len(calls) == 2
    before = source_digest(frontend)
    source.write_text("changed", encoding="utf-8")
    assert source_digest(frontend) != before
    ensure_frontend(frontend)
    assert len(calls) == 4
