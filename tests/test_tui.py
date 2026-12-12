"""Tests for the TUI (terminal control interface).

No live server: the two HTTP seams (tui._get_json / tui._post_json) are
monkeypatched with a fake router, and the daemon calls are stubbed — so the
suite stays fast, offline and GPU-free.
"""
from __future__ import annotations

import httpx
import pytest

from nvllm_service import tui


class Fake:
    """A fake HTTP router: path -> payload (or an exception to raise)."""

    def __init__(self, routes: dict) -> None:
        self.routes = routes
        self.posts: list = []

    def get(self, path: str):
        payload = self.routes.get(path)
        if payload is None:
            raise httpx.HTTPError(f"404 {path}")
        if isinstance(payload, Exception):
            raise payload
        return payload

    def post(self, path: str, body: dict | None = None):
        self.posts.append((path, body or {}))
        payload = self.routes.get(path)
        if payload is None:
            raise httpx.HTTPError(f"404 {path}")
        if isinstance(payload, Exception):
            raise payload
        return payload


@pytest.fixture()
def fake(monkeypatch):
    f = Fake({"/api/doctor": _doctor()})
    monkeypatch.setattr(tui, "_get_json", lambda url, path, timeout=10.0: f.get(path))
    monkeypatch.setattr(tui, "_post_json",
                        lambda url, path, body=None, timeout=30.0: f.post(path, body))
    return f


def _doctor():
    return {
        "version": "0.10.0",
        "settings": {"port": 8004, "hub_root": "/hub", "logs_dir": "/logs"},
        "models": {"total": 3, "supported": 2, "decision": 1, "loaded": ["a/b:main"]},
        "workers": [{"name": "a/b:main", "state": "ready"}],
        "router": {"enabled": False},
        "gpu": {"name": "NVIDIA GB10"},
    }


# ---- the menu --------------------------------------------------------------------


def test_menu_content():
    m = tui.render_menu()
    for line in ("1) 概览", "2) 模型", "3) 下载模型", "4) 镜像站",
                 "5) 引擎", "6) 日志", "7) 服务", "0) 退出"):
        assert line in m
    assert tui.BANNER.startswith("NvLLM TUI")


# ---- the loop --------------------------------------------------------------------


def test_quit(fake, capsys):
    assert tui.run_tui("http://x", in_fn=lambda p: "0") == 0
    assert "再见。" in capsys.readouterr().out


def test_invalid_choice(fake, capsys):
    answers = iter(["9", "0"])
    rc = tui.run_tui("http://x", in_fn=lambda p: next(answers))
    out = capsys.readouterr().out
    assert rc == 0
    assert "无效选择" in out


def test_unreachable_service(fake, capsys):
    fake.routes["/api/doctor"] = httpx.ConnectError("refused")
    rc = tui.run_tui("http://x", in_fn=lambda p: "0")
    out = capsys.readouterr().out
    assert rc == 1
    assert "无法连接服务" in out
    assert "nvllm start" in out


def test_eof_exits_cleanly(fake):
    def boom(prompt: str) -> str:
        raise EOFError

    assert tui.run_tui("http://x", in_fn=boom) == 0


# ---- the screens -------------------------------------------------------------------


def test_overview_screen(fake, capsys):
    fake.routes["/api/doctor"] = _doctor()
    fake.routes["/api/hf/jobs"] = {"jobs": [
        {"repo": "acme/X", "revision": "main", "status": "running",
         "files_done": 3, "files_total": 9},
    ]}
    answers = iter(["1", "0"])
    tui.run_tui("http://x", in_fn=lambda p: next(answers))
    out = capsys.readouterr().out
    assert "0.10.0" in out
    assert "NVIDIA GB10" in out
    assert "acme/X" in out


def test_models_screen_and_unload(fake, capsys):
    fake.routes["/api/doctor"] = _doctor()
    fake.routes["/api/tags"] = {"models": [{"name": "acme/TinyLM:main", "size": 1024}]}
    fake.routes["/api/unload"] = {"status": "unloaded"}
    answers = iter(["2", "1", "2", "0"])
    tui.run_tui("http://x", in_fn=lambda p: next(answers))
    out = capsys.readouterr().out
    assert "acme/TinyLM:main" in out
    assert "已卸载 acme/TinyLM:main" in out
    assert ("/api/unload", {"model": "acme/TinyLM:main"}) in fake.posts


def test_pull_screen_success(fake, capsys):
    fake.routes["/api/doctor"] = _doctor()
    fake.routes["/api/hf/pull"] = {"id": "pull-1", "repo": "acme/X",
                                   "revision": "main", "endpoint": "https://hf-mirror.com",
                                   "source": "auto"}
    fake.routes["/api/hf/jobs/pull-1"] = {"id": "pull-1", "repo": "acme/X", "revision": "main",
                                          "status": "done", "files_done": 9, "files_total": 9}
    answers = iter(["3", "acme/X", "0"])
    rc = tui.run_tui("http://x", in_fn=lambda p: next(answers))
    out = capsys.readouterr().out
    assert rc == 0
    assert "完成: acme/X:main" in out
    assert ("/api/hf/pull", {"model": "acme/X"}) in fake.posts


def test_pull_screen_error(fake, capsys):
    fake.routes["/api/doctor"] = _doctor()
    fake.routes["/api/hf/pull"] = {"id": "pull-2", "repo": "acme/Y",
                                   "revision": "main", "endpoint": "https://huggingface.co",
                                   "source": "direct"}
    fake.routes["/api/hf/jobs/pull-2"] = {"id": "pull-2", "status": "error",
                                          "error": "404: model not found"}
    answers = iter(["3", "acme/Y", "0"])
    tui.run_tui("http://x", in_fn=lambda p: next(answers))
    assert "失败: 404: model not found" in capsys.readouterr().out


def test_mirror_screen_sets_auto(fake, capsys):
    fake.routes["/api/doctor"] = _doctor()
    fake.routes["/api/hf/config"] = {"mirror": "direct", "mirrors": ["https://hf-mirror.com"]}
    fake.routes["/api/hf/config"] = {"mirror": "direct", "mirrors": ["https://hf-mirror.com"]}
    answers = iter(["4", "1", "0", "0"])
    tui.run_tui("http://x", in_fn=lambda p: next(answers))
    out = capsys.readouterr().out
    assert "自动" in out or "auto" in out
    posted = [p for p in fake.posts if p[0] == "/api/hf/config"]
    assert posted and posted[-1][1]["mirror"] == "auto"


def test_mirror_screen_adds_a_mirror(fake, capsys):
    fake.routes["/api/doctor"] = _doctor()
    fake.routes["/api/hf/config"] = {"mirror": "auto", "mirrors": []}
    answers = iter(["4", "3", "https://mirror.example", "0", "0"])
    tui.run_tui("http://x", in_fn=lambda p: next(answers))
    posted = [p for p in fake.posts if p[0] == "/api/hf/config"]
    assert posted and "https://mirror.example" in posted[-1][1]["mirrors"]


def test_engine_screen_status_and_pull(fake, capsys):
    fake.routes["/api/doctor"] = _doctor()
    fake.routes["/api/engine"] = {"engine": {
        "root": "/root/engine", "venv": "/root/venv",
        "source": {"present": False, "path": "/root/engine/vllm", "ref": None, "commit": None},
        "installed": {"version": None, "python": None, "isolated": True},
    }}
    fake.routes["/api/engine/pull"] = {"id": "engine-1", "ref": "v0.31.0", "install": True}
    fake.routes["/api/engine/jobs/engine-1"] = {"id": "engine-1", "status": "done",
                                                 "phase": "done", "progress": "引擎就绪"}
    answers = iter(["5", "1", "v0.31.0", "0"])
    rc = tui.run_tui("http://x", in_fn=lambda p: next(answers))
    out = capsys.readouterr().out
    assert rc == 0
    assert "/root/engine" in out
    assert "引擎就绪" in out
    posted = [p for p in fake.posts if p[0] == "/api/engine/pull"]
    assert posted and posted[0][1] == {"ref": "v0.31.0", "install": True}


def test_logs_screen(fake, capsys):
    fake.routes["/api/doctor"] = _doctor()
    fake.routes["/api/logs"] = {"files": [{"name": "service.log", "bytes": 2048}]}
    fake.routes["/api/logs?name=service.log&lines=20"] = {
        "name": "service.log", "lines": ["line one", "line two"]}
    answers = iter(["6", "1", "0"])
    tui.run_tui("http://x", in_fn=lambda p: next(answers))
    out = capsys.readouterr().out
    assert "service.log" in out
    assert "line one" in out


def test_service_screen_drives_the_daemon(fake, monkeypatch, capsys):
    from nvllm_service import daemon

    calls: list = []
    monkeypatch.setattr(daemon, "service_status_data",
                        lambda: {"installed": True, "enabled": True, "active": True,
                                 "unit": "/u", "port": 8004, "url": "http://127.0.0.1:8004",
                                 "root": "/root"})
    monkeypatch.setattr(daemon, "service_start", lambda *a, **k: calls.append("start"))
    monkeypatch.setattr(daemon, "service_stop", lambda *a, **k: calls.append("stop"))
    monkeypatch.setattr(daemon, "service_restart", lambda *a, **k: calls.append("restart"))
    fake.routes["/api/doctor"] = _doctor()
    answers = iter(["7", "1", "2", "3", "0", "0"])
    tui.run_tui("http://x", in_fn=lambda p: next(answers))
    assert calls == ["start", "stop", "restart"]
