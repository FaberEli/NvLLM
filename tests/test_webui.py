"""Tests for the WebUI (0.10.0 model: the page is served by the resident service).

The WebUI used to be a separate process on its own port (8024) that proxied
the service. Since 0.10.0 the **service itself** serves the page on its own
port, so there is no second process and no proxy layer:

* `GET /` returns the single-file page,
* `nvllm webui` prints (and optionally opens) that URL.

No real service needed: the page loader and the CLI helper are pure, and the
route is checked with the TestClient fixture.
"""
from __future__ import annotations

import pytest

from nvllm_service import cli, webui


# ---- the page ------------------------------------------------------------------


def test_page_html_is_the_single_file_ui():
    html = webui.page_html()
    assert html is not None
    assert "NvLLM" in html
    # the control surfaces (parallel to the TUI menu; 0.11.0: 组件 + 日志)
    for label in ("仪表盘", "模型", "下载模型", "镜像站", "组件", "日志"):
        assert label in html
    # no external assets — it must work offline
    assert "<script src=" not in html
    assert "http://" not in html.split("<script")[0]


def test_page_html_components_and_logs_surfaces():
    """0.11.0: the WebUI carries a 组件 tab (replacing 引擎) and a 日志 tab
    (parity with the TUI) — both wired to the same /api/* endpoints."""
    html = webui.page_html()
    assert "view-components" in html and "view-logs" in html
    assert "/api/components" in html
    assert "/api/components/install" in html
    assert "/api/components/jobs" in html
    assert "/api/logs" in html
    # the 0.10.0 engine panel is gone
    assert "view-engine" not in html
    assert "/api/engine" not in html
    assert "engine-pull" not in html


def test_page_html_missing_file_returns_none(monkeypatch, tmp_path):
    monkeypatch.setattr(webui, "PAGE_FILE", tmp_path / "nope.html")
    assert webui.page_html() is None


def test_service_serves_the_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "仪表盘" in r.text


def test_service_endpoint_reports_the_lifecycle(client):
    r = client.get("/api/service")
    assert r.status_code == 200
    body = r.json()
    assert body["up"] is True
    assert "version" in body
    assert "service" in body and "components" in body
    assert body["components"]["venv"]


# ---- the CLI entry -------------------------------------------------------------


def test_cmd_webui_prints_the_url(monkeypatch, capsys):
    monkeypatch.setattr(webui, "is_up", lambda port=None, timeout=2.0: True)
    rc = webui.cmd_webui([])
    out = capsys.readouterr().out
    assert rc == 0
    assert "http://127.0.0.1:8004/" in out
    assert "服务已就绪" in out


def test_cmd_webui_reports_a_stopped_service(monkeypatch, capsys):
    monkeypatch.setattr(webui, "is_up", lambda port=None, timeout=2.0: False)
    rc = webui.cmd_webui([])
    out = capsys.readouterr().out
    assert rc == 1
    assert "服务未运行" in out
    assert "nvllm start" in out


def test_cmd_webui_honors_port(monkeypatch, capsys):
    monkeypatch.setattr(webui, "is_up", lambda port=None, timeout=2.0: True)
    assert webui.cmd_webui(["--port", "9999"]) == 0
    assert "http://127.0.0.1:9999/" in capsys.readouterr().out


def test_cmd_webui_open_uses_the_browser(monkeypatch, capsys):
    monkeypatch.setattr(webui, "is_up", lambda port=None, timeout=2.0: True)
    opened: list = []
    import webbrowser

    monkeypatch.setattr(webbrowser, "open", lambda url: opened.append(url))
    assert webui.cmd_webui(["--open"]) == 0
    assert opened and opened[0].startswith("http://127.0.0.1:")


def test_cmd_webui_help(capsys):
    assert webui.cmd_webui(["help"]) == 0
    out = capsys.readouterr().out
    assert "nvllm webui" in out
    assert "--open" in out


def test_cmd_webui_unknown_option(capsys):
    rc = webui.cmd_webui(["--nope"])
    assert rc == 2
    assert "unknown webui option" in capsys.readouterr().err


def test_cmd_webui_bad_port(capsys):
    rc = webui.cmd_webui(["--port", "abc"])
    assert rc == 2
    assert "--port needs a number" in capsys.readouterr().err


def test_cli_webui_command(monkeypatch, capsys):
    monkeypatch.setattr(webui, "is_up", lambda port=None, timeout=2.0: True)
    rc = cli.main(["webui"])
    assert rc == 0
    assert "http://127.0.0.1:8004/" in capsys.readouterr().out


def test_cli_webui_is_in_the_help(capsys):
    assert cli.main(["help"]) == 0
    out = capsys.readouterr().out
    assert "nvllm webui" in out
    assert "nvllm tui" in out
