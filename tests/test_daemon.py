"""Tests for `nvllm daemon` (local systemd user service management).

No real systemd: the systemctl seam (``daemon._systemctl``) is monkeypatched,
and XDG_CONFIG_HOME / NVLLM_HOME are pointed at tmp dirs — CI-safe, like the
rest of the suite.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from nvllm_service import cli, daemon


@pytest.fixture()
def env(tmp_path: Path, monkeypatch):
    """Isolated XDG config dir + install root (with an install.json)."""
    xdg = tmp_path / "xdg"
    root = tmp_path / "nvllm"
    root.mkdir()
    (root / "install.json").write_text(json.dumps({"root": str(root), "port": 8004, "service": False}))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))
    monkeypatch.setenv("NVLLM_HOME", str(root))
    monkeypatch.delenv("NVLLM_PORT", raising=False)
    return {"xdg": xdg, "root": root}


def _fake_systemctl(calls: list, codes: dict | None = None):
    def fake(*args: str) -> subprocess.CompletedProcess:
        calls.append(args)
        code = (codes or {}).get(args, 0)
        out = {"is-enabled": "enabled", "is-active": "active"}.get(args[0], "")
        return subprocess.CompletedProcess(args, code, stdout=out, stderr="" if code == 0 else "no such unit")
    return fake


# ---- pure helpers --------------------------------------------------------------


def test_render_unit(env):
    u = daemon.render_unit(env["root"], 8004)
    assert f"ExecStart={env['root']}/venv/bin/nvllm serve --port 8004" in u
    assert "Restart=always" in u
    assert "NVLLM_WORKER_MAX_JOBS=2" in u
    assert "WantedBy=default.target" in u


def test_service_port_precedence(env, monkeypatch):
    assert daemon.service_port(env["root"]) == 8004  # from install.json
    (env["root"] / "install.json").unlink()
    monkeypatch.setenv("NVLLM_PORT", "9100")
    assert daemon.service_port(env["root"]) == 9100  # then $NVLLM_PORT
    monkeypatch.delenv("NVLLM_PORT")
    assert daemon.service_port(env["root"]) == 8004  # then the default


def test_service_port_tolerates_broken_install_json(env):
    (env["root"] / "install.json").write_text("not json")
    assert daemon.service_port(env["root"]) == 8004


# ---- install / uninstall -------------------------------------------------------


def test_install_writes_unit_but_does_not_start(env, monkeypatch, capsys):
    """0.10.0: installing does NOT start the service — `nvllm start` does."""
    calls: list = []
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl(calls))
    rc = daemon.install()
    out = capsys.readouterr().out
    assert rc == 0
    unit = daemon.unit_path()
    assert unit.exists()
    assert "nvllm serve --port 8004" in unit.read_text(encoding="utf-8")
    assert ("daemon-reload",) in calls
    assert ("enable", "--now", "nvllm") not in calls
    assert "nvllm start" in out
    # install.json reflects the outcome
    assert json.loads((env["root"] / "install.json").read_text())["service"] is True


def test_install_without_systemd(env, monkeypatch, capsys):
    monkeypatch.setattr(daemon, "_systemd_available", lambda: False)
    rc = daemon.install()
    assert rc == 1
    assert daemon.unit_path().exists()  # unit written, just not enable-able
    assert "nvllm serve" in capsys.readouterr().out


def test_uninstall_removes_unit(env, monkeypatch):
    calls: list = []
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl(calls))
    daemon.install()
    assert daemon.unit_path().exists()
    rc = daemon.uninstall()
    assert rc == 0
    assert not daemon.unit_path().exists()
    assert ("disable", "--now", "nvllm") in calls


def test_uninstall_when_absent_is_clean(env, capsys):
    rc = daemon.uninstall()
    assert rc == 0
    assert "nothing to remove" in capsys.readouterr().out


# ---- status ---------------------------------------------------------------------


def test_status_active(env, monkeypatch, capsys):
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl([]))
    daemon.install()
    capsys.readouterr()
    rc = daemon.status()
    out = capsys.readouterr().out
    assert rc == 0
    assert "enabled:  yes" in out
    assert "active:   active" in out


def test_status_not_installed(env, capsys):
    rc = daemon.status()
    out = capsys.readouterr().out
    assert rc == 1
    assert "nvllm daemon install" in out


# ---- the resident-service lifecycle (0.10.0) -------------------------------------
#
# nvllm start  -> enable --now   (autostart at boot + auto-restart after a crash)
# nvllm stop   -> disable --now  (cancels autostart and auto-restart)
# nvllm restart-> restart        (autostart / auto-restart untouched)


def test_service_start_enables_and_starts(env, monkeypatch, capsys):
    calls: list = []
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl(calls))
    daemon.install()
    calls.clear()
    rc = daemon.service_start()
    out = capsys.readouterr().out
    assert rc == 0
    assert ("enable", "--now", "nvllm") in calls
    assert "started" in out


def test_service_start_writes_the_unit_when_missing(env, monkeypatch):
    calls: list = []
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl(calls))
    assert not daemon.unit_path().exists()
    rc = daemon.service_start()
    assert rc == 0
    assert daemon.unit_path().exists()
    assert ("enable", "--now", "nvllm") in calls


def test_service_stop_disables_and_stops(env, monkeypatch, capsys):
    calls: list = []
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl(calls))
    daemon.install()
    calls.clear()
    rc = daemon.service_stop()
    out = capsys.readouterr().out
    assert rc == 0
    assert ("disable", "--now", "nvllm") in calls
    assert "stopped" in out
    assert "nvllm start" in out  # how to bring it back


def test_service_restart_does_not_touch_the_enabled_state(env, monkeypatch, capsys):
    calls: list = []
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl(calls))
    daemon.install()
    calls.clear()
    rc = daemon.service_restart()
    out = capsys.readouterr().out
    assert rc == 0
    assert ("restart", "nvllm") in calls
    assert ("enable", "--now", "nvllm") not in calls
    assert ("disable", "--now", "nvllm") not in calls
    assert "autostart" in out


def test_service_stop_without_a_unit_is_clean(env, monkeypatch, capsys):
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl([]))
    rc = daemon.service_stop()
    assert rc == 1
    assert "nothing to stop" in capsys.readouterr().out


def test_service_status_data_shape(env, monkeypatch):
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl([]))
    daemon.install()
    d = daemon.service_status_data()
    assert d["installed"] is True
    assert d["enabled"] is True
    assert d["active"] is True
    assert d["port"] == 8004
    assert d["url"] == "http://127.0.0.1:8004"


def test_service_status_data_when_not_installed(env, monkeypatch):
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl([]))
    d = daemon.service_status_data()
    assert d["installed"] is False
    assert d["enabled"] is False
    assert d["active"] is False


def test_cli_lifecycle_commands(env, monkeypatch, capsys):
    calls: list = []
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl(calls))
    daemon.install()
    calls.clear()
    assert cli.main(["start"]) == 0
    assert ("enable", "--now", "nvllm") in calls
    assert cli.main(["stop"]) == 0
    assert ("disable", "--now", "nvllm") in calls
    assert cli.main(["restart"]) == 0
    assert ("restart", "nvllm") in calls
    assert cli.main(["status"]) == 0


def test_cli_stop_with_a_model_points_at_unload(env, monkeypatch, capsys):
    calls: list = []
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl(calls))
    daemon.install()
    rc = cli.main(["stop", "acme/TinyLM"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "nvllm unload" in err
    assert ("disable", "--now", "nvllm") not in calls  # nothing was stopped


# ---- CLI dispatch ---------------------------------------------------------------


def test_cmd_daemon_roundtrip(env, monkeypatch):
    monkeypatch.setattr(daemon, "_systemctl", _fake_systemctl([]))
    assert cli.main(["daemon", "install"]) == 0
    assert cli.main(["daemon", "status"]) == 0
    assert cli.main(["daemon", "uninstall"]) == 0


def test_cmd_daemon_help_and_unknown_action(env, capsys):
    assert cli.main(["daemon", "help"]) == 0
    assert "nvllm daemon" in capsys.readouterr().out
    rc = cli.main(["daemon", "instal"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "did you mean 'install'" in err
