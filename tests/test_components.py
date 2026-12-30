"""Unit tests for component management (components.py) — 0.11.0 purification.

All PyPI lookups (_pypi_query) and installs (_pip_install) go through the
two seams; the "installed" state is a dist-info scan of a *fake* isolated
venv under tmp_path (NVLLM_VENV), so no real venv / torch / network.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from nvllm_service import components


# ---- locations ---------------------------------------------------------------


def test_install_root_env(monkeypatch):
    monkeypatch.setenv("NVLLM_HOME", "/tmp/nvllm-home")
    assert components.install_root() == Path("/tmp/nvllm-home")


def test_isolated_venv_override(monkeypatch):
    monkeypatch.setenv("NVLLM_HOME", "/tmp/nvllm-home")
    monkeypatch.setenv("NVLLM_VENV", "/custom/venv")
    assert components.isolated_venv() == Path("/custom/venv")
    assert components.isolated_python() == Path("/custom/venv/bin/python")
    assert components.venv_bin_dir() == Path("/custom/venv/bin")


def test_isolated_venv_default_under_root(monkeypatch):
    monkeypatch.setenv("NVLLM_HOME", "/tmp/nvllm-home")
    monkeypatch.delenv("NVLLM_VENV", raising=False)
    assert components.isolated_venv() == Path("/tmp/nvllm-home/venv")


# ---- stable-version filtering ------------------------------------------------


def test_is_stable():
    assert components._is_stable("0.36.0")
    assert components._is_stable("2")
    assert not components._is_stable("0.34.0rc1")
    assert not components._is_stable("2.7.0rc0")
    assert not components._is_stable("0.36.0.dev1")


def test_latest_stable_filters_prereleases(monkeypatch):
    tables = {
        "vllm": {"0.30.0": [], "0.36.0": [], "0.37.0rc1": []},
        "huggingface_hub": {"2.7.0": [], "2.8.0": [], "2.9.0b1": []},
    }
    monkeypatch.setattr(components, "_pypi_query", lambda package: {"releases": tables[package]})
    assert components.latest_stable("vllm") == "0.36.0"
    assert components.latest_stable("huggingface_hub") == "2.8.0"


def test_latest_stable_unreachable_returns_none(monkeypatch):
    monkeypatch.setattr(components, "_pypi_query", lambda package: None)
    assert components.latest_stable("vllm") is None


def test_latest_stable_no_releases(monkeypatch):
    monkeypatch.setattr(components, "_pypi_query", lambda package: {"releases": {}})
    assert components.latest_stable("vllm") is None


# ---- latest_versions disk cache (TTL) -----------------------------------------


RELEASES = {
    "huggingface_hub": ["2.8.0"],
    "vllm": ["0.36.0"],
    "vllm-omni": ["0.34.0"],
}


def _fake_pypi(monkeypatch, calls):
    def fake(package):
        calls.append(package)
        return {"releases": {v: [] for v in RELEASES.get(package, ["1.0.0"])}}
    monkeypatch.setattr(components, "_pypi_query", fake)


def test_latest_versions_queries_when_cache_absent(tmp_path, monkeypatch):
    monkeypatch.setenv("NVLLM_STATE_DIR", str(tmp_path / "state"))
    calls = []
    _fake_pypi(monkeypatch, calls)
    out = components.latest_versions()
    assert out == {"hf-cli": "2.8.0", "vllm": "0.36.0", "vllm-omni": "0.34.0"}
    assert set(calls) == {"huggingface_hub", "vllm", "vllm-omni"}
    cache = tmp_path / "state" / "components_latest.json"
    assert cache.exists()
    data = json.loads(cache.read_text(encoding="utf-8"))
    assert data["latest"]["vllm"]["version"] == "0.36.0"


def test_latest_versions_serves_cache_within_ttl(tmp_path, monkeypatch):
    monkeypatch.setenv("NVLLM_STATE_DIR", str(tmp_path / "state"))
    calls = []
    _fake_pypi(monkeypatch, calls)
    components.latest_versions()  # prime the cache
    calls.clear()
    out = components.latest_versions()  # within TTL -> no re-query
    assert out["vllm"] == "0.36.0"
    assert calls == []


def test_latest_versions_requeries_after_ttl(tmp_path, monkeypatch):
    monkeypatch.setenv("NVLLM_STATE_DIR", str(tmp_path / "state"))
    calls = []
    _fake_pypi(monkeypatch, calls)
    components.latest_versions()  # prime
    cache = tmp_path / "state" / "components_latest.json"
    data = json.loads(cache.read_text(encoding="utf-8"))
    for pkg in data["latest"].values():
        pkg["checked_at"] = time.time() - components.LATEST_TTL - 10
    cache.write_text(json.dumps(data), encoding="utf-8")
    calls.clear()
    components.latest_versions()  # expired -> re-query all three
    assert len(calls) == 3


def test_latest_versions_requeries_cached_none(tmp_path, monkeypatch):
    # a failed lookup caches None and must be retried on the next call
    monkeypatch.setenv("NVLLM_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(components, "_pypi_query", lambda package: None)
    out = components.latest_versions()
    assert out["vllm"] is None
    calls = []
    _fake_pypi(monkeypatch, calls)
    out = components.latest_versions()
    assert out["vllm"] == "0.36.0"
    assert "vllm" in calls


# ---- installed state (fake venv dist-info scan) -------------------------------


def _fake_venv(tmp_path, monkeypatch, installed=None):
    installed = installed or {}
    venv = tmp_path / "venv"
    bin_dir = venv / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    site = venv / "lib" / "python3.12" / "site-packages"
    for key, ver in installed.items():
        stem = components.COMPONENTS[key]["package"].replace("-", "_")
        (site / f"{stem}-{ver}.dist-info").mkdir(parents=True)
        (site / f"{stem}-{ver}.dist-info" / "METADATA").write_text("", encoding="utf-8")
    for key in components.COMPONENTS:
        entry = components.COMPONENTS[key]["entry"]
        if key in installed:
            (bin_dir / entry).write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("NVLLM_VENV", str(venv))
    # the scan goes through the venv python; point it at a fake that reports
    # a purelib under the fake venv (no real interpreter needed)
    monkeypatch.setattr(components, "_venv_site_dirs", lambda: [site])
    return venv


def test_installed_version_scans_dist_info(tmp_path, monkeypatch):
    _fake_venv(tmp_path, monkeypatch, installed={"vllm": "0.31.0"})
    assert components.installed_version("vllm") == "0.31.0"
    assert components.installed_version("hf-cli") is None
    assert components.installed_version("nope") is None


def test_entry_present(tmp_path, monkeypatch):
    _fake_venv(tmp_path, monkeypatch, installed={"hf-cli": "2.8.0"})
    assert components.entry_present("hf-cli") is True
    assert components.entry_present("vllm") is False


def test_status_shape(tmp_path, monkeypatch):
    _fake_venv(tmp_path, monkeypatch, installed={"vllm": "0.31.0"})
    monkeypatch.setenv("NVLLM_STATE_DIR", str(tmp_path / "state"))
    calls = []
    _fake_pypi(monkeypatch, calls)
    s = components.status()
    assert set(s) == {"components", "venv", "python"}
    assert set(s["components"]) == {"hf-cli", "vllm", "vllm-omni"}
    v = s["components"]["vllm"]
    assert v["package"] == "vllm"
    assert v["installed"] is True and v["version"] == "0.31.0"
    assert v["latest"] == "0.36.0"
    assert v["entry_present"] is True
    assert s["components"]["hf-cli"]["installed"] is False
    assert s["venv"].endswith("venv")


# ---- installation (pip seam + job semantics) ----------------------------------


def test_pip_install_targets_isolated_venv(tmp_path, monkeypatch):
    venv = _fake_venv(tmp_path, monkeypatch)
    (venv / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd

        class R:
            returncode = 0
            stdout = "done"
            stderr = ""
        return R()

    monkeypatch.setattr(components.subprocess, "run", fake_run)
    rc, out = components._pip_install("vllm==0.36.0")
    assert rc == 0
    assert seen["cmd"] == [str(venv / "bin" / "python"), "-m", "pip", "install",
                           "--upgrade", "vllm==0.36.0"]


def test_pip_install_missing_venv_returns_127(tmp_path, monkeypatch):
    monkeypatch.setenv("NVLLM_VENV", str(tmp_path / "nope"))
    logs = []
    rc, out = components._pip_install("vllm", on_log=logs.append)
    assert rc == 127
    assert "isolated venv missing" in out
    assert logs  # the message was fed to the log callback


def test_component_job_success(tmp_path, monkeypatch):
    _fake_venv(tmp_path, monkeypatch, installed={"hf-cli": "2.8.0"})
    monkeypatch.setattr(components, "_pip_install", lambda spec, on_log=None: (0, "ok"))
    store = components.ComponentStore()
    job = store.start("hf-cli", "2.8.0")
    assert job is not None
    deadline = time.time() + 5
    while job.status == "running" and time.time() < deadline:
        time.sleep(0.02)
    api = job.to_api()
    assert api["status"] == "done" and api["phase"] == "done"
    assert api["spec"] == "huggingface_hub==2.8.0"
    assert api["error"] == ""
    assert store.busy() is False


def test_component_job_failure(tmp_path, monkeypatch):
    _fake_venv(tmp_path, monkeypatch)
    monkeypatch.setattr(components, "_pip_install",
                        lambda spec, on_log=None: (1, "ERROR: could not find"))
    store = components.ComponentStore()
    job = store.start("vllm")
    deadline = time.time() + 5
    while job.status == "running" and time.time() < deadline:
        time.sleep(0.02)
    assert job.status == "failed"
    assert "could not find" in job.error


def test_store_rejects_second_install_while_running(tmp_path, monkeypatch):
    _fake_venv(tmp_path, monkeypatch)
    gate = {"release": False}

    def blocking(spec, on_log=None):
        import threading
        ev = threading.Event()
        ev.wait(timeout=5)
        return 0, "ok"

    # hold the first install with a real blocking seam
    started = threading.Event() if False else None
    monkeypatch.setattr(components, "_pip_install", blocking)
    store = components.ComponentStore()
    j1 = store.start("vllm")
    assert j1 is not None
    deadline = time.time() + 2
    while not store.busy() and time.time() < deadline:
        time.sleep(0.01)
    assert store.busy()
    assert store.start("hf-cli") is None  # one install at a time
    assert store.start("bogus") is None   # unknown component


def test_store_prune_keeps_running_and_recent(tmp_path, monkeypatch):
    _fake_venv(tmp_path, monkeypatch)
    monkeypatch.setattr(components, "_pip_install", lambda spec, on_log=None: (0, "ok"))
    store = components.ComponentStore()
    j1 = store.start("vllm")
    deadline = time.time() + 5
    while j1.status == "running" and time.time() < deadline:
        time.sleep(0.02)
    j1.started_at = time.time() - 7200  # pretend it is old
    store.prune(3600)
    assert store.get(j1.id) is None
