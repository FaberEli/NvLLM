"""Tests for the vLLM engine inside NvLLM's isolated environment (0.10.0).

No network, no git, no pip: the two seams (`engine._git`, `engine._pip_install`)
and the clone helper are monkeypatched, and the isolated root is pointed at
tmp_path.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from nvllm_service import engine


@pytest.fixture()
def env(tmp_path: Path, monkeypatch):
    """An isolated NvLLM home (no real ~/.nvllm, no real venv)."""
    root = tmp_path / "nvllm"
    root.mkdir()
    (root / "venv" / "bin").mkdir(parents=True)
    # a stand-in for the isolated interpreter (never executed in the tests)
    (root / "venv" / "bin" / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setenv("NVLLM_HOME", str(root))
    monkeypatch.delenv("NVLLM_ENGINE_DIR", raising=False)
    return {"root": root}


# ---- locations -----------------------------------------------------------------


def test_engine_paths_follow_nvllm_home(env):
    assert engine.install_root() == env["root"]
    assert engine.engine_root() == env["root"] / "engine"
    assert engine.engine_source_dir() == env["root"] / "engine" / "vllm"
    assert engine.isolated_venv() == env["root"] / "venv"
    assert engine.isolated_python() == env["root"] / "venv" / "bin" / "python"


def test_engine_dir_env_override(env, monkeypatch, tmp_path):
    monkeypatch.setenv("NVLLM_ENGINE_DIR", str(tmp_path / "eng"))
    assert engine.engine_root() == tmp_path / "eng"


# ---- state ---------------------------------------------------------------------


def test_source_state_when_absent(env):
    s = engine.source_state()
    assert s["present"] is False
    assert s["ref"] is None
    assert s["commit"] is None
    assert s["path"].endswith("/engine/vllm")


def test_source_state_reads_git(env, monkeypatch):
    src = engine.engine_source_dir()
    (src / ".git").mkdir(parents=True)
    monkeypatch.setattr(engine, "_git", lambda *a, **k: (0, "v0.31.0\n"))
    s = engine.source_state()
    assert s["present"] is True
    assert s["ref"] == "v0.31.0"


def test_installed_version_scans_the_isolated_venv(env):
    sp = env["root"] / "venv" / "lib" / "python3.12" / "site-packages"
    (sp / "vllm-0.31.0.dist-info").mkdir(parents=True)
    assert engine.installed_version() == "0.31.0"


def test_installed_version_none_without_a_venv(env):
    assert engine.installed_version() is None


def test_status_shape(env):
    st = engine.status()
    assert set(st) == {"root", "venv", "source", "installed"}
    assert st["source"]["present"] is False
    assert st["installed"]["isolated"] is True


# ---- clone / install ------------------------------------------------------------


def test_clone_source_fresh_clone(env, monkeypatch):
    calls: list = []

    def fake_git(*args: str, cwd=None, timeout=0.0):
        calls.append(args)
        return 0, "done\n"

    monkeypatch.setattr(engine, "_git", fake_git)
    rc, _ = engine.clone_source("v0.31.0")
    assert rc == 0
    assert calls[0][:4] == ("clone", "--depth", "1", "--branch")
    assert "v0.31.0" in calls[0]
    assert engine.ENGINE_REPO in calls[0]


def test_clone_source_updates_an_existing_tree(env, monkeypatch):
    src = engine.engine_source_dir()
    (src / ".git").mkdir(parents=True)
    calls: list = []

    def fake_git(*args: str, cwd=None, timeout=0.0):
        calls.append(args)
        return 0, ""

    monkeypatch.setattr(engine, "_git", fake_git)
    rc, _ = engine.clone_source()
    assert rc == 0
    assert calls[0][0] == "fetch"
    assert calls[-1][0] == "checkout"


def test_pip_install_targets_the_isolated_venv(env, monkeypatch):
    seen: list = []

    class FakeProc:
        returncode = 0
        stdout = "Successfully installed vllm"
        stderr = ""

    def fake_run(cmd, **kwargs):
        seen.append(cmd)
        return FakeProc()

    monkeypatch.setattr(subprocess, "run", fake_run)
    rc, out = engine._pip_install(engine.engine_source_dir())
    assert rc == 0
    assert seen[0][0] == str(engine.isolated_python())
    assert "-e" in seen[0]
    assert "Successfully installed" in out


def test_pip_install_without_a_venv(env):
    engine.isolated_python().unlink()  # the isolated interpreter is gone
    rc, out = engine._pip_install(engine.engine_source_dir())
    assert rc == 127
    assert "not found" in out


# ---- the job --------------------------------------------------------------------


def test_engine_job_success(env, monkeypatch):
    monkeypatch.setattr(engine, "clone_source", lambda ref=None, on_log=None: (0, "ok"))
    monkeypatch.setattr(engine, "_pip_install", lambda src, on_log=None: (0, "ok"))
    job = engine.EngineJob(ref="v0.31.0", install=True)
    job.start()
    job._thread.join(timeout=10)
    api = job.to_api()
    assert api["status"] == "done"
    assert api["phase"] == "done"
    assert api["error"] == ""
    assert api["ref"] == "v0.31.0"


def test_engine_job_error(env, monkeypatch):
    def boom(ref=None, on_log=None):
        return 128, "fatal: could not read from remote"

    monkeypatch.setattr(engine, "clone_source", boom)
    job = engine.EngineJob()
    job.start()
    job._thread.join(timeout=10)
    api = job.to_api()
    assert api["status"] == "error"
    assert "could not read from remote" in api["error"]


def test_engine_store_lifecycle(env, monkeypatch):
    store = engine.EngineStore()
    job = engine.EngineJob()
    store.add(job)
    assert store.get(job.id) is job
    assert store.running() is job
    job.status = "done"
    assert store.running() is None
    assert [j["id"] for j in store.list_recent()] == [job.id]


# ---- the API --------------------------------------------------------------------


def test_api_engine_endpoint(client):
    r = client.get("/api/engine")
    assert r.status_code == 200
    assert "engine" in r.json()
    assert "source" in r.json()["engine"]


def test_api_engine_pull_starts_a_job(client, monkeypatch):
    monkeypatch.setattr(engine, "clone_source", lambda ref=None, on_log=None: (0, "ok"))
    monkeypatch.setattr(engine, "_pip_install", lambda src, on_log=None: (0, "ok"))
    r = client.post("/api/engine/pull", json={"ref": "v0.31.0", "install": False})
    assert r.status_code == 200
    job_id = r.json()["id"]
    j = client.get(f"/api/engine/jobs/{job_id}")
    assert j.status_code == 200
    assert j.json()["status"] in ("running", "done")


def test_api_engine_pull_conflicts_when_one_is_running(client, monkeypatch):
    import threading

    gate = threading.Event()

    def blocking(ref=None, on_log=None):
        gate.wait(timeout=5)
        return 0, "ok"

    monkeypatch.setattr(engine, "clone_source", blocking)
    try:
        first = client.post("/api/engine/pull", json={"install": False})
        assert first.status_code == 200
        second = client.post("/api/engine/pull", json={"install": False})
        assert second.status_code == 409
        # Ollama-style error body: {"error": "..."}
        assert "already running" in second.json()["error"]
    finally:
        gate.set()


def test_api_engine_job_unknown(client):
    r = client.get("/api/engine/jobs/engine-999")
    assert r.status_code == 404
