"""Unit tests for the HuggingFace integration (hf.py).

GPU-free, vLLM-free, and network-free: probe/download are monkeypatched, and
the cache operations run against tmp_path dirs shaped like a real HF hub cache.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from nvllm_service import hf


# ---- name parsing ------------------------------------------------------------


def test_parse_ref_repo_only():
    assert hf.parse_ref("acme/TinyLM") == ("acme/TinyLM", "main")


def test_parse_ref_with_tag():
    assert hf.parse_ref("acme/TinyLM:q4") == ("acme/TinyLM", "q4")


def test_parse_ref_bare_name_rejected():
    with pytest.raises(ValueError, match="org/name"):
        hf.parse_ref("llama3.2")


def test_parse_ref_empty_rejected():
    with pytest.raises(ValueError):
        hf.parse_ref("   ")


# ---- config -------------------------------------------------------------------


def test_load_config_defaults(tmp_path):
    cfg = hf.load_config(tmp_path)
    assert cfg["mirror"] == "auto"
    assert hf.DEFAULT_MIRRORS[0] in cfg["mirrors"]


def test_save_and_load_roundtrip(tmp_path):
    cfg = {"mirror": "direct", "mirrors": ["https://example.com"]}
    p = hf.save_config(tmp_path, cfg)
    assert p.exists() and p.name == "hf.json"
    loaded = hf.load_config(tmp_path)
    assert loaded["mirror"] == "direct"
    assert loaded["mirrors"] == ["https://example.com"]


def test_load_config_corrupt_file_falls_back(tmp_path):
    (tmp_path / "hf.json").write_text("{not json", encoding="utf-8")
    cfg = hf.load_config(tmp_path)
    assert cfg["mirror"] == "auto"


def test_clear_endpoint_cache(tmp_path):
    cfg = {"mirror": "auto", "endpoint_cache": {"url": "https://x", "checked_at": time.time()}}
    hf.save_config(tmp_path, cfg)
    hf.clear_endpoint_cache(tmp_path)
    assert "endpoint_cache" not in hf.load_config(tmp_path)


# ---- endpoint selection --------------------------------------------------------


def test_choose_direct():
    endpoint, source = hf.choose_endpoint({"mirror": "auto"}, direct=True)
    assert endpoint == hf.OFFICIAL_ENDPOINT
    assert source == "direct"


def test_choose_config_direct():
    endpoint, source = hf.choose_endpoint({"mirror": "direct"})
    assert (endpoint, source) == (hf.OFFICIAL_ENDPOINT, "direct")


def test_choose_forced_url():
    endpoint, source = hf.choose_endpoint({"mirror": "auto"}, mirror="https://mirror.test/")
    assert endpoint == "https://mirror.test"
    assert source == "forced"


def test_candidates_order_official_first():
    cfg = {"mirrors": ["https://m1.test/", "https://huggingface.co"]}
    cands = hf.candidates_for(cfg)
    assert cands[0] == hf.OFFICIAL_ENDPOINT
    assert cands[1] == "https://m1.test"
    assert len(cands) == 2  # the official entry is not duplicated


def test_choose_auto_uses_first_reachable(monkeypatch, tmp_path):
    def fake_probe(url, timeout=5.0):
        return (url != "https://huggingface.co", 12.0)  # official is dead

    monkeypatch.setattr(hf, "probe_endpoint", fake_probe)
    endpoint, source = hf.choose_endpoint({"mirror": "auto", "mirrors": ["https://m1.test"]},
                                          state_dir=tmp_path)
    assert endpoint == "https://m1.test"
    assert source == "auto"
    # the probe result is persisted for the TTL
    saved = hf.load_config(tmp_path)
    assert saved["endpoint_cache"]["url"] == "https://m1.test"


def test_choose_auto_caches_within_ttl(monkeypatch, tmp_path):
    hf.save_config(tmp_path, {"mirror": "auto", "mirrors": [],
                              "endpoint_cache": {"url": "https://cached.test", "checked_at": time.time()}})
    calls = []
    monkeypatch.setattr(hf, "probe_endpoint", lambda url, timeout=5.0: calls.append(url) or (True, 1.0))
    # the server always load_config()s first — the cached choice rides on the cfg
    endpoint, source = hf.choose_endpoint(hf.load_config(tmp_path), state_dir=tmp_path)
    assert endpoint == "https://cached.test"
    assert source == "auto"
    assert calls == []  # trusted cache: no re-probe


def test_choose_auto_fallback_when_all_dead(monkeypatch, tmp_path):
    monkeypatch.setattr(hf, "probe_endpoint", lambda url, timeout=5.0: (False, 3.0))
    endpoint, source = hf.choose_endpoint({"mirror": "auto", "mirrors": ["https://m1.test"]},
                                          state_dir=tmp_path)
    assert endpoint == hf.OFFICIAL_ENDPOINT
    assert source == "fallback"


def test_probe_endpoint_never_raises(monkeypatch):
    import httpx

    def boom(*a, **k):
        raise httpx.ConnectError("no route")

    monkeypatch.setattr(httpx, "get", boom)
    ok, ms = hf.probe_endpoint("https://unreachable.test")
    assert ok is False and ms >= 0.0


# ---- download via the "hf" CLI (subprocess) -----------------------------------


def test_build_download_cmd_shape():
    cmd = hf.build_download_cmd("/venv/bin/hf", "acme/TinyLM", "q4", "/hub", max_workers=4)
    assert cmd == ["/venv/bin/hf", "download", "acme/TinyLM",
                   "--revision", "q4", "--cache-dir", "/hub", "--max-workers", "4"]


def test_hf_bin_prefers_venv_sibling(tmp_path, monkeypatch):
    b = tmp_path / "bin"
    b.mkdir()
    (b / "hf").write_text("#!/bin/sh\n", encoding="utf-8")
    (b / "python").write_text("#!/bin/sh\n", encoding="utf-8")
    monkeypatch.setattr(hf.sys, "executable", str(b / "python"))
    assert hf._hf_bin() == str(b / "hf")


def test_hf_bin_falls_back_to_path(monkeypatch):
    monkeypatch.setattr(hf.os.path, "exists", lambda p: False)
    assert hf._hf_bin() == "hf"


def test_count_files_counts_snapshot_entries(tmp_path):
    repo = tmp_path / "models--acme--TinyLM"
    sha = "a" * 40
    (repo / "snapshots" / sha).mkdir(parents=True)
    (repo / "snapshots" / sha / "config.json").write_text("{}", encoding="utf-8")
    (repo / "snapshots" / sha / "model.bin").write_bytes(b"x" * 10)
    assert hf._count_files(repo) == 2
    assert hf._count_files(tmp_path / "nope") == 0


def test_download_bytes_counts_blobs_only(tmp_path):
    repo = tmp_path / "models--acme--TinyLM"
    sha = "a" * 40
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "blob1").write_bytes(b"x" * 100)
    (repo / "snapshots" / sha).mkdir(parents=True)
    # snapshot entries that point into blobs must not double the size
    import os as _os
    link = repo / "snapshots" / sha / "model.bin"
    try:
        _os.symlink(repo / "blobs" / "blob1", link)
    except OSError:
        link.write_bytes(b"y" * 5)
    assert hf._download_bytes(repo) == 100


def _fake_snapshot(repo_dir: Path, revision: str = "main") -> Path:
    sha = "b" * 40
    (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
    (repo_dir / "refs" / revision).write_text(sha, encoding="utf-8")
    (repo_dir / "snapshots" / sha).mkdir(parents=True)
    (repo_dir / "snapshots" / sha / "config.json").write_text("{}", encoding="utf-8")
    return repo_dir / "snapshots" / sha


def test_download_success_via_hf(tmp_path, monkeypatch):
    events: list[dict] = []
    calls: dict = {}

    def fake_run(cmd, env, on_poll=None, poll_interval=0.2):
        calls["cmd"] = cmd
        calls["env"] = env
        if on_poll is not None:
            on_poll()
        _fake_snapshot(tmp_path / "models--acme--TinyLM")
        return 0, ""

    monkeypatch.setattr(hf, "_run_hf", fake_run)
    monkeypatch.setattr(hf, "_hf_bin", lambda: "hf")
    snap = hf.download("acme/TinyLM", "main", tmp_path, "https://mirror.test",
                       on_progress=lambda info: events.append(info))
    assert snap.endswith("snapshots" + "/" + "b" * 40)
    assert calls["cmd"][0] == "hf"
    assert "acme/TinyLM" in calls["cmd"]
    assert calls["env"]["HF_ENDPOINT"] == "https://mirror.test"
    assert "HF_TOKEN" not in calls["env"] or not calls["env"].get("HF_TOKEN")
    assert any("files" in e and "bytes" in e for e in events)


def test_download_injects_token_into_child_env_only(tmp_path, monkeypatch):
    envs = []

    def fake_run(cmd, env, on_poll=None, poll_interval=0.2):
        envs.append(env)
        _fake_snapshot(tmp_path / "models--acme--TinyLM")
        return 0, ""

    monkeypatch.setattr(hf, "_run_hf", fake_run)
    monkeypatch.setattr(hf, "_hf_bin", lambda: "hf")
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    hf.download("acme/TinyLM", "main", tmp_path, "https://mirror.test", token="tok_123")
    import os
    assert envs[0]["HF_ENDPOINT"] == "https://mirror.test"
    assert envs[0]["HF_TOKEN"] == "tok_123"
    assert os.environ.get("HF_ENDPOINT") is None  # service env untouched


def test_download_failure_raises_with_tail(tmp_path, monkeypatch):
    def fake_run(cmd, env, on_poll=None, poll_interval=0.2):
        return 1, "line one\nline two\nerror: 404 Not Found"

    monkeypatch.setattr(hf, "_run_hf", fake_run)
    monkeypatch.setattr(hf, "_hf_bin", lambda: "hf")
    with pytest.raises(RuntimeError, match="404 Not Found"):
        hf.download("acme/Gone", "main", tmp_path, "https://hub.test")


def test_download_zero_rc_without_snapshot_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "_run_hf", lambda *a, **k: (0, ""))
    monkeypatch.setattr(hf, "_hf_bin", lambda: "hf")
    with pytest.raises(RuntimeError, match="no snapshot dir"):
        hf.download("acme/Empty", "main", tmp_path, "https://hub.test")


def test_resolve_snapshot_dir_tag_ref(tmp_path):
    repo = _fake_snapshot(tmp_path / "r", revision="v2.0")
    assert hf._resolve_snapshot_dir(tmp_path / "r", "v2.0") == repo
    # no ref file -> fall back to the newest snapshots dir
    assert hf._resolve_snapshot_dir(tmp_path / "r", "missing") == repo
    assert hf._resolve_snapshot_dir(tmp_path / "empty", "main") is None


def test_resolve_snapshot_dir_fallback_newest(tmp_path):
    import time as _time
    repo = tmp_path / "r"
    (repo / "snapshots" / ("a" * 40)).mkdir(parents=True)
    (repo / "snapshots" / ("a" * 40) / "old.bin").write_bytes(b"0")
    (repo / "snapshots" / ("c" * 40)).mkdir(parents=True)
    _time.sleep(0.05)
    (repo / "snapshots" / ("c" * 40) / "x").write_bytes(b"0")
    assert hf._resolve_snapshot_dir(repo, "main") == repo / "snapshots" / ("c" * 40)


# ---- download jobs -------------------------------------------------------------


def test_pull_job_success_flow(tmp_path, monkeypatch):
    calls = {"download": 0, "done": []}

    def fake_download(repo_id, revision, cache_dir, endpoint, *, on_progress=None, token=None,
                      max_workers=8):
        calls["download"] += 1
        if on_progress is not None:
            on_progress({"files": 1, "bytes": 400})
            on_progress({"files": 2, "bytes": 1000})
        return str(tmp_path / "snap")

    monkeypatch.setattr(hf, "download", fake_download)
    job = hf.PullJob("acme/TinyLM", "main", "https://hub.test", "auto", tmp_path,
                     on_done=lambda j: calls["done"].append(j.id))
    store = hf.JobStore()
    store.add(job)
    job.start()
    deadline = time.time() + 5
    while job.status == "running" and time.time() < deadline:
        time.sleep(0.02)
    api = job.to_api()
    assert calls["download"] == 1
    assert job.status == "done"
    assert api["files_done"] == 2
    assert api["bytes_done"] == 1000
    assert api["snapshot_dir"] == str(tmp_path / "snap")
    assert api["seconds"] >= 0
    assert calls["done"] == [job.id]  # on_done fired exactly once, with the job


def test_pull_job_progress_is_monotonic(tmp_path, monkeypatch):
    def fake_download(repo_id, revision, cache_dir, endpoint, *, on_progress=None, token=None,
                      max_workers=8):
        if on_progress is not None:
            on_progress({"files": 3, "bytes": 900})
            on_progress({"files": 2, "bytes": 500})  # samples may regress; keep max
        return str(tmp_path / "snap")

    monkeypatch.setattr(hf, "download", fake_download)
    job = hf.PullJob("a/b", "main", "https://x", "auto", tmp_path)
    job.start()
    deadline = time.time() + 5
    while job.status == "running" and time.time() < deadline:
        time.sleep(0.02)
    assert job.files_done == 3
    assert job.bytes_done == 900


def test_pull_job_error_flow(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("404: model not found")

    monkeypatch.setattr(hf, "download", boom)
    job = hf.PullJob("nope/Gone", "main", "https://hub.test", "auto", tmp_path)
    job.start()
    deadline = time.time() + 5
    while job.status == "running" and time.time() < deadline:
        time.sleep(0.02)
    assert job.status == "error"
    assert "404: model not found" in job.error
    assert job.finished_at is not None


def test_job_store_lifecycle(tmp_path, monkeypatch):
    def fake_download(*a, **k):
        return str(tmp_path)

    monkeypatch.setattr(hf, "download", fake_download)
    store = hf.JobStore()
    j1 = hf.PullJob("a/b", "main", "https://x", "auto", tmp_path)
    j2 = hf.PullJob("c/d", "main", "https://x", "auto", tmp_path)
    store.add(j1)
    store.add(j2)
    assert store.get(j1.id) is j1
    assert store.get("pull-nope") is None
    assert store.latest() in (j1, j2)
    j1.start()
    j2.start()
    deadline = time.time() + 5
    while store.running() is not None and time.time() < deadline:
        time.sleep(0.02)
    assert store.running() is None
    recent = store.list_recent()
    assert {x["id"] for x in recent} == {j1.id, j2.id}
    assert store.list_recent(max_age_s=-1) == []  # everything is older than -1 s


# ---- cache listing / deletion --------------------------------------------------


def _fake_hub(root: Path) -> Path:
    sha = "a" * 40

    def make(org, name, nbytes):
        d = root / f"models--{org}--{name}"
        (d / "refs").mkdir(parents=True)
        (d / "refs" / "main").write_text("a" * 40, encoding="utf-8")
        (d / "snapshots" / sha).mkdir(parents=True)
        (d / "snapshots" / ("a" * 40) / "model.bin").write_bytes(b"\0" * nbytes)
    make("acme", "TinyLM", 1024)
    make("acme", "Embedder", 512)
    return root


def test_cache_entries_scans_models_dirs(tmp_path):
    _fake_hub(tmp_path)
    (tmp_path / "version").mkdir()  # non-models dir: ignored
    entries = hf.cache_entries(tmp_path)
    assert {e["repo"] for e in entries} == {"acme/TinyLM", "acme/Embedder"}
    by_repo = {e["repo"]: e for e in entries}
    assert by_repo["acme/TinyLM"]["refs"] == ["main"]
    assert by_repo["acme/TinyLM"]["size_bytes"] >= 1024


def test_cache_entries_missing_root(tmp_path):
    assert hf.cache_entries(tmp_path / "nope") == []


def test_remove_from_cache_deletes_exact_dir(tmp_path):
    _fake_hub(tmp_path)
    target = hf.remove_from_cache(tmp_path, "acme/TinyLM")
    assert not Path(target).exists()
    assert {e["repo"] for e in hf.cache_entries(tmp_path)} == {"acme/Embedder"}


def test_remove_from_cache_rejects_bare_name(tmp_path):
    _fake_hub(tmp_path)
    with pytest.raises(ValueError, match="org/name"):
        hf.remove_from_cache(tmp_path, "TinyLM")


def test_remove_from_cache_missing_entry(tmp_path):
    _fake_hub(tmp_path)
    with pytest.raises(FileNotFoundError):
        hf.remove_from_cache(tmp_path, "acme/Nope")
