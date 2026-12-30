"""Real WorkerManager lifecycle: spawn, ready-poll, evict, keep-alive, crash-reap.

Unlike the rest of the suite (which monkeypatches `ensure` to a stub), these tests
run a *fake `vllm`* executable so that `WorkerManager.ensure` genuinely spawns a
subprocess, polls `/health`, and later terminates / reaps it. The fake is a
self-contained stdlib server so no real vLLM (or GPU) is needed.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import time
from pathlib import Path

import pytest

import nvllm_service.workers as workers_mod
from nvllm_service.config import Settings
from nvllm_service.discovery import discover
from nvllm_service.workers import STATE_ERROR, STATE_READY, STATE_STOPPED, WorkerManager

# ---- fake `vllm` binaries ----------------------------------------------------

_FAKE_VLLM = """#!__PYTHON__
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def _port(argv):
    if "--port" in argv:
        try:
            return int(argv[argv.index("--port") + 1])
        except (IndexError, ValueError):
            pass
    return 8000


class H(BaseHTTPRequestHandler):
    def _json(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except Exception:
            body = {}
        self._json(
            200,
            {
                "id": "fake",
                "object": "chat.completion",
                "model": body.get("model", "fake"),
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "fake-ok"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", _port(sys.argv[1:])), H).serve_forever()
"""

_FAKE_VLLM_FAIL = """#!__PYTHON__
import sys

sys.exit(3)
"""

# mimics the real 2026-11-06 incident: engine OOMs during KV-cache setup
_FAKE_VLLM_FAIL_LOG = """#!__PYTHON__
import sys

print("Loading safetensors weights:  50%", flush=True)
print("ERROR ValueError: No available memory for the cache blocks. Try increasing `gpu_memory_utilization`", flush=True)
sys.exit(3)
"""


def _install_fake(tmp_path: Path, name: str, template: str) -> Path:
    exe = tmp_path / name
    exe.write_text(template.replace("__PYTHON__", sys.executable))
    os.chmod(exe, 0o755)
    return exe


# ---- fixtures -----------------------------------------------------------------


@pytest.fixture(autouse=True)
def _isolated_worker_logs(tmp_path: Path, monkeypatch) -> None:
    """Worker logs go to tmp_path, never the real ``~/.local/share/nvllm-serve/logs``.

    Without this, a stale log (e.g. the fatal line a failing test writes) lingers
    in the real log dir and the next same-named spawn reads it back — tripping
    the fast-fail scan or polluting the user's logs.
    """
    monkeypatch.setenv("NVLLM_LOG_DIR", str(tmp_path / "logs"))


@pytest.fixture()
def fake_vllm(tmp_path: Path, monkeypatch) -> Path:
    exe = _install_fake(tmp_path, "fake_vllm", _FAKE_VLLM)
    monkeypatch.setattr(workers_mod, "_vllm_bin", lambda: str(exe))
    return exe


@pytest.fixture()
def failing_vllm(tmp_path: Path, monkeypatch) -> Path:
    exe = _install_fake(tmp_path, "fake_vllm_fail", _FAKE_VLLM_FAIL)
    monkeypatch.setattr(workers_mod, "_vllm_bin", lambda: str(exe))
    return exe


@pytest.fixture()
def failing_vllm_log(tmp_path: Path, monkeypatch) -> Path:
    exe = _install_fake(tmp_path, "fake_vllm_fail_log", _FAKE_VLLM_FAIL_LOG)
    monkeypatch.setattr(workers_mod, "_vllm_bin", lambda: str(exe))
    return exe


@pytest.fixture()
def manager(fake_hub: Path) -> WorkerManager:
    # short load_timeout so a broken worker fails the test fast, not in 30 min
    return WorkerManager(Settings(hf_hub_root=fake_hub, load_timeout=20))


def _two_models(fake_hub: Path):
    catalog = discover(fake_hub)
    a = next(m for m in catalog if m.repo == "acme/TinyLM")
    b = next(m for m in catalog if m.repo == "acme/Embedder")
    return a, b


_SHA3 = "b" * 40


def _three_model_hub(root: Path) -> None:
    """Create a fake HF hub with three servable (CausalLM) models under `root`."""
    cfg = {
        "architectures": ["TinyLMForCausalLM"],
        "model_type": "tinylm",
        "hidden_size": 128,
        "num_hidden_layers": 2,
        "vocab_size": 512,
    }
    for name in ("AlphaLM", "BetaLM", "GammaLM"):
        mdir = root / f"models--acme--{name}"
        (mdir / "refs").mkdir(parents=True)
        (mdir / "refs" / "main").write_text(_SHA3)
        snap = mdir / "snapshots" / _SHA3
        snap.mkdir(parents=True)
        (snap / "config.json").write_text(json.dumps(cfg))
        (snap / "tokenizer_config.json").write_text(
            json.dumps({"chat_template": "{% for m in messages %}{{m.content}}{% endfor %}"})
        )
        (snap / "model.safetensors").write_bytes(b"\0" * 1024)


def _three_models(tmp_path: Path):
    """Build a 3-servable-model hub; return (root, [a, b, c]) sorted by name."""
    root = tmp_path / "hub3"
    _three_model_hub(root)
    catalog = discover(root)
    models = sorted((m for m in catalog if m.supported), key=lambda m: m.name)
    assert len(models) == 3, f"expected 3 servable models, got {len(models)}"
    return root, models


def run_scenario(manager: WorkerManager, scenario) -> None:
    """Run an async scenario in one loop and always tear workers down after."""

    async def _wrap():
        try:
            await scenario()
        finally:
            await manager.stop_all()

    asyncio.run(_wrap())


# ---- tests ---------------------------------------------------------------------


def test_spawn_becomes_ready_and_unloads(manager, fake_vllm, fake_hub):
    info, _ = _two_models(fake_hub)

    async def scenario():
        w = await manager.ensure(info)
        assert w.state == STATE_READY
        assert w.pid
        assert any(d["name"] == info.name for d in await manager.loaded_models())
        assert await manager.unload(info.name) is True
        assert w.process.returncode is not None
        assert manager.get(info.name) is None

    run_scenario(manager, scenario)


def test_ensure_evicts_other_non_judge(manager, fake_vllm, fake_hub):
    a, b = _two_models(fake_hub)

    async def scenario():
        wa = await manager.ensure(a)
        wb = await manager.ensure(b)  # non-judge -> evicts the resident non-judge
        assert wa.state == STATE_STOPPED
        assert wa.process.returncode is not None
        assert wb.state == STATE_READY
        assert manager.get(a.name) is wa  # kept in registry, marked stopped

    run_scenario(manager, scenario)


def test_judge_is_never_evicted(manager, fake_vllm, fake_hub):
    a, b = _two_models(fake_hub)

    async def scenario():
        wjudge = await manager.ensure(a, is_judge=True)
        wb = await manager.ensure(b, is_judge=False)
        assert wjudge.state == STATE_READY
        assert wjudge.process.returncode is None  # still alive
        assert wb.state == STATE_READY
        assert manager.get(a.name) is wjudge

    run_scenario(manager, scenario)


def test_keep_alive_sets_expiry(manager, fake_vllm, fake_hub):
    info, _ = _two_models(fake_hub)

    async def scenario():
        w = await manager.ensure(info, keep_alive=30)
        now = time.time()
        assert w.expires_at is not None
        assert now < w.expires_at <= now + 31
        same = await manager.ensure(info, keep_alive=-1)  # -1 = keep forever
        assert same is w
        assert same.expires_at is None

    run_scenario(manager, scenario)


def test_monitor_reaps_crashed_worker(manager, fake_vllm, fake_hub):
    info, _ = _two_models(fake_hub)

    async def scenario():
        manager.start_monitor()
        try:
            w = await manager.ensure(info)
            assert w.state == STATE_READY
            w.process.kill()
            await w.process.wait()
            deadline = time.time() + 15
            while time.time() < deadline:
                if w.state == STATE_ERROR:
                    break
                await asyncio.sleep(0.5)
            assert w.state == STATE_ERROR
            assert w.error
        finally:
            if manager._monitor_task is not None:
                manager._monitor_task.cancel()

    run_scenario(manager, scenario)


def test_spawn_failure_raises_and_cleans(manager, failing_vllm, fake_hub):
    info, _ = _two_models(fake_hub)

    async def scenario():
        with pytest.raises(RuntimeError):
            await manager.ensure(info)
        assert manager.get(info.name) is None  # cleaned up, not left as zombie

    run_scenario(manager, scenario)


def test_wait_ready_timeout_message_uses_duration(manager, fake_hub):
    """The timeout error must report the *timeout*, not the epoch deadline."""
    from nvllm_service.workers import STATE_LOADING, Worker

    info, _ = _two_models(fake_hub)

    async def scenario():
        w = Worker(info=info, port=1, state=STATE_LOADING)  # port 1: nothing listens
        with pytest.raises(TimeoutError, match=r"not ready within 1s"):
            await manager._wait_ready(w, timeout=1)

    run_scenario(manager, scenario)


def test_spawn_failure_error_carries_log_tail(manager, failing_vllm_log, fake_hub):
    """A failed load must surface the worker log tail in the error — the API
    caller sees the *reason* (e.g. OOM) without hunting the log file by hand."""
    info, _ = _two_models(fake_hub)

    async def scenario():
        with pytest.raises(RuntimeError, match=r"No available memory for the cache blocks"):
            await manager.ensure(info)
        assert manager.get(info.name) is None  # cleaned up, not left as zombie

    run_scenario(manager, scenario)


def test_wait_ready_fails_fast_on_fatal_marker(manager, fake_hub, tmp_path):
    """A fatal marker in the log must fail the wait immediately, even while the
    parent process still lives and no port is ready — the 2026-11-06 incident:
    128B load OOM'd, the parent vllm hung in teardown, and the triggering
    request sat until the 30-min load_timeout before 502-ing with no clue."""
    from nvllm_service.workers import STATE_LOADING, Worker

    info, _ = _two_models(fake_hub)

    async def scenario():
        w = Worker(info=info, port=1, state=STATE_LOADING)  # no process, port 1: nothing listens
        logf = tmp_path / "hung.log"
        logf.write_text(
            "INFO loading weights...\n"
            "ERROR ValueError: No available memory for the cache blocks.\n",
            encoding="utf-8",
        )
        w.log_path = str(logf)
        with pytest.raises(RuntimeError) as exc:
            await manager._wait_ready(w, timeout=30)  # would be 30s without the fast-fail
        msg = str(exc.value)
        assert "fatal startup error" in msg
        assert "No available memory for the cache blocks" in msg
        # the OOM marker maps onto NvLLM's own knob — the error is actionable as-is
        assert "NVLLM_GPU_MEMORY_UTILIZATION" in msg

    run_scenario(manager, scenario)


# ---- M5: multi-model concurrency + keep-alive reaping -------------------------


def test_multi_model_coexistence(tmp_path, fake_vllm):
    """max_models=2 -> two non-judge models may be resident at once (no eviction)."""
    root, (a, b, _c) = _three_models(tmp_path)
    mgr = WorkerManager(Settings(hf_hub_root=root, load_timeout=20, max_models=2))

    async def scenario():
        wa = await mgr.ensure(a)
        wb = await mgr.ensure(b)  # within capacity -> not evicted
        assert wa.state == STATE_READY and wa.process.returncode is None
        assert wb.state == STATE_READY
        assert len(await mgr.loaded_models()) == 2

    run_scenario(mgr, scenario)


def test_lru_eviction_over_capacity(tmp_path, fake_vllm):
    """max_models=2, loading a 3rd evicts the least-recently-used (a)."""
    root, (a, b, c) = _three_models(tmp_path)
    mgr = WorkerManager(Settings(hf_hub_root=root, load_timeout=20, max_models=2))

    async def scenario():
        await mgr.ensure(a)
        await mgr.ensure(b)
        wc = await mgr.ensure(c)  # over capacity -> evicts LRU (a, oldest last_used)
        assert wc.state == STATE_READY
        aw = mgr.get(a.name)
        assert aw.state == STATE_STOPPED and aw.process.returncode is not None
        assert mgr.get(b.name).state == STATE_READY
        assert mgr.get(c.name).state == STATE_READY

    run_scenario(mgr, scenario)


def test_expired_evicted_first(tmp_path, fake_vllm):
    """When choosing a victim, an expired worker is evicted before a still-valid one."""
    root, (a, b, c) = _three_models(tmp_path)
    mgr = WorkerManager(Settings(hf_hub_root=root, load_timeout=20, max_models=2))

    async def scenario():
        await mgr.ensure(a)
        await mgr.ensure(b)
        mgr.get(a.name).expires_at = time.time() - 1  # mark a expired (past keep-alive)
        wc = await mgr.ensure(c)  # over capacity -> evicts a (expired) before b
        assert wc.state == STATE_READY
        assert mgr.get(a.name).state == STATE_STOPPED
        assert mgr.get(b.name).state == STATE_READY
        assert mgr.get(c.name).state == STATE_READY

    run_scenario(mgr, scenario)


def test_judge_excluded_from_count_and_eviction(tmp_path, fake_vllm):
    """The judge is never counted against max_models and never evicted."""
    root, (a, b, c) = _three_models(tmp_path)
    mgr = WorkerManager(Settings(hf_hub_root=root, load_timeout=20, max_models=1))

    async def scenario():
        wj = await mgr.ensure(a, is_judge=True)  # a acts as judge
        wb = await mgr.ensure(b)  # non-judge; judge doesn't count toward max_models=1
        assert wj.state == STATE_READY and wb.state == STATE_READY
        wc = await mgr.ensure(c)  # over capacity -> evicts LRU non-judge (b), keeps judge
        assert wc.state == STATE_READY
        assert wj.state == STATE_READY and wj.process.returncode is None  # judge stays alive
        assert mgr.get(b.name).state == STATE_STOPPED
        assert mgr.get(c.name).state == STATE_READY

    run_scenario(mgr, scenario)


def test_expired_worker_reaped(tmp_path, fake_vllm, fake_hub):
    """_reap_once() unloads a worker whose keep-alive has elapsed."""
    info, _ = _two_models(fake_hub)
    mgr = WorkerManager(Settings(hf_hub_root=fake_hub, load_timeout=20))

    async def scenario():
        w = await mgr.ensure(info, keep_alive=1)  # would expire after 1s
        assert w.state == STATE_READY
        w.expires_at = time.time() - 1  # force "expired" for determinism (no sleep)
        await mgr._reap_once()
        cur = mgr.get(info.name)
        assert cur is None or cur.state == STATE_STOPPED

    run_scenario(mgr, scenario)


def test_inflight_blocks_reap(tmp_path, fake_vllm, fake_hub):
    """A worker with an in-flight request is not reaped; once done, it is."""
    info, _ = _two_models(fake_hub)
    mgr = WorkerManager(Settings(hf_hub_root=fake_hub, load_timeout=20))

    async def scenario():
        w = await mgr.ensure(info, keep_alive=0)  # expired immediately
        assert w.state == STATE_READY
        w.inflight = 1  # a request is in flight -> must be protected
        await mgr._reap_once()
        assert mgr.get(info.name) is w  # still resident
        w.inflight = 0  # request finished -> now reapable
        await mgr._reap_once()
        cur = mgr.get(info.name)
        assert cur is None or cur.state == STATE_STOPPED

    run_scenario(mgr, scenario)


# ---- NVFP4 worker flags (the GB10-tuned serve command) --------------------------


def _nvfp4_info(tmp_path, quantization="nvfp4", has_mtp=False, model_type="tinylm",
                architectures=("TinyLMForCausalLM",)):
    import json

    from nvllm_service.catalog import ModelInfo

    mdir = tmp_path / "hub" / f"models--acme--Nv{quantization}x{int(has_mtp)}-{model_type}"
    sha = "c" * 40
    (mdir / "refs").mkdir(parents=True)
    (mdir / "refs" / "main").write_text(sha)
    snap = mdir / "snapshots" / sha
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({
        "architectures": list(architectures),
        "model_type": model_type,
        "quantization_config": {"quant_algo": "NVFP4", "quant_method": "modelopt"},
        "mtp_num_hidden_layers": 1 if has_mtp else 0,
    }))
    return ModelInfo(
        repo="acme/NvFP4",
        tag="main",
        commit=sha,
        snapshot_dir=str(snap),
        model_type=model_type,
        architectures=list(architectures),
        quantization=quantization,
        has_mtp=has_mtp,
    )


def test_serve_cmd_plain_model_has_no_nvfp4_flags(tmp_path, monkeypatch):
    from nvllm_service.config import Settings
    from nvllm_service.workers import _serve_cmd

    info = _nvfp4_info(tmp_path, quantization="")
    s = Settings()
    cmd, omni = _serve_cmd(info, s, 12345)
    assert omni is False
    for flag in ("--load-format", "--async-scheduling", "--max-num-batched-tokens", "--speculative-config"):
        assert flag not in cmd


def test_serve_cmd_nvfp4_applies_fastload_and_throughput(tmp_path, monkeypatch):
    """NVFP4 + fastsafetensors in the venv -> the reference GB10 flag set (no MTP head -> no spec)."""
    from nvllm_service.config import Settings
    from nvllm_service.workers import _serve_cmd

    monkeypatch.setattr(workers_mod, "_fastsafe_available", lambda: True)
    info = _nvfp4_info(tmp_path)
    s = Settings()
    cmd, omni = _serve_cmd(info, s, 12345)
    assert omni is False
    assert "--load-format" in cmd and cmd[cmd.index("--load-format") + 1] == "fastsafetensors"
    assert "--async-scheduling" in cmd
    assert "--max-num-batched-tokens" in cmd and cmd[cmd.index("--max-num-batched-tokens") + 1] == "8192"
    assert "--speculative-config" not in cmd  # no MTP head on this model


def test_serve_cmd_nvfp4_enables_mtp_spec_when_head_present(tmp_path, monkeypatch):
    """MTP head + auto speculative -> --speculative-config JSON with method mtp."""
    import json

    from nvllm_service.config import Settings
    from nvllm_service.workers import _serve_cmd

    monkeypatch.setattr(workers_mod, "_fastsafe_available", lambda: True)
    info = _nvfp4_info(tmp_path, has_mtp=True)
    cmd, _ = _serve_cmd(info, Settings(), 12345)
    assert "--speculative-config" in cmd
    spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
    assert spec == {"method": "mtp", "num_speculative_tokens": 3}


def test_serve_cmd_nvfp4_speculative_off_disables_spec(tmp_path, monkeypatch):
    from nvllm_service.config import Settings
    from nvllm_service.workers import _serve_cmd

    monkeypatch.setattr(workers_mod, "_fastsafe_available", lambda: True)
    info = _nvfp4_info(tmp_path, has_mtp=True)
    cmd, _ = _serve_cmd(info, Settings(worker_speculative="off"), 12345)
    assert "--speculative-config" not in cmd


def test_serve_cmd_judge_gets_no_nvfp4_flags(tmp_path, monkeypatch):
    """The Router judge stays a plain worker - no tuning flags (keeps it lean)."""
    from nvllm_service.config import Settings
    from nvllm_service.workers import _serve_cmd

    monkeypatch.setattr(workers_mod, "_fastsafe_available", lambda: True)
    info = _nvfp4_info(tmp_path, has_mtp=True)
    cmd, _ = _serve_cmd(info, Settings(), 12345, is_judge=True)
    for flag in ("--load-format", "--async-scheduling", "--max-num-batched-tokens", "--speculative-config"):
        assert flag not in cmd


def test_serve_cmd_omni_gets_no_nvfp4_flags(tmp_path, monkeypatch):
    """Omni-modality models go to vllm-omni - the NVFP4 flag set is plain-vllm only."""
    from nvllm_service.config import Settings
    from nvllm_service.workers import _serve_cmd

    monkeypatch.setattr(workers_mod, "_fastsafe_available", lambda: True)
    info = _nvfp4_info(tmp_path, model_type="omni", architectures=("OmniForConditionalGeneration",), has_mtp=True)
    cmd, omni = _serve_cmd(info, Settings(), 12345)
    assert omni is True and "--omni" in cmd
    for flag in ("--load-format", "--async-scheduling", "--max-num-batched-tokens", "--speculative-config"):
        assert flag not in cmd


def test_serve_cmd_load_format_auto_without_fastsafe_skips_flag(tmp_path, monkeypatch):
    """auto + no fastsafetensors in the venv -> let vllm auto-detect (no flag)."""
    from nvllm_service.config import Settings
    from nvllm_service.workers import _serve_cmd

    monkeypatch.setattr(workers_mod, "_fastsafe_available", lambda: False)
    info = _nvfp4_info(tmp_path)
    cmd, _ = _serve_cmd(info, Settings(), 12345)
    assert "--load-format" not in cmd
    assert "--async-scheduling" in cmd  # the throughput flags still apply


def test_serve_cmd_load_format_explicit_passthrough(tmp_path, monkeypatch):
    """An explicit NVLLM_LOAD_FORMAT value is passed through verbatim."""
    from nvllm_service.config import Settings
    from nvllm_service.workers import _serve_cmd

    monkeypatch.setattr(workers_mod, "_fastsafe_available", lambda: False)
    info = _nvfp4_info(tmp_path)
    s = Settings(worker_load_format="safetensors", worker_max_batched_tokens=4096, worker_spec_tokens=5)
    cmd, _ = _serve_cmd(info, s, 12345)
    assert cmd[cmd.index("--load-format") + 1] == "safetensors"
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "4096"


def test_serve_cmd_extra_args_come_last(tmp_path, monkeypatch):
    """User extra args are appended after the NVFP4 flags so they can override."""
    from nvllm_service.config import Settings
    from nvllm_service.workers import _serve_cmd

    monkeypatch.setattr(workers_mod, "_fastsafe_available", lambda: True)
    info = _nvfp4_info(tmp_path)
    s = Settings(worker_extra_args=["--max-num-batched-tokens", "1024"])
    cmd, _ = _serve_cmd(info, s, 12345)
    assert cmd[-2:] == ["--max-num-batched-tokens", "1024"]


def test_fastsafe_available_scans_running_venv(tmp_path, monkeypatch):
    """_fastsafe_available reflects the running interpreter site-packages (no import)."""
    import sysconfig

    from nvllm_service.workers import _fastsafe_available

    assert _fastsafe_available() in (True, False)  # pure probe, never raises
    lib = sysconfig.get_paths().get("purelib", "")
    monkeypatch.setattr(sysconfig, "get_paths", lambda: {"purelib": str(tmp_path / "empty")})
    assert _fastsafe_available() is False
