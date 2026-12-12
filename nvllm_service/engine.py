"""The vLLM engine, managed inside NvLLM's own isolated environment.

NvLLM does not pollute the system Python: it keeps its own root
(`$NVLLM_HOME`, default `~/.nvllm`) with an isolated venv
(`<root>/venv`) and — since 0.10.0 — a place for the **vLLM project
files** themselves (`<root>/engine/vllm`).

From the TUI or the WebUI you can pull the vLLM sources into that isolated
tree and (optionally) install them into the isolated venv, so the engine
that drives the local models lives entirely inside NvLLM's sandbox — never
in the system site-packages.

Two steps, in this order:

1. **clone** — a shallow git clone of `vllm-project/vllm` into
   `<root>/engine/vllm` (or a fetch + checkout when the tree already
   exists). Cheap: a few tens of MB.
2. **install** — `pip install -e <src>` **into the isolated venv**. This is
   the expensive step (it compiles the kernels); it is opt-out via
   `install=False`.

Stdlib only. The git/pip calls go through two seams (`_run` and
`_pip`) so the test suite never touches the network.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable

ENGINE_REPO = "https://github.com/vllm-project/vllm"
DEFAULT_BRANCH = "main"


# ---- locations ----------------------------------------------------------------


def install_root() -> Path:
    """NvLLM's own root: `$NVLLM_HOME`, else `~/.nvllm`."""
    return Path(os.environ.get("NVLLM_HOME") or (Path.home() / ".nvllm"))


def engine_root() -> Path:
    """Where the engine sources live: `$NVLLM_ENGINE_DIR`, else `<root>/engine`."""
    env = os.environ.get("NVLLM_ENGINE_DIR")
    if env:
        return Path(env).expanduser()
    return install_root() / "engine"


def engine_source_dir() -> Path:
    """The vLLM checkout inside the isolated tree."""
    return engine_root() / "vllm"


def isolated_venv() -> Path:
    """NvLLM's isolated venv (never the system Python)."""
    return install_root() / "venv"


def isolated_python() -> Path:
    """The interpreter inside the isolated venv."""
    return isolated_venv() / "bin" / "python"


# ---- state --------------------------------------------------------------------


def _git(*args: str, cwd: Path | None = None, timeout: float = 1800.0) -> tuple[int, str]:
    """Run git in the isolated tree. Returns (rc, combined output)."""
    git = shutil.which("git")
    if git is None:
        return 127, "git not found on PATH"
    try:
        p = subprocess.run([git, *args], cwd=str(cwd) if cwd else None,
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "git timed out"
    except OSError as e:
        return 1, f"git failed: {e}"
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def source_state() -> dict:
    """What is in the isolated engine tree right now."""
    src = engine_source_dir()
    present = (src / ".git").is_dir()
    ref = commit = ""
    if present:
        rc, out = _git("rev-parse", "--abbrev-ref", "HEAD", cwd=src, timeout=20)
        ref = out.strip() if rc == 0 else ""
        rc, out = _git("rev-parse", "--short", "HEAD", cwd=src, timeout=20)
        commit = out.strip() if rc == 0 else ""
    return {
        "present": present,
        "path": str(src),
        "ref": ref or None,
        "commit": commit or None,
    }


def installed_version() -> str | None:
    """The vLLM version installed in the isolated venv (dist-info scan, no import)."""
    site = isolated_venv() / "lib"
    if not site.is_dir():
        return None
    found: list[str] = []
    for lib in site.iterdir():
        if not lib.is_dir() or not lib.name.startswith("python"):
            continue
        sp = lib / "site-packages"
        if not sp.is_dir():
            continue
        for d in sp.glob("vllm-*.dist-info"):
            version = d.name[len("vllm-"):-len(".dist-info")]
            if version:
                found.append(version)
    return sorted(found)[-1] if found else None


def installed_state() -> dict:
    """The isolated venv + the engine inside it."""
    py = isolated_python()
    return {
        "version": installed_version(),
        "python": str(py) if py.exists() else None,
        "isolated": True,
    }


def status() -> dict:
    """The full engine picture (what the TUI / WebUI show)."""
    return {
        "root": str(engine_root()),
        "venv": str(isolated_venv()),
        "source": source_state(),
        "installed": installed_state(),
    }


# ---- the pull itself ----------------------------------------------------------


def _pip_install(src: Path, on_log: Callable[[str], None] | None = None) -> tuple[int, str]:
    """Install the checkout into the isolated venv (editable). The seam."""
    py = isolated_python()
    if not py.exists():
        return 127, f"isolated venv python not found: {py}"
    cmd = [str(py), "-m", "pip", "install", "-e", str(src)]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    except subprocess.TimeoutExpired:
        return 124, "pip install timed out"
    except OSError as e:
        return 1, f"pip failed: {e}"
    out = (p.stdout or "") + (p.stderr or "")
    if on_log is not None:
        for line in out.splitlines()[-20:]:
            on_log(line)
    return p.returncode, out


def clone_source(ref: str | None = None, on_log: Callable[[str], None] | None = None) -> tuple[int, str]:
    """Shallow-clone (or update) the vLLM project files in the isolated tree."""
    root = engine_root()
    src = engine_source_dir()
    root.mkdir(parents=True, exist_ok=True)
    if not (src / ".git").is_dir():
        args = ["clone", "--depth", "1"]
        if ref:
            args += ["--branch", ref]
        args += [ENGINE_REPO, str(src)]
        rc, out = _git(*args, timeout=3600)
        if on_log is not None:
            on_log(out.strip().splitlines()[-1] if out.strip() else "")
        if rc != 0:
            return rc, out
        return 0, out
    # already there: fetch the ref (or update the current one)
    rc, out = _git("fetch", "--depth", "1", "origin", ref or DEFAULT_BRANCH,
                   cwd=src, timeout=3600)
    if rc != 0:
        return rc, out
    rc, out = _git("checkout", "FETCH_HEAD", cwd=src, timeout=600)
    return rc, out


class EngineJob:
    """One background engine pull (clone → optional install)."""

    _counter = 0
    _counter_lock = None

    def __init__(self, ref: str | None = None, install: bool = True,
                 on_done: Callable[["EngineJob"], None] | None = None) -> None:
        EngineJob._counter_lock = getattr(EngineJob, "_counter_lock", None) or threading.Lock()
        with EngineJob._counter_lock:
            EngineJob._counter += 1
            self.id = f"engine-{EngineJob._counter}"
        self.ref = ref
        self.install = install
        self.status = "running"
        self.phase = "clone"
        self.progress = "准备中…"
        self.error = ""
        self.log = ""
        self.started_at = time.time()
        self.finished_at: float | None = None
        self.on_done = on_done
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _log(self, line: str) -> None:
        line = (line or "").strip()
        if not line:
            return
        with self._lock:
            self.progress = line[:120]
            self.log = (self.log + line + "\n")[-8000:]

    def _run(self) -> None:
        try:
            with self._lock:
                self.phase = "clone"
                self.progress = f"拉取 vLLM 源码 → {engine_source_dir()}"
            rc, out = clone_source(self.ref, on_log=self._log)
            if rc != 0:
                raise RuntimeError(out.strip().splitlines()[-1] if out.strip() else f"git failed (rc={rc})")
            if self.install:
                with self._lock:
                    self.phase = "install"
                    self.progress = "安装到隔离环境（可能需要数分钟）…"
                rc, out = _pip_install(engine_source_dir(), on_log=self._log)
                if rc != 0:
                    raise RuntimeError(out.strip().splitlines()[-1] if out.strip() else f"pip failed (rc={rc})")
            with self._lock:
                self.phase = "done"
                self.status = "done"
                self.progress = "引擎就绪"
                self.finished_at = time.time()
                hook = self.on_done
            if hook is not None:
                try:
                    hook(self)
                except Exception:
                    pass
        except Exception as e:
            with self._lock:
                self.status = "error"
                self.error = f"{type(e).__name__}: {e}"
                self.finished_at = time.time()

    def to_api(self) -> dict:
        with self._lock:
            return {
                "id": self.id,
                "ref": self.ref,
                "install": self.install,
                "status": self.status,
                "phase": self.phase,
                "progress": self.progress,
                "log": self.log,
                "error": self.error,
                "seconds": round((self.finished_at or time.time()) - self.started_at, 1),
            }


class EngineStore:
    """The in-memory engine-job table (one at a time; pruned to finished > 1 h)."""

    def __init__(self) -> None:
        self._jobs: dict[str, EngineJob] = {}
        self._lock = threading.Lock()

    def add(self, job: EngineJob) -> EngineJob:
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> EngineJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def running(self) -> EngineJob | None:
        with self._lock:
            for job in self._jobs.values():
                if job.status == "running":
                    return job
        return None

    def list_recent(self, max_age_s: float = 3600.0) -> list[dict]:
        now = time.time()
        with self._lock:
            jobs = list(self._jobs.values())
        out = []
        for j in jobs:
            if j.status != "running" and now - (j.finished_at or now) > max_age_s:
                continue
            out.append(j.to_api())
        out.sort(key=lambda d: d["id"])
        return out
