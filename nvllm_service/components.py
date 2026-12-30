"""Component management — the pieces NvLLM pulls into its own environment.

Purified architecture (0.11.0): NvLLM itself is a *pure model service*. It
ships no inference engine and no download library. After install, the user
pulls three components from the control surfaces (TUI / WebUI) or the CLI —
all into NvLLM's own isolated venv, never into the system environment:

* hf-cli    the Hugging Face CLI (huggingface_hub). NvLLM drives the
  hf download console script as a subprocess to fetch models.
* vllm      the vLLM inference engine. Workers spawn one vllm serve
  subprocess per loaded model.
* vllm-omni the omni-modality extension (vllm-project/vllm-omni). A
  vllm-omni CLI (it intercepts vLLM's CLI: transparent without
  --omni, omni serving with it) plus a vLLM plugin entry point that
  registers the omni models.

Each component shows its *installed* version (a dist-info scan of the
isolated venv — no import, so a broken or absent venv never crashes the
service) and the *latest stable* release on PyPI (JSON query, disk-cached,
pre-releases filtered out). Installation is a job run in the resident
service (one at a time — a concurrent install gets 409) so it survives the
CLI/TUI going away.

CLI:

    nvllm components status
    nvllm components install vllm-omni [--version 0.34.0]

The two seams the tests monkeypatch: _pypi_query (the latest-version
lookup) and _pip_install (the actual pip install into the venv).
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

PYPI_JSON = "https://pypi.org/pypi/{package}/json"
LATEST_TTL = 600  # seconds — repeated screen loads do not re-query PyPI

# The component table: the three pullable pieces, nothing else.
COMPONENTS: dict[str, dict[str, str]] = {
    "hf-cli": {
        "package": "huggingface_hub",
        "entry": "hf",
        "desc": "Hugging Face CLI — model download (NvLLM calls it via subprocess)",
    },
    "vllm": {
        "package": "vllm",
        "entry": "vllm",
        "desc": "vLLM inference engine — workers run one vllm serve per model",
    },
    "vllm-omni": {
        "package": "vllm-omni",
        "entry": "vllm-omni",
        "desc": "vLLM-Omni omni-modality extension — omni/DiT/TTS/image/video models",
    },
}


# ---- locations (the isolated environment) ------------------------------------


def install_root() -> Path:
    """NvLLM's install root: $NVLLM_HOME, default ~/.nvllm."""
    return Path(os.environ.get("NVLLM_HOME") or str(Path.home() / ".nvllm")).expanduser()


def isolated_venv() -> Path:
    """The private venv components live in ($NVLLM_VENV, else <root>/venv)."""
    return Path(os.environ.get("NVLLM_VENV") or str(install_root() / "venv")).expanduser()


def isolated_python() -> Path:
    return isolated_venv() / "bin" / "python"


def venv_bin_dir() -> Path:
    return isolated_venv() / "bin"


# ---- latest stable version (PyPI) ---------------------------------------------


def _is_stable(version: str) -> bool:
    """True for plain stable versions (0.36.0); False for pre-releases.

    Pre-releases (0.34.0rc1, 2.7.0rc0) carry letters in the last dotted
    segment; stable releases are all-digit tuples.
    """
    return all(seg.isdigit() for seg in version.split("."))


def _pypi_query(package: str) -> dict | None:
    """Fetch the PyPI metadata for a package (the seam tests monkeypatch)."""
    import httpx

    try:
        r = httpx.get(PYPI_JSON.format(package=package), timeout=20.0)
        if r.status_code != 200:
            return None
        return r.json()
    except httpx.HTTPError:
        return None


def latest_stable(package: str) -> str | None:
    """The newest stable release of a package on PyPI (None when unreachable)."""
    data = _pypi_query(package)
    if not data:
        return None
    releases = data.get("releases") or {}
    stable = [v for v in releases if v and _is_stable(v)]
    if not stable:
        return None

    def key(v: str) -> tuple:
        return tuple(int(s) for s in v.split("."))

    return sorted(stable, key=key)[-1]

def _latest_cache_file() -> Path:
    """Where the latest-version lookup is cached (<state_dir>/components_latest.json)."""
    from .config import Settings  # lazy: avoid a cycle at import time

    return Settings().state_dir() / "components_latest.json"


def latest_versions() -> dict[str, str | None]:
    """Latest stable per component, disk-cached (LATEST_TTL seconds)."""
    cached: dict = {}
    try:
        cached = json.loads(_latest_cache_file().read_text(encoding="utf-8")).get("latest", {})
    except (OSError, ValueError):
        cached = {}
    out: dict[str, str | None] = {}
    now = time.time()
    changed = False
    for key, spec in COMPONENTS.items():
        pkg = spec["package"]
        hit = cached.get(pkg) or {}
        if hit.get("version") is not None and now - float(hit.get("checked_at", 0)) < LATEST_TTL:
            out[key] = hit.get("version")
        else:
            v = latest_stable(pkg)
            out[key] = v
            cached[pkg] = {"version": v, "checked_at": now}
            changed = True
    if changed:
        try:
            f = _latest_cache_file()
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps({"latest": cached}), encoding="utf-8")
            tmp.replace(f)
        except OSError:
            pass  # the cache is an optimization, never a failure
    return out


# ---- installed state (dist-info scan — no import, never crashes) --------------


def _venv_site_dirs() -> list[Path]:
    """The venv's site-packages dirs, via the venv's own interpreter.

    Cheap and authoritative (no torch import); the fallback is the standard
    layout computed from the venv python's version.
    """
    py = isolated_python()
    if py.exists():
        try:
            r = subprocess.run(
                [str(py), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                capture_output=True, text=True, timeout=30,
            )
            if r.returncode == 0 and r.stdout.strip():
                return [Path(r.stdout.strip())]
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        r = subprocess.run(
            [str(py), "-c", "import sys; print('.'.join(map(str, sys.version_info[:2])))"],
            capture_output=True, text=True, timeout=30,
        )
        if r.returncode == 0 and r.stdout.strip():
            return [isolated_venv() / "lib" / f"python{r.stdout.strip()}" / "site-packages"]
    except (OSError, subprocess.SubprocessError):
        pass
    return []


def installed_version(key: str) -> str | None:
    """The installed version of a component (dist-info scan; None = absent)."""
    spec = COMPONENTS.get(key)
    if spec is None:
        return None
    pkg = spec["package"]
    stem = pkg.replace("-", "_")
    for site in _venv_site_dirs():
        if not site.exists():
            continue
        for info in sorted(site.glob(f"{stem}-*.dist-info")):
            ver = info.name[len(stem) + 1 : -len(".dist-info")]
            if ver:
                return ver
    return None


def entry_present(key: str) -> bool:
    """Whether the component's console script exists in the venv's bin."""
    spec = COMPONENTS.get(key)
    if spec is None:
        return False
    return (venv_bin_dir() / spec["entry"]).exists()


def status() -> dict:
    """The full component picture for the control surfaces."""
    latest = latest_versions()
    comps: dict[str, Any] = {}
    for key, spec in COMPONENTS.items():
        version = installed_version(key)
        comps[key] = {
            "package": spec["package"],
            "entry": spec["entry"],
            "desc": spec["desc"],
            "installed": version is not None,
            "version": version,
            "latest": latest.get(key),
            "entry_present": entry_present(key),
        }
    return {
        "components": comps,
        "venv": str(isolated_venv()),
        "python": str(isolated_python()),
    }


# ---- installation (jobs in the resident service) ------------------------------


def _pip_install(spec: str, on_log: Callable[[str], None] | None = None) -> tuple[int, str]:
    """pip install SPEC into the *isolated* venv (the seam tests monkeypatch).

    Never the system python, never the service interpreter — components live
    in NvLLM's own environment.
    """
    py = isolated_python()
    if not py.exists():
        msg = f"isolated venv missing ({py}) — run scripts/install.sh first"
        if on_log:
            on_log(msg)
        return 127, msg
    cmd = [str(py), "-m", "pip", "install", "--upgrade", spec]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
    except subprocess.TimeoutExpired:
        return 124, "pip install timed out (2h) — retry or check the network"
    out = (r.stdout or "") + (r.stderr or "")
    if on_log:
        for line in out.splitlines()[-40:]:
            on_log(line)
    return r.returncode, out


@dataclass
class ComponentJob:
    id: str
    component: str
    spec: str  # what pip installs, e.g. "vllm-omni==0.34.0" or "vllm"
    status: str = "running"  # running | done | failed
    phase: str = "installing"  # installing | done | failed
    progress: str = ""
    log: str = ""
    error: str = ""
    started_at: float = field(default_factory=time.time)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def to_api(self) -> dict:
        return {
            "id": self.id,
            "component": self.component,
            "spec": self.spec,
            "status": self.status,
            "phase": self.phase,
            "progress": self.progress,
            "log": self.log[-4000:],
            "error": self.error,
            "seconds": round(time.time() - self.started_at, 1),
        }

    def run(self) -> None:
        """The worker thread: install the component, report state as it goes."""

        def feed(line: str) -> None:
            with self._lock:
                self.log += line + "\n"
                self.progress = line.strip()

        rc, out = _pip_install(self.spec, on_log=feed)
        with self._lock:
            if rc == 0:
                self.status = "done"
                self.phase = "done"
                ver = installed_version(self.component)
                self.progress = f"installed {self.component}" + (f" == {ver}" if ver else "")
            else:
                self.status = "failed"
                self.phase = "failed"
                tail = (out or "install failed").strip().splitlines()
                self.error = tail[-1] if tail else "install failed"
                if len(self.error) > 300:
                    self.error = self.error[-300:]


class ComponentStore:
    """One component install at a time (mirrors the pull-job semantics)."""

    def __init__(self) -> None:
        self.jobs: list[ComponentJob] = []
        self._lock = threading.Lock()
        self._n = 0

    def busy(self) -> bool:
        with self._lock:
            return any(j.status == "running" for j in self.jobs)

    def start(self, component: str, version: str | None = None) -> ComponentJob | None:
        """Start an install job; None when one is already running / unknown name."""
        if component not in COMPONENTS:
            return None
        with self._lock:
            if any(j.status == "running" for j in self.jobs):
                return None
            spec = COMPONENTS[component]["package"] + (f"=={version}" if version else "")
            self._n += 1
            job = ComponentJob(id=f"component-{self._n}", component=component, spec=spec)
            self.jobs.append(job)
        t = threading.Thread(target=job.run, daemon=True, name=f"nvllm-component-{component}")
        t.start()
        return job

    def get(self, job_id: str) -> ComponentJob | None:
        with self._lock:
            for j in self.jobs:
                if j.id == job_id:
                    return j
            return None

    def prune(self, max_age: float = 3600.0) -> None:
        with self._lock:
            self.jobs = [
                j for j in self.jobs if j.status == "running" or time.time() - j.started_at < max_age
            ]
