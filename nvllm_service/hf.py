"""HuggingFace Hub integration: mirrors, download, and cache management.

This is the client-side half of the "nvllm pull" command and the WebUI's
model pages. It talks to the Hub through "huggingface_hub" (the same library
the HF CLI uses), so "NvLLM integrates the HF CLI" means: the Hub CLI's
download engine, driven by NvLLM's own mirror config.

Design notes
------------
* No env mutation. The mirror is passed per call via snapshot_download
  (endpoint=...) / HfApi (endpoint=...) — never via HF_ENDPOINT, so a stale
  env var cannot shadow the user's setting and a download started from the
  WebUI cannot leak its endpoint into other processes.
* Mirror config lives in "<state_dir>/hf.json" (the same state dir the server
  uses), so the WebUI and the CLI share one source of truth:

      {"mirror": "auto" | "direct" | "<url>",
       "mirrors": ["https://hf-mirror.com"],
       "endpoint_cache": {"url": "...", "checked_at": 1764540000}}

* Auto selection (mirror == "auto"): probe the official endpoint and each
  configured mirror (a cheap GET /api/models?limit=1), use the first
  reachable one, and cache the choice for ENDPOINT_TTL seconds so repeated
  pulls do not re-probe. If nothing is reachable the official endpoint is
  used anyway (the error it produces is the honest one).
* Cache management is just filesystem: models live in
  "<hub_root>/models--<org>--<name>/". Listing = scan dirs; delete =
  rmtree (guarded to the exact "models--" naming).
"""
from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Callable

OFFICIAL_ENDPOINT = "https://huggingface.co"
DEFAULT_MIRRORS = ["https://hf-mirror.com"]
# how long an auto-picked endpoint is trusted before re-probing
ENDPOINT_TTL = 600.0

ProgressFn = Callable[[dict], None]


# ---- config -----------------------------------------------------------------


def _config_path(state_dir: str | Path) -> Path:
    return Path(state_dir) / "hf.json"


def load_config(state_dir: str | Path) -> dict:
    """The mirror config; absent/corrupt file yields the defaults."""
    cfg: dict = {"mirror": "auto", "mirrors": list(DEFAULT_MIRRORS)}
    try:
        raw = json.loads(_config_path(state_dir).read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            m = raw.get("mirror")
            if isinstance(m, str) and m:
                cfg["mirror"] = m
            mir = raw.get("mirrors")
            if isinstance(mir, list) and all(isinstance(x, str) and x.startswith("http") for x in mir):
                cfg["mirrors"] = mir
            ec = raw.get("endpoint_cache")
            if isinstance(ec, dict) and isinstance(ec.get("url"), str):
                cfg["endpoint_cache"] = ec
    except (OSError, ValueError):
        pass
    return cfg


def save_config(state_dir: str | Path, cfg: dict) -> Path:
    """Persist the mirror config (atomic tmp+rename, like the other stores)."""
    path = _config_path(state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def clear_endpoint_cache(state_dir: str | Path) -> None:
    """Force the next auto-selection to re-probe (e.g. after the config changed)."""
    cfg = load_config(state_dir)
    cfg.pop("endpoint_cache", None)
    save_config(state_dir, cfg)


# ---- name parsing -------------------------------------------------------------


def parse_ref(name: str) -> tuple[str, str]:
    """'org/name' | 'org/name:tag' -> (repo_id, revision). Bare 'name' is rejected."""
    name = (name or "").strip()
    repo, _, tag = name.partition(":")
    repo = repo.strip()
    tag = tag.strip() or "main"
    if "/" not in repo:
        raise ValueError(f"model name must be 'org/name' (optionally ':tag'): got '{name}'")
    return repo, tag


# ---- endpoint probing / selection ----------------------------------------------


def probe_endpoint(endpoint: str, timeout: float = 5.0) -> tuple[bool, float]:
    """Cheap reachability probe: (reachable, latency_ms). Never raises."""
    import httpx

    endpoint = (endpoint or "").rstrip("/")
    started = time.monotonic()
    try:
        r = httpx.get(f"{endpoint}/api/models?limit=1", timeout=timeout, follow_redirects=True)
        ok = r.status_code in (200, 401, 403)
        return ok, (time.monotonic() - started) * 1000.0
    except httpx.HTTPError:
        return False, (time.monotonic() - started) * 1000.0


def candidates_for(cfg: dict) -> list[str]:
    """Probe order for 'auto': official first, then the configured mirrors."""
    out = [OFFICIAL_ENDPOINT.rstrip("/")]
    for m in cfg.get("mirrors", []):
        m = m.rstrip("/")
        if m and m not in out:
            out.append(m)
    return out


def choose_endpoint(cfg: dict, *, direct: bool = False, mirror: str | None = None,
                    state_dir: str | Path | None = None) -> tuple[str, str]:
    """Pick the Hub endpoint. Returns (endpoint, source).

    source is one of: 'forced' (an explicit mirror URL / --mirror flag),
    'direct' (the official endpoint forced), 'auto' (probe result, cached
    when state_dir is given), 'fallback' (nothing reachable — official, so
    the resulting error is the honest one).
    """
    m = (mirror or cfg.get("mirror") or "auto").strip()
    if direct or m == "direct":
        return OFFICIAL_ENDPOINT, "direct"
    if m not in ("auto",):
        return m.rstrip("/"), "forced"

    if state_dir is not None:
        ec = cfg.get("endpoint_cache")
        if isinstance(ec, dict) and ec.get("url"):
            checked = ec.get("checked_at")
            if isinstance(checked, (int, float)) and time.time() - checked < ENDPOINT_TTL:
                return str(ec["url"]).rstrip("/"), "auto"
        probe = _probe_all(cfg)
        chosen = probe[0]["endpoint"] if probe else OFFICIAL_ENDPOINT
        source = "auto" if probe else "fallback"
        to_save = dict(cfg)
        to_save["endpoint_cache"] = {"url": chosen, "checked_at": time.time(),
                                     "probes": [dict(p) for p in probe]}
        save_config(state_dir, to_save)
        return chosen.rstrip("/"), source
    probe = _probe_all(cfg)
    return (probe[0]["endpoint"] if probe else OFFICIAL_ENDPOINT).rstrip("/"), ("auto" if probe else "fallback")


def _probe_all(cfg: dict, timeout: float = 5.0) -> list[dict]:
    """Probe all candidates, reachable ones first. [] if none reachable."""
    results = []
    for url in candidates_for(cfg):
        ok, ms = probe_endpoint(url, timeout=timeout)
        results.append({"endpoint": url, "ok": ok, "latency_ms": round(ms, 1)})
    return [r for r in results if r["ok"]]


# ---- download (progress hook) ---------------------------------------------------


def make_progress_class(hook: ProgressFn | None):
    """A tqdm subclass that forwards progress to the hook.

    snapshot_download builds its bars via tqdm_class(desc=..., total=...,
    unit=...); each bar's update() calls hook({'desc','done','total'}).
    hook None -> plain tqdm behaviour (still safe).
    """
    from tqdm import tqdm

    class _Bar(tqdm):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            self._hook = hook

        def update(self, n: float = 1) -> float:
            r = super().update(n)
            if self._hook is not None:
                try:
                    self._hook({"desc": str(self.desc or ""), "done": int(self.n), "total": self.total})
                except Exception:
                    pass
            return r

    return _Bar


def download(repo_id: str, revision: str, cache_dir: str | Path, endpoint: str,
             *, on_progress: ProgressFn | None = None, token: str | None = None,
             max_workers: int = 8) -> str:
    """Download (or verify) a model snapshot into the HF cache.

    Returns the snapshot directory. on_progress receives {'desc','done','total'}
    as the download bars advance (called from worker threads — keep it cheap
    and thread-safe; the caller aggregates).
    """
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id,
        revision=revision,
        cache_dir=str(cache_dir),
        endpoint=endpoint,
        token=token,
        max_workers=max_workers,
        tqdm_class=make_progress_class(on_progress),
    )
    return str(path)


# ---- cache listing / deletion ---------------------------------------------------


def cache_entries(cache_dir: str | Path) -> list[dict]:
    """Scan <cache_dir>/models--* -> [{'repo','dir','refs','size_bytes'}]."""
    root = Path(cache_dir)
    out: list[dict] = []
    if not root.is_dir():
        return out
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not d.name.startswith("models--"):
            continue
        inner = d.name[len("models--"):]
        if "--" not in inner:
            continue
        repo = inner.replace("--", "/", 1)
        refs: list[str] = []
        refs_dir = d / "refs"
        if refs_dir.is_dir():
            for p in sorted(refs_dir.rglob("*")):
                if p.is_file():
                    refs.append(p.name)
        out.append({"repo": repo, "dir": str(d), "refs": refs, "size_bytes": _du(d)})
    return out


def _du(d: Path) -> int:
    total = 0
    for p in d.rglob("*"):
        try:
            if p.is_symlink():
                total += p.stat().st_size
            elif p.is_file():
                total += p.lstat().st_size
        except OSError:
            pass
    return total


def remove_from_cache(cache_dir: str | Path, repo: str) -> str:
    """Delete <cache_dir>/models--<org>--<name> exactly. Raises ValueError when
    the name does not map to a correctly-named cache dir (no traversal)."""
    repo = (repo or "").strip()
    if "/" not in repo:
        raise ValueError(f"repo must be 'org/name': got '{repo}'")
    root = Path(cache_dir)
    target = root / f"models--{repo.replace('/', '--')}"
    if not target.is_dir():
        raise FileNotFoundError(f"no cache entry for '{repo}' under {root}")
    if target.parent != root:  # paranoia: the mapping must stay inside the cache
        raise ValueError(f"refusing to delete outside the HF cache: {target}")
    shutil.rmtree(target)
    return str(target)


def info(repo_id: str, endpoint: str, *, timeout: float = 10.0, token: str | None = None) -> dict:
    """Hub-side metadata for a repo (total size, stats) — used by pull."""
    del timeout  # HfApi applies its own timeout
    from huggingface_hub import HfApi

    api = HfApi(endpoint=endpoint.rstrip("/"), token=token)
    mi = api.model_info(repo_id)
    total = 0
    try:
        for f in mi.siblings:
            if f.size is not None:
                total += int(f.size)
    except Exception:
        total = 0
    return {
        "repo": repo_id,
        "sha": (mi.sha or "")[:12],
        "downloads": int(mi.downloads or 0),
        "likes": int(mi.likes or 0),
        "size_bytes": total,
        "last_modified": str(mi.lastCommit or ""),
    }


# ---- download jobs (run in the resident service; polled by CLI + WebUI) -----------


class PullJob:
    """One background model download.

    Progress is aggregated from the tqdm bars snapshot_download builds:
    "Fetching N files" sets the file count, "Downloading bytes" is the total
    bytes stream (done is running bytes). The lock makes to_api() safe while
    the worker threads update.
    """

    _counter = 0
    _counter_lock = None

    def __init__(self, repo: str, revision: str, endpoint: str, source: str,
                 cache_dir: Path, token: str | None = None,
                 on_done: Callable[["PullJob"], None] | None = None) -> None:
        PullJob._counter_lock = getattr(PullJob, "_counter_lock", None) or threading.Lock()
        with PullJob._counter_lock:
            PullJob._counter += 1
            self.id = f"pull-{PullJob._counter}"
        self.repo = repo
        self.revision = revision
        self.endpoint = endpoint
        self.source = source
        self.cache_dir = cache_dir
        self.token = token
        self.status = "running"
        self.error = ""
        self.snapshot_dir = ""
        self.files_total = 0
        self.files_done = 0
        self.bytes_done = 0
        self.bytes_total = 0
        self.started_at = time.time()
        self.finished_at: float | None = None
        self.on_done = on_done  # called once, on the job thread, when status flips to 'done'
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        def on_progress(info: dict) -> None:
            desc = info["desc"]
            with self._lock:
                if desc.startswith("Fetching"):
                    if info["total"]:
                        self.files_total = int(info["total"])
                    self.files_done = int(info["done"])
                elif "Downloading bytes" in desc:
                    if info["total"]:
                        self.bytes_total = int(info["total"])
                    self.bytes_done = max(self.bytes_done, int(info["done"]))

        try:
            self.snapshot_dir = download(
                self.repo, self.revision, self.cache_dir, self.endpoint,
                on_progress=on_progress, token=self.token,
            )
            with self._lock:
                self.status = "done"
                self.files_done = self.files_total
                self.finished_at = time.time()
                hook = self.on_done
            if hook is not None:
                try:
                    hook(self)  # e.g. the service re-scans the catalog in place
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
                "id": self.id, "repo": self.repo, "revision": self.revision,
                "endpoint": self.endpoint, "source": self.source,
                "status": self.status, "error": self.error,
                "files_total": self.files_total, "files_done": self.files_done,
                "bytes_done": self.bytes_done, "bytes_total": self.bytes_total,
                "seconds": round((self.finished_at or time.time()) - self.started_at, 1),
                "snapshot_dir": self.snapshot_dir,
            }


class JobStore:
    """The in-memory job table (one per pull; pruned to finished > 1 h)."""

    def __init__(self) -> None:
        self._jobs: dict[str, PullJob] = {}
        self._lock = threading.Lock()

    def add(self, job: PullJob) -> PullJob:
        with self._lock:
            self._jobs[job.id] = job
        return job

    def get(self, job_id: str) -> PullJob | None:
        with self._lock:
            return self._jobs.get(job_id)

    def latest(self) -> PullJob | None:
        with self._lock:
            if not self._jobs:
                return None
            return max(self._jobs.values(), key=lambda j: j.started_at)

    def list_recent(self, max_age_s: float = 3600.0) -> list[dict]:
        with self._lock:
            now = time.time()
            recent = [j for j in self._jobs.values() if now - j.started_at < max_age_s]
        return [j.to_api() for j in sorted(recent, key=lambda j: j.started_at, reverse=True)]

    def running(self) -> PullJob | None:
        with self._lock:
            for j in self._jobs.values():
                if j.status == "running":
                    return j
        return None


def default_state_dir() -> Path:
    """Same state dir the server uses (NVLLM_STATE_DIR wins, then the install
    root's state/, else the XDG default)."""
    v = os.environ.get("NVLLM_STATE_DIR")
    if v:
        return Path(v).expanduser()
    home = Path(os.environ.get("NVLLM_HOME") or str(Path.home() / ".nvllm"))
    if (home / "state").is_dir():
        return home / "state"
    return Path.home() / ".local" / "share" / "nvllm-serve"
