"""Service configuration: CLI flags > environment variables > defaults.

Every env-backed knob reads its environment variable in its ``default_factory``,
so constructing ``Settings()`` (or the ``Settings.from_env()`` alias) is all
that is needed — there is no second place to wire a new env var.
"""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from . import __version__ as _PKG_VERSION


def _env_str(name: str, default: str | None = None) -> str | None:
    v = os.environ.get(name)
    return v if v not in (None, "") else default


def _env_int(name: str, default: int | None = None) -> int | None:
    v = os.environ.get(name)
    if v in (None, ""):
        return default
    return int(v)


def _env_float(name: str, default: float | None = None) -> float | None:
    v = os.environ.get(name)
    if v in (None, ""):
        return default
    return float(v)


def default_hf_hub_root() -> Path:
    """Default model cache location (highest precedence first).

    0.11.0: the cache is NvLLM's own (<NVLLM_HOME>/hub, default
    ~/.nvllm/hub) — the purification contract is that NvLLM's models never
    mix with the system's HuggingFace cache. Explicit HF cache env vars keep
    higher precedence so an operator can override (e.g. mount a shared cache).
    """
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        v = os.environ.get(var)
        if v:
            return Path(v).expanduser()
    hf_home = os.environ.get("HF_HOME") or os.environ.get("HUGGINGFACE_HUB")
    if hf_home:
        return Path(hf_home).expanduser() / "hub"
    root = os.environ.get("NVLLM_HOME")
    if root:
        return Path(root).expanduser() / "hub"
    return Path.home() / ".nvllm" / "hub"


@dataclass
class Settings:
    # --- service ---
    host: str = field(default_factory=lambda: _env_str("NVLLM_HOST", "0.0.0.0"))
    port: int = field(default_factory=lambda: _env_int("NVLLM_PORT", 8004))

    # --- model discovery ---
    hf_hub_root: Path | None = field(default=None)  # None -> default_hf_hub_root()

    # --- scheduler / lifecycle ---
    # seconds a model stays loaded after its last request; -1 = keep forever, 0 = unload immediately
    default_keep_alive: int = field(default_factory=lambda: _env_int("NVLLM_KEEP_ALIVE", 300))
    # Max non-judge models resident at once (the judge is separate, always resident, never counted).
    # 1 = one model at a time (default; safe on shared/unified memory like DGX Spark). Raise it to
    # co-locate models, and lower worker_gpu_memory_utilization accordingly so they fit.
    max_models: int = field(default_factory=lambda: max(1, _env_int("NVLLM_MAX_MODELS", 1)))
    load_timeout: float = field(default_factory=lambda: _env_float("NVLLM_LOAD_TIMEOUT", 1800.0))
    # how often the monitor reaps crashed / expired workers (seconds)
    monitor_interval: float = field(default_factory=lambda: _env_float("NVLLM_MONITOR_INTERVAL", 2.0))

    # --- worker (vllm serve) ---
    worker_host: str = field(default_factory=lambda: _env_str("NVLLM_WORKER_HOST", "127.0.0.1"))
    worker_max_model_len: int | None = field(default_factory=lambda: _env_int("NVLLM_MAX_MODEL_LEN"))
    # Note: on DGX Spark (GB10) the OS/desktop uses a large share of the 128G
    # unified memory, so vLLM's default 0.92 fails at startup. 0.5 is a safe
    # default there; raise it on a dedicated machine.
    worker_gpu_memory_utilization: float | None = field(
        default_factory=lambda: _env_float("NVLLM_GPU_MEMORY_UTILIZATION", 0.5)
    )
    worker_max_num_seqs: int | None = field(default_factory=lambda: _env_int("NVLLM_MAX_NUM_SEQS"))
    # Cap on parallel kernel-JIT compile jobs (FlashInfer's run_ninja honors MAX_JOBS).
    # On shared/unified-memory boxes (DGX Spark) the default parallelism (~nproc)
    # OOM-kills nvcc mid-compile (SIGKILL / exit 137); 2-4 is safe there.
    # None = let FlashInfer/ninja choose (fine on a dedicated big-memory host).
    worker_max_jobs: int | None = field(default_factory=lambda: _env_int("NVLLM_WORKER_MAX_JOBS"))
    worker_trust_remote_code: bool = field(
        default_factory=lambda: os.environ.get("NVLLM_TRUST_REMOTE_CODE", "0") == "1"
    )
    # extra raw CLI args appended to every `vllm serve` invocation (shlex-split),
    # e.g. NVLLM_WORKER_EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser hermes"
    worker_extra_args: list[str] = field(
        default_factory=lambda: shlex.split(os.environ.get("NVLLM_WORKER_EXTRA_ARGS", ""))
    )
    # --- NVFP4 worker tuning (applied to nvfp4-quantized, non-judge workers) ---
    # Load format for NVFP4 workers. "auto" uses --load-format fastsafetensors
    # when the isolated venv actually has fastsafetensors (a declared vllm dep;
    # the fast multi-loader NVIDIA ships its NVFP4 checkpoints for); anything
    # else (e.g. "safetensors", "hf") is passed through verbatim.
    worker_load_format: str = field(
        default_factory=lambda: _env_str("NVLLM_LOAD_FORMAT", "auto") or "auto"
    )
    # Token budget per scheduling step for NVFP4 workers (the reference run on
    # GB10 uses 8192; vllm default is 2048). Applied as --max-num-batched-tokens.
    worker_max_batched_tokens: int = field(
        default_factory=lambda: _env_int("NVLLM_MAX_BATCHED_TOKENS", 8192) or 8192
    )
    # MTP speculative decoding ("auto" on by default for models that ship an MTP
    # head; "off" to disable; "on" forces it on any model that has the head — a
    # model WITHOUT the head is never spec-decoded, it would just fail to start).
    worker_speculative: str = field(
        default_factory=lambda: _env_str("NVLLM_SPECULATIVE", "auto") or "auto"
    )
    # How many tokens the MTP head drafts per step (reference run: 3).
    worker_spec_tokens: int = field(default_factory=lambda: _env_int("NVLLM_SPEC_TOKENS", 3) or 3)

    # --- routing (Router) ---
    router_judge: str | None = field(default_factory=lambda: _env_str("NVLLM_ROUTER_JUDGE"))
    # Optional whitelist of candidate repos ("org/name") the Router may route to;
    # empty = all supported models. Keeps routing to models that actually fit in memory.
    router_candidates: list[str] = field(
        default_factory=lambda: [c.strip() for c in os.environ.get("NVLLM_ROUTER_CANDIDATES", "").split(",") if c.strip()]
    )
    # judge backend: "vllm" (default) serves the judge via `vllm serve` and scores
    # the choice from the response's top_logprobs; "transformers" loads the judge
    # in-process (HuggingFace masked-next-token readout, one forward pass).
    router_backend: str = field(default_factory=lambda: _env_str("NVLLM_ROUTER_BACKEND", "vllm"))
    # how many top token logprobs to request from the judge for option scoring
    # (must be >= the number of candidates for a full distribution; 32 covers
    # realistic candidate counts and keeps the read cheap).
    router_top_logprobs: int = field(default_factory=lambda: max(1, _env_int("NVLLM_ROUTER_TOP_LOGPROBS", 32)))

    # --- misc ---
    # worker log dir; $NVLLM_LOG_DIR (set by install/systemd); None -> ~/.local/share/nvllm-serve/logs
    log_dir: Path | None = field(
        default_factory=lambda: (lambda v: Path(v).expanduser() if v else None)(os.environ.get("NVLLM_LOG_DIR"))
    )
    # ⚠️ field `state_root` (Path|None) vs METHOD `state_dir()` — different names on
    # purpose (same pattern as hf_hub_root / hub_root): a field and a method can
    # never share a name on this dataclass.
    # $NVLLM_STATE_DIR (set by install/systemd); None -> ~/.local/share/nvllm-serve
    state_root: Path | None = field(
        default_factory=lambda: (lambda v: Path(v).expanduser() if v else None)(os.environ.get("NVLLM_STATE_DIR"))
    )
    version: str = field(default_factory=lambda: _env_str("NVLLM_VERSION") or _PKG_VERSION)

    def hub_root(self) -> Path:
        return self.hf_hub_root or default_hf_hub_root()

    def logs_dir(self) -> Path:
        if self.log_dir:
            return Path(self.log_dir)
        return Path.home() / ".local" / "share" / "nvllm-serve" / "logs"

    def state_dir(self) -> Path:
        if self.state_root:
            return Path(self.state_root)
        return Path.home() / ".local" / "share" / "nvllm-serve"

    @classmethod
    def from_env(cls) -> "Settings":
        """Env-backed settings. Every env knob is read in its default_factory,
        so this is exactly ``cls()`` — kept as the documented entry point."""
        return cls()
