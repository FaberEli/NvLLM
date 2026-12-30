"""Settings env-var wiring (deterministic: no GPU, no network, no subprocesses)."""
from __future__ import annotations

from pathlib import Path


def test_log_dir_env(monkeypatch, tmp_path: Path) -> None:
    """NVLLM_LOG_DIR is honored (install.sh / the systemd unit rely on it)."""
    from nvllm_service.config import Settings

    monkeypatch.setenv("NVLLM_LOG_DIR", str(tmp_path / "logs"))
    s = Settings.from_env()
    assert s.log_dir == tmp_path / "logs"
    assert s.logs_dir() == tmp_path / "logs"


def test_log_dir_default(monkeypatch) -> None:
    """Without NVLLM_LOG_DIR, logs go to the shared-data default under $HOME."""
    from nvllm_service.config import Settings

    monkeypatch.delenv("NVLLM_LOG_DIR", raising=False)
    s = Settings.from_env()
    assert s.log_dir is None
    assert s.logs_dir() == Path.home() / ".local" / "share" / "nvllm-serve" / "logs"


def test_worker_extra_args_env(monkeypatch) -> None:
    """Regression guard: NVLLM_WORKER_EXTRA_ARGS is shlex-split (not word-split)."""
    from nvllm_service.config import Settings

    monkeypatch.setenv("NVLLM_WORKER_EXTRA_ARGS", "--enable-auto-tool-choice --tool-call-parser hermes")
    s = Settings.from_env()
    assert s.worker_extra_args == ["--enable-auto-tool-choice", "--tool-call-parser", "hermes"]


def test_worker_extra_args_unset(monkeypatch) -> None:
    from nvllm_service.config import Settings

    monkeypatch.delenv("NVLLM_WORKER_EXTRA_ARGS", raising=False)
    s = Settings.from_env()
    assert s.worker_extra_args == []


def _clean_hub_env(monkeypatch) -> None:
    for var in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME",
                "HUGGINGFACE_HUB", "NVLLM_HOME"):
        monkeypatch.delenv(var, raising=False)


def test_hub_root_defaults_to_nvllm_home(monkeypatch) -> None:
    """0.11.0: the model cache is NvLLM's own (<NVLLM_HOME>/hub), not the
    system ~/.cache/huggingface."""
    from nvllm_service import config

    _clean_hub_env(monkeypatch)
    assert config.default_hf_hub_root() == Path.home() / ".nvllm" / "hub"
    s = config.Settings()
    assert s.hub_root() == Path.home() / ".nvllm" / "hub"


def test_hub_root_honors_nvllm_home(monkeypatch, tmp_path) -> None:
    from nvllm_service import config

    _clean_hub_env(monkeypatch)
    monkeypatch.setenv("NVLLM_HOME", str(tmp_path / "nvllm"))
    assert config.default_hf_hub_root() == tmp_path / "nvllm" / "hub"


def test_hub_root_hf_env_still_wins(monkeypatch, tmp_path) -> None:
    """Explicit HF cache vars keep precedence over the NVLLM_HOME default."""
    from nvllm_service import config

    _clean_hub_env(monkeypatch)
    monkeypatch.setenv("NVLLM_HOME", str(tmp_path / "nvllm"))
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "shared"))
    assert config.default_hf_hub_root() == tmp_path / "shared"


# ---- NVFP4 worker tuning knobs -------------------------------------------------


def _clean_nvfp4_env(monkeypatch) -> None:
    for var in ("NVLLM_LOAD_FORMAT", "NVLLM_MAX_BATCHED_TOKENS", "NVLLM_SPECULATIVE", "NVLLM_SPEC_TOKENS"):
        monkeypatch.delenv(var, raising=False)


def test_nvfp4_knob_defaults(monkeypatch) -> None:
    """Defaults mirror the reference GB10 run: fastsafe auto / 8192 / auto spec / 3 tokens."""
    from nvllm_service.config import Settings

    _clean_nvfp4_env(monkeypatch)
    s = Settings.from_env()
    assert s.worker_load_format == "auto"
    assert s.worker_max_batched_tokens == 8192
    assert s.worker_speculative == "auto"
    assert s.worker_spec_tokens == 3


def test_nvfp4_knobs_env(monkeypatch) -> None:
    from nvllm_service.config import Settings

    _clean_nvfp4_env(monkeypatch)
    monkeypatch.setenv("NVLLM_LOAD_FORMAT", "safetensors")
    monkeypatch.setenv("NVLLM_MAX_BATCHED_TOKENS", "4096")
    monkeypatch.setenv("NVLLM_SPECULATIVE", "off")
    monkeypatch.setenv("NVLLM_SPEC_TOKENS", "5")
    s = Settings.from_env()
    assert s.worker_load_format == "safetensors"
    assert s.worker_max_batched_tokens == 4096
    assert s.worker_speculative == "off"
    assert s.worker_spec_tokens == 5


def test_nvfp4_knob_empty_string_falls_back(monkeypatch) -> None:
    """Empty env values are treated as unset (same rule as the other knobs)."""
    from nvllm_service.config import Settings

    _clean_nvfp4_env(monkeypatch)
    monkeypatch.setenv("NVLLM_LOAD_FORMAT", "")
    s = Settings.from_env()
    assert s.worker_load_format == "auto"
