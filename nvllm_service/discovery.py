"""Scan the HuggingFace hub cache and build a model catalog.

Layout scanned (HF hub standard)::

    <hub_root>/models--<org>--<name>/
        refs/            one file per ref (main, tags/...); file content = commit sha
        snapshots/<sha>/ config.json, tokenizer_config.json, *.safetensors, ...
        blobs/           actual weight blobs (snapshots entries are symlinks)

Only the standard library is used here, so discovery can run without vLLM
installed.
"""
from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from .catalog import Capability, ModelInfo, is_decision_snapshot

log = logging.getLogger(__name__)

# model_type / architecture fragments that vLLM cannot (or should not) serve as a
# text/embedding engine -> listed but marked unsupported.
_UNSUPPORTED_TYPES = ("wan", "diffusers", "stable_diffusion", "cogvideox", "lumina")
_UNSUPPORTED_ARCHS = ("WanModel", "WanForTextToVideo", "Diffusion", "CogVideoX")

# heuristic: these model_type families are known embedding/pooling architectures
_EMBED_HINT_TYPES = ("nllb", "bert", "xlm-roberta", "gte", "bge", "ministral3", "jina")


def _load_json(path: Path) -> dict | None:
    try:
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj if isinstance(obj, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _refs_of(model_dir: Path) -> dict[str, str]:
    """ref name -> commit sha. 'main' maps to tag 'latest'."""
    refs: dict[str, str] = {}
    refs_dir = model_dir / "refs"
    if not refs_dir.is_dir():
        return refs
    for p in sorted(refs_dir.rglob("*")):
        if not p.is_file():
            continue
        try:
            sha = p.read_text().strip()
        except OSError:
            continue
        if not re.fullmatch(r"[0-9a-f]{7,64}", sha):
            continue
        ref = p.relative_to(refs_dir).as_posix()
        refs["main" if ref == "main" else ref.lstrip("tags/")] = sha
    return refs


def _weight_size(snapshot: Path) -> int:
    """Total weight bytes. HF snapshots are symlinks into blobs/, so symlinks
    must be followed (`stat`), not measured as links (`lstat` — that would
    report the ~50-byte link path instead of the multi-GB blob)."""
    total = 0
    for ext in ("*.safetensors", "*.bin", "*.gguf", "*.pt", "*.pth"):
        for p in snapshot.glob(ext):
            try:
                if p.is_symlink():
                    total += p.stat().st_size  # follow the symlink to the blob
                elif p.is_file():
                    total += p.lstat().st_size
            except OSError:
                pass
    return total


def _estimate_parameters(cfg: dict) -> int:
    """Rough parameter count for display (Ollama 'parameter_size' equivalent)."""
    if isinstance(cfg.get("num_parameters"), int):
        return int(cfg["num_parameters"])
    h = cfg.get("hidden_size") or (cfg.get("text_config") or {}).get("hidden_size")
    L = cfg.get("num_hidden_layers") or (cfg.get("text_config") or {}).get("num_hidden_layers")
    if not h or not L:
        return 0
    n = 12 * h * h * L  # standard dense transformer estimate
    moe = cfg.get("num_experts") or (cfg.get("text_config") or {}).get("num_experts")
    moe_int = cfg.get("moe_intermediate_size") or (cfg.get("text_config") or {}).get("moe_intermediate_size")
    if moe and moe_int:
        n += 3 * h * moe_int * moe * L
    vocab = cfg.get("vocab_size")
    if vocab:
        n += vocab * h
    return int(n)


def _group_is_nvfp4(g: dict) -> bool:
    """True if a single quantization config-group describes NVFP4 weights."""
    if str(g.get("format") or "").lower() == "nvfp4-pack-quantized":
        return True
    w = g.get("weights") or {}
    if isinstance(w, dict) and str(w.get("type") or "").lower() == "float" and w.get("num_bits") == 4:
        return True
    return False


def _config_is_nvfp4(q: dict) -> bool:
    """True if a quantization_config dict describes (at least partly) NVFP4.

    Handles every shape seen in the local pool:
      - quant_algo/quant_method == NVFP4 / W4A16_NVFP4  (NVIDIA modelopt)
      - MIXED_PRECISION / modelopt_mixed: one NVFP4 weight group + often an
        FP8 group (KV cache) - only the NVFP4 group counts
      - compressed-tensors (Nemotron 3.5 Embed/Rerank): nvfp4-pack-quantized group
    """
    if not isinstance(q, dict) or not q:
        return False
    algo = str(q.get("quant_algo") or q.get("quant_method") or "").lower()
    if "nvfp4" in algo:
        return True
    groups = q.get("config_groups") or {}
    if isinstance(groups, dict):
        return any(_group_is_nvfp4(g) for g in groups.values() if isinstance(g, dict))
    return False


def _nvfp4_scale_signals(snapshot: Path) -> bool:
    """Detect NVFP4 from weight-tensor scale names when the checkpoint ships no
    quantization_config at all (several NVIDIA NVFP4 models do).

    NVFP4 stores two scales per linear - weight_scale and weight_scale_2
    (the FP8 re-scaling of the packed FP4 weights) - plus input_scale for
    activations. That co-occurrence is NVFP4-specific; a single weight_scale
    alone is just generic quantization.
    """
    for idx in snapshot.glob("*.safetensors.index.json"):
        w = _load_json(idx)
        if not w:
            continue
        names = list((w.get("weight_map") or {}).keys())
        if not names:
            continue
        if any("weight_scale_2" in n for n in names):
            return True
        if any(n.endswith("weight_scale") for n in names) and any(n.endswith("input_scale") for n in names):
            return True
    return False


def _quantization(cfg: dict, snapshot: Path | None = None) -> str:
    """Normalized quantization label.

    NVFP4 in any of its spellings -> "nvfp4" (so the catalog, Router, doctor
    and CLI all agree); other schemes -> the raw lowercased algo/method; a
    checkpoint that ships no quantization_config -> "" unless its weight index
    carries the NVFP4 scale-tensor signature.
    """
    if _config_is_nvfp4(cfg.get("quantization_config") or {}):
        return "nvfp4"
    q = cfg.get("quantization_config") or {}
    if isinstance(q, dict) and q:
        return str(q.get("quant_algo") or q.get("quant_method") or "").lower()
    if snapshot is not None and _nvfp4_scale_signals(snapshot):
        return "nvfp4"
    return ""


# Structural config keys that mark a checkpoint as shipping an MTP (multi-token
# prediction) head - the draft head vLLM consumes with
# --speculative-config method mtp. Matched on the key (generic, never a
# specific repo), the same rule as decision-model detection.
_MTP_MARKER_KEYS = (
    "mtp_num_hidden_layers",
    "mtp_layers_block_type",
    "mtp_block_configs",
    "mtp_hybrid_override_pattern",
)


def _has_mtp_head(cfg: dict, text_cfg: dict) -> bool:
    """True if the snapshot ships an MTP head usable for spec-decode drafting."""
    for c in (cfg, text_cfg):
        if not isinstance(c, dict):
            continue
        for k in c:
            if str(k).lower() in _MTP_MARKER_KEYS:
                return True
    return False


def _detect_capabilities(cfg: dict, snapshot: Path) -> set[Capability]:
    caps: set[Capability] = set()
    archs = [str(a) for a in cfg.get("architectures", [])]
    mtype = str(cfg.get("model_type", "")).lower()
    any_arch = " ".join(archs).lower()

    if any(a.endswith("ForCausalLM") or a.endswith("ForConditionalGeneration") for a in archs):
        caps.add(Capability.COMPLETION)

    # pooling / embedding model? An explicit `pooling` key, a non-causal
    # decoder, or a known embedding family means the model serves embeddings.
    # The loose "embed" substring heuristic is only trusted for models that are
    # NOT chat decoders (ForCausalLM) — the guard applies to that branch alone.
    # (Explicit parentheses: `and` binds tighter than `or`, so without them the
    # guard would silently cover only the last disjunct — which is the intent.)
    if (
        cfg.get("pooling")
        or cfg.get("is_causal") is False
        or mtype in _EMBED_HINT_TYPES
        or (("embed" in mtype or "embed" in any_arch) and not any(a.endswith("ForCausalLM") for a in archs))
    ):
        caps.add(Capability.EMBEDDING)

    if cfg.get("vision_config") or "vision" in any_arch or "_vl" in mtype or mtype.endswith("_vl"):
        caps.add(Capability.VISION)
    if cfg.get("audio_config") or "audio" in any_arch or "whisper" in any_arch:
        caps.add(Capability.AUDIO)

    # tools: model ships a chat template (heuristic)
    tok_cfg = _load_json(snapshot / "tokenizer_config.json") or {}
    if tok_cfg.get("chat_template") or (tok_cfg.get("chat_template_jinja") is not None):
        if Capability.COMPLETION in caps:
            caps.add(Capability.TOOLS)

    # thinking: name/type heuristic
    if "reason" in mtype or "thinking" in mtype or "reason" in any_arch:
        caps.add(Capability.THINKING)

    return caps


def _is_unsupported(cfg: dict) -> str | None:
    mtype = str(cfg.get("model_type", "")).lower()
    archs = [str(a).lower() for a in cfg.get("architectures", [])]
    for t in _UNSUPPORTED_TYPES:
        if t in mtype:
            return f"model_type '{mtype}' is not servable by vLLM"
    for a in _UNSUPPORTED_ARCHS:
        if any(a.lower() in x for x in archs):
            return f"architecture '{a}' is not servable by vLLM"
    # diffusion / image-gen checkpoints usually lack a tokenizer
    return None


def _scan_one(model_dir: Path, hub_root: Path) -> list[ModelInfo]:
    m = model_dir.name
    if not m.startswith("models--"):
        return []
    inner = m[len("models--"):]
    if "--" not in inner:
        return []
    org, repo_name = inner.split("--", 1)
    repo = f"{org}/{repo_name}"

    refs = _refs_of(model_dir)
    if not refs:
        # no refs -> try the snapshots dir directly
        snap_root = model_dir / "snapshots"
        if not snap_root.is_dir():
            return []
        refs = {
            "latest": s.name
            for s in sorted(snap_root.iterdir())
            if s.is_dir() and re.fullmatch(r"[0-9a-f]{7,64}", s.name)
        }
    if not refs:
        return []

    results: list[ModelInfo] = []
    for tag, sha in refs.items():
        snapshot = model_dir / "snapshots" / sha
        if not snapshot.is_dir():
            continue
        cfg = _load_json(snapshot / "config.json") or {}
        text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
        hidden = cfg.get("hidden_size") or text_cfg.get("hidden_size") or 0
        ctx = cfg.get("max_position_embeddings") or text_cfg.get("max_position_embeddings") or 0

        caps = _detect_capabilities(cfg, snapshot)
        unsupported = _is_unsupported(cfg)
        if unsupported is None and not caps:
            unsupported = "could not determine any capability (no recognizable architecture)"
        if unsupported is None and not cfg.get("architectures"):
            unsupported = "no architectures in config.json (not a vLLM-servable model)"

        modified: datetime | None = None
        try:
            st = snapshot.stat()
            modified = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc)
        except OSError:
            pass

        info = ModelInfo(
            repo=repo,
            tag=tag,
            commit=sha,
            snapshot_dir=str(snapshot),
            size=_weight_size(snapshot),
            modified_at=modified,
            architectures=[str(a) for a in cfg.get("architectures", [])],
            model_type=str(cfg.get("model_type", "")),
            context_length=int(ctx),
            hidden_size=int(hidden),
            vocab_size=int(cfg.get("vocab_size") or text_cfg.get("vocab_size") or 0),
            parameter_count=_estimate_parameters({**text_cfg, **{k: v for k, v in cfg.items() if k not in text_cfg}}),
            quantization=_quantization(cfg, snapshot) or _quantization(text_cfg, snapshot),
            has_mtp=_has_mtp_head(cfg, text_cfg),
            embedding_length=int(hidden) if Capability.EMBEDDING in caps else None,
            capabilities=caps,
            supported=unsupported is None,
            note=unsupported or "",
            is_decision_model=is_decision_snapshot(snapshot, repo),
        )
        results.append(info)
    return results


def discover(hub_root: Path) -> list[ModelInfo]:
    """Scan <hub_root>/models--* and return the catalog, newest first."""
    hub_root = Path(hub_root).expanduser()
    models: list[ModelInfo] = []
    if not hub_root.is_dir():
        log.warning("HF hub root not found: %s", hub_root)
        return models
    for d in sorted(hub_root.iterdir()):
        if not d.is_dir() or not d.name.startswith("models--"):
            continue
        try:
            models.extend(_scan_one(d, hub_root))
        except Exception:
            log.exception("failed to scan %s", d)
    models.sort(key=lambda m: (m.modified_at or datetime.min.replace(tzinfo=timezone.utc)), reverse=True)
    return models


def by_name(catalog: list[ModelInfo], name: str) -> ModelInfo | None:
    """Resolve a name like 'org/name', 'org/name:tag' or 'name' (unique suffix match).

    Without a tag (or with the conventional 'latest' tag) any ref of the repo
    matches — HF caches usually only have 'main' — preferring main/latest.
    """
    name = name.strip()
    repo, _, tag = name.partition(":")
    if not tag:
        tag = "latest"

    def repo_match(m: ModelInfo) -> bool:
        # bare-name queries (e.g. "Llama-3.3-70B") match on the repo's last path segment
        return m.repo == repo or m.repo.split("/", 1)[-1] == repo

    pool = [m for m in catalog if repo_match(m) and (m.tag == tag or tag == "latest")]
    if pool:
        if tag == "latest":
            for pref in ("main", "latest"):
                for m in pool:
                    if m.tag == pref:
                        return m
            return pool[0]
        return pool[0]
    # case-insensitive fallback
    low = name.lower()
    ci = [m for m in catalog if m.name.lower() == low]
    if len(ci) == 1:
        return ci[0]
    return None
