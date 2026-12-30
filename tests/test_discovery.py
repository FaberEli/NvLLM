"""Catalog discovery and name resolution over a fake HF hub cache."""
from nvllm_service.catalog import Capability
from nvllm_service.discovery import by_name, discover


def _catalog(fake_hub):
    return discover(fake_hub)


def test_catalog_entries(fake_hub):
    catalog = _catalog(fake_hub)
    names = sorted(m.name for m in catalog)
    assert names == ["acme/DecisionLM:main", "acme/Embedder:main", "acme/TinyLM:main", "acme/WanVideo:main"]


def test_decision_model_flagged(fake_hub):
    """A model that ships model_router.yaml is flagged as a decision model; ordinary
    chat/embedding models are not."""
    catalog = _catalog(fake_hub)
    dm = next(m for m in catalog if m.repo == "acme/DecisionLM")
    assert dm.is_decision_model is True
    # a decision model is still a servable completion model (it's the router judge)
    assert Capability.COMPLETION in dm.capabilities and dm.supported
    for repo in ("acme/TinyLM", "acme/Embedder"):
        assert next(m for m in catalog if m.repo == repo).is_decision_model is False


def test_read_decision_info_parses_yaml(fake_hub):
    from nvllm_service.catalog import read_decision_info

    dm = next(m for m in _catalog(fake_hub) if m.repo == "acme/DecisionLM")
    info = read_decision_info(dm.snapshot_dir, "acme/DecisionLM")
    assert info.get("decision_model") is True
    assert info.get("base_model") == "Qwen3-4B"
    assert "decision model for routing" in info.get("description", "")
    # a non-decision model yields no decision info
    tiny = next(m for m in _catalog(fake_hub) if m.repo == "acme/TinyLM")
    assert read_decision_info(tiny.snapshot_dir, "acme/TinyLM") == {}


def test_decision_model_flagged_by_name_only(fake_hub):
    """A model whose repo name carries 'decision' is flagged even with NO marker file."""
    sha = "e" * 40
    mdir = fake_hub / "models--acme--RouterDecision"
    (mdir / "refs").mkdir(parents=True)
    (mdir / "refs" / "main").write_text(sha)
    snap = mdir / "snapshots" / sha
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"architectures": ["DecForCausalLM"], "model_type": "dec", "hidden_size": 32, "num_hidden_layers": 1, "vocab_size": 16}')
    (snap / "model.safetensors").write_bytes(b"\0" * 512)
    m = next(x for x in _catalog(fake_hub) if x.repo == "acme/RouterDecision")
    assert m.is_decision_model is True
    from nvllm_service.catalog import read_decision_info
    info = read_decision_info(m.snapshot_dir, "acme/RouterDecision")
    assert info.get("decision_model") is True and "name" in info.get("source", "")


def test_decision_model_flagged_by_config_json(fake_hub):
    """A model shipping decision_config.json (the StartLux marker) is flagged, and
    read_decision_info surfaces its readout format from the JSON."""
    import json as _json

    sha = "f" * 40
    mdir = fake_hub / "models--acme--StartLuxLike"
    (mdir / "refs").mkdir(parents=True)
    (mdir / "refs" / "main").write_text(sha)
    snap = mdir / "snapshots" / sha
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"architectures": ["DecForCausalLM"], "model_type": "dec", "hidden_size": 32, "num_hidden_layers": 1, "vocab_size": 16}')
    (snap / "decision_config.json").write_text(_json.dumps({"format": "lodestar-letter-readout-v1", "max_options_per_pass": 26, "letter_token_ids": [32, 33, 34]}))
    (snap / "model.safetensors").write_bytes(b"\0" * 512)
    m = next(x for x in _catalog(fake_hub) if x.repo == "acme/StartLuxLike")
    assert m.is_decision_model is True
    from nvllm_service.catalog import read_decision_info
    info = read_decision_info(m.snapshot_dir, "acme/StartLuxLike")
    assert info.get("source") == "decision_config.json"
    assert "lodestar-letter-readout" in info.get("description", "")
    assert "26" in info.get("parameter_size", "")


def test_regular_model_not_flagged(fake_hub):
    """An ordinary chat model (no marker file, no 'decision' in the name) is NOT
    flagged as a decision model."""
    sha = "0" * 40
    mdir = fake_hub / "models--acme--PlainChat"
    (mdir / "refs").mkdir(parents=True)
    (mdir / "refs" / "main").write_text(sha)
    snap = mdir / "snapshots" / sha
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"architectures": ["PlainForCausalLM"], "model_type": "plain", "hidden_size": 32, "num_hidden_layers": 1, "vocab_size": 16}')
    (snap / "model.safetensors").write_bytes(b"\0" * 512)
    m = next(x for x in _catalog(fake_hub) if x.repo == "acme/PlainChat")
    assert m.is_decision_model is False


def test_capabilities_detected(fake_hub):
    catalog = _catalog(fake_hub)
    tiny = next(m for m in catalog if m.repo == "acme/TinyLM")
    assert Capability.COMPLETION in tiny.capabilities
    assert Capability.TOOLS in tiny.capabilities  # ships a chat template
    emb = next(m for m in catalog if m.repo == "acme/Embedder")
    assert Capability.EMBEDDING in emb.capabilities
    assert Capability.COMPLETION not in emb.capabilities


def test_symlinked_weights_report_blob_size(fake_hub):
    """Real HF caches store snapshots as symlinks into blobs/ — the size must
    follow the link (the real blob), not measure the ~50-byte link path."""
    from nvllm_service.discovery import discover

    sha = "b" * 40
    mdir = fake_hub / "models--acme--Linked"
    (mdir / "refs").mkdir(parents=True)
    (mdir / "refs" / "main").write_text(sha)
    blob = mdir / "blobs" / "blob0"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(b"\0" * 5_000_000)  # 5 MB "weights"
    snap_dir = mdir / "snapshots" / sha
    snap_dir.mkdir(parents=True)
    (snap_dir / "config.json").write_text(
        '{"architectures": ["LinkedForCausalLM"], "model_type": "linked", "hidden_size": 64, "num_hidden_layers": 1, "vocab_size": 16}'
    )
    (snap_dir / "model.safetensors").symlink_to(blob)

    m = next(x for x in discover(fake_hub) if x.repo == "acme/Linked")
    assert m.size == 5_000_000


def test_pooling_chat_model_keeps_embedding_capability(fake_hub):
    """A chat decoder that also ships `pooling` (an embedding endpoint) keeps
    BOTH capabilities — pins the explicit-precedence embedding heuristic."""
    sha = "c" * 40
    mdir = fake_hub / "models--acme--Hybrid"
    (mdir / "refs").mkdir(parents=True)
    (mdir / "refs" / "main").write_text(sha)
    snap = mdir / "snapshots" / sha
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(
        '{"architectures": ["HybridForCausalLM"], "model_type": "hybrid", "pooling": "last", '
        '"hidden_size": 64, "num_hidden_layers": 1, "vocab_size": 16}'
    )
    (snap / "model.safetensors").write_bytes(b"\0" * 512)
    m = next(x for x in discover(fake_hub) if x.repo == "acme/Hybrid")
    assert Capability.COMPLETION in m.capabilities
    assert Capability.EMBEDDING in m.capabilities


def test_embed_substring_not_trusted_for_chat_decoders(fake_hub):
    """The loose 'embed' substring heuristic must not fire on a ForCausalLM
    chat decoder (the guard binds to that branch alone)."""
    sha = "d" * 40
    mdir = fake_hub / "models--acme--EmbedLite"
    (mdir / "refs").mkdir(parents=True)
    (mdir / "refs" / "main").write_text(sha)
    snap = mdir / "snapshots" / sha
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(
        '{"architectures": ["EmbedLiteForCausalLM"], "model_type": "embd", '
        '"hidden_size": 64, "num_hidden_layers": 1, "vocab_size": 16}'
    )
    (snap / "model.safetensors").write_bytes(b"\0" * 512)
    m = next(x for x in discover(fake_hub) if x.repo == "acme/EmbedLite")
    assert Capability.COMPLETION in m.capabilities
    assert Capability.EMBEDDING not in m.capabilities


def test_unsupported_model_flagged(fake_hub):
    catalog = _catalog(fake_hub)
    wan = next(m for m in catalog if m.repo == "acme/WanVideo")
    assert wan.supported is False
    assert "wan" in wan.note


def test_by_name_variants(fake_hub):
    catalog = _catalog(fake_hub)
    # full name with tag
    assert by_name(catalog, "acme/TinyLM:main").repo == "acme/TinyLM"
    # full name without tag (resolves to the 'main' ref)
    assert by_name(catalog, "acme/TinyLM").repo == "acme/TinyLM"
    # unique bare name
    assert by_name(catalog, "TinyLM").repo == "acme/TinyLM"
    # unknown
    assert by_name(catalog, "nope/Nope") is None


# ---- NVFP4 quantization detection + MTP head ----------------------------------

import json

_BASE_CFG = {
    "architectures": ["TinyLMForCausalLM"],
    "model_type": "tinylm",
    "hidden_size": 128,
    "num_hidden_layers": 2,
    "vocab_size": 512,
}


def _nvfp4_model(fake_hub, name, cfg, index_names=None):
    """Add one servable model to the fake hub with the given config dict.

    ``index_names`` optionally writes a model.safetensors.index.json whose
    weight_map carries those tensor names (the no-config scale-signal path).
    Reuses the fixture ref sha so the snapshot dir sits on the same ref.
    """
    mdir = fake_hub / f"models--acme--{name}"
    (mdir / "refs").mkdir(parents=True)
    sha = (fake_hub / "models--acme--TinyLM" / "refs" / "main").read_text().strip()
    snap = mdir / "snapshots" / sha
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps(cfg))
    (snap / "model.safetensors").write_bytes(b"\0" * 1024)
    if index_names is not None:
        (snap / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {n: "model.safetensors" for n in index_names}})
        )
    return next(m for m in discover(fake_hub) if m.repo == "acme/" + name)


def _cfg(quantization_config=None, **extra):
    cfg = dict(_BASE_CFG)
    if quantization_config is not None:
        cfg["quantization_config"] = quantization_config
    cfg.update(extra)
    return cfg


def test_quant_nvfp4_modelopt_shape(fake_hub):
    """quant_algo:NVFP4 + quant_method:modelopt (the classic NVIDIA shape)."""
    m = _nvfp4_model(fake_hub, "Q8", _cfg({
        "quant_algo": "NVFP4",
        "quant_method": "modelopt",
        "config_groups": {"group_0": {"weights": {"num_bits": 4, "type": "float"}}},
    }))
    assert m.quantization == "nvfp4"


def test_quant_w4a16_nvfp4_shape(fake_hub):
    m = _nvfp4_model(fake_hub, "D4", _cfg({"quant_algo": "W4A16_NVFP4", "quant_method": "modelopt"}))
    assert m.quantization == "nvfp4"


def test_quant_mixed_precision_modelopt_shape(fake_hub):
    """MIXED_PRECISION: the NVFP4 weight group must win over the FP8 group."""
    m = _nvfp4_model(fake_hub, "M27", _cfg({
        "quant_algo": "MIXED_PRECISION",
        "quant_method": "modelopt",
        "config_groups": {
            "group_0": {"weights": {"num_bits": 8, "type": "float"}, "input_activations": {"num_bits": 8, "type": "float"}},
            "group_1": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}},
        },
    }))
    assert m.quantization == "nvfp4"


def test_quant_mixed_precision_without_nvfp4_group_is_not_nvfp4(fake_hub):
    """An all-FP8 mixed checkpoint must NOT be misread as NVFP4."""
    m = _nvfp4_model(fake_hub, "F8", _cfg({
        "quant_algo": "MIXED_PRECISION",
        "quant_method": "modelopt",
        "config_groups": {"group_0": {"weights": {"num_bits": 8, "type": "float"}}},
    }))
    assert m.quantization == "mixed_precision"


def test_quant_compressed_tensors_nvfp4_group(fake_hub):
    m = _nvfp4_model(fake_hub, "E8", _cfg({
        "quant_method": "compressed-tensors",
        "config_groups": {"nvfp4": {"format": "nvfp4-pack-quantized"}},
    }))
    assert m.quantization == "nvfp4"


def test_quant_no_config_but_nvfp4_scale_tensors(fake_hub):
    """No quantization_config at all - the NVFP4 scale-tensor signature in the
    weight index is what identifies the checkpoint."""
    m = _nvfp4_model(
        fake_hub,
        "L70",
        _cfg(),
        index_names=[
            "model.layers.0.mlp.down_proj.weight",
            "model.layers.0.mlp.down_proj.weight_scale",
            "model.layers.0.mlp.down_proj.weight_scale_2",
            "model.layers.0.mlp.down_proj.input_scale",
        ],
    )
    assert m.quantization == "nvfp4"


def test_quant_no_config_generic_scale_tensors_is_not_nvfp4(fake_hub):
    """A bare weight_scale (FP8-style) without the NVFP4 signature stays blank."""
    m = _nvfp4_model(
        fake_hub,
        "G8",
        _cfg(),
        index_names=["model.layers.0.mlp.down_proj.weight", "model.layers.0.mlp.down_proj.weight_scale"],
    )
    assert m.quantization == ""


def test_quant_plain_model_stays_blank(fake_hub):
    catalog = next(m for m in discover(fake_hub) if m.repo == "acme/TinyLM")
    assert catalog.quantization == ""


def test_mtp_head_detected_from_top_level_keys(fake_hub):
    """mtp_num_hidden_layers / mtp_use_dedicated_embeddings (NVIDIA + decision families)."""
    m = _nvfp4_model(fake_hub, "MT1", _cfg(None, mtp_num_hidden_layers=1))
    assert m.has_mtp is True
    plain = next(m2 for m2 in discover(fake_hub) if m2.repo == "acme/TinyLM")
    assert plain.has_mtp is False


def test_mtp_head_detected_from_other_marker_keys(fake_hub):
    for key in ("mtp_layers_block_type", "mtp_block_configs", "mtp_hybrid_override_pattern"):
        m = _nvfp4_model(fake_hub, "MTP-" + key[:10], _cfg(None, **{key: "x"}))
        assert m.has_mtp is True, key


def test_mtp_head_detected_in_text_config(fake_hub):
    cfg = {"text_config": {"architectures": ["TinyLMForCausalLM"], "model_type": "tinylm", "mtp_num_hidden_layers": 1, "hidden_size": 128, "num_hidden_layers": 2, "vocab_size": 512}}
    m = _nvfp4_model(fake_hub, "MT2", cfg)
    assert m.has_mtp is True
