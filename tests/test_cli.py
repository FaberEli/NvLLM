"""CLI client-command tests.

The CLI talks to a *real* server over HTTP (like `ollama` → `ollama serve`),
so we stand up the real app on a free port (same pattern as the `stub_server`
fixture) with `ensure()` pointed at the stub vLLM, and drive `cli.main()` with
explicit argv. No GPU, no vLLM, CI-safe.
"""
from __future__ import annotations

import httpx
import pytest

from nvllm_service import client as c
from nvllm_service import cli

# fixtures: live_server / nvllm_env live in conftest.py (shared)


def _load_model(url: str, model: str = "acme/TinyLM") -> None:
    r = httpx.post(
        f"{url}/api/chat",
        json={"model": model, "messages": [{"role": "user", "content": "hi"}], "stream": False},
    )
    assert r.status_code == 200


def _loaded_names(url: str) -> list[str]:
    return [m["name"] for m in httpx.get(f"{url}/api/ps").json()["models"]]


# ---- list --------------------------------------------------------------------


def test_list(nvllm_env, capsys):
    rc = cli.main(["list"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "NAME" in out and "MODIFIED" in out
    assert "acme/TinyLM:main" in out
    # unsupported model is listed, flagged
    assert "acme/WanVideo:main  (unservable)" in out
    assert "a" * 12 in out  # 12-hex ID


def test_list_alias_ls(nvllm_env, capsys):
    rc = cli.main(["ls"])
    assert rc == 0
    assert "acme/TinyLM:main" in capsys.readouterr().out


def test_list_prefix_filter(nvllm_env, capsys):
    rc = cli.main(["list", "acme/Embedder"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "acme/Embedder:main" in out
    assert "TinyLM" not in out


def test_list_no_match(nvllm_env, capsys):
    rc = cli.main(["list", "zzz/"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "no models matching" in out


# ---- ps ----------------------------------------------------------------------


def test_ps_empty(nvllm_env, capsys):
    rc = cli.main(["ps"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "no models loaded" in out


def test_ps_shows_loaded_model(nvllm_env, capsys):
    _load_model(nvllm_env)
    rc = cli.main(["ps"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "NAME" in out and "PROCESSOR" in out and "UNTIL" in out
    assert "acme/TinyLM:main" in out
    assert "100% GPU" in out


# ---- show --------------------------------------------------------------------


def test_show(nvllm_env, capsys):
    rc = cli.main(["show", "acme/TinyLM"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "TinyLMForCausalLM" in out
    assert "tinylm" in out
    assert "completion" in out
    assert "nvllm run acme/TinyLM" in out


def test_show_unknown(nvllm_env, capsys):
    rc = cli.main(["show", "nope/Nope"])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


# ---- unload (the model-unload command; `nvllm stop` stops the *service*) ---------


def test_unload(nvllm_env, capsys):
    _load_model(nvllm_env)
    assert "acme/TinyLM:main" in _loaded_names(nvllm_env)
    rc = cli.main(["unload", "acme/TinyLM"])  # bare name must resolve server-side
    out = capsys.readouterr().out
    assert rc == 0
    assert "unloaded 'acme/TinyLM:main'" in out
    assert _loaded_names(nvllm_env) == []


def test_unload_not_loaded(nvllm_env, capsys):
    rc = cli.main(["unload", "acme/Embedder"])
    assert rc == 1
    assert "not loaded" in capsys.readouterr().err


# ---- run ---------------------------------------------------------------------


def test_run_oneshot(nvllm_env, capsys):
    rc = cli.main(["run", "acme/TinyLM", "hello"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Hello world" in out  # stub streams "Hello" + " world"


def test_run_oneshot_multiword_prompt(nvllm_env, capsys):
    rc = cli.main(["run", "acme/TinyLM", "tell", "me", "about", "cats"])
    assert rc == 0
    assert "Hello world" in capsys.readouterr().out


def test_run_unknown_model(nvllm_env, capsys):
    rc = cli.main(["run", "nope/Nope", "hello"])
    assert rc == 1
    assert "not found" in capsys.readouterr().err


def test_repl_scripted_session(nvllm_env, stub_captured):
    out: list[str] = []
    lines = iter(["/set temperature 0.1", "hello", "/bye"])

    def sink(*a, **k) -> None:
        out.append("".join(str(x) for x in a))

    rc = c.repl(
        nvllm_env,
        "acme/TinyLM",
        in_fn=lambda prompt: next(lines),
        out_fn=sink,
    )
    assert rc == 0
    joined = "".join(out)
    assert "Hello world" in joined
    assert "temperature = 0.1" in joined
    body = stub_captured[-1]
    assert body["temperature"] == 0.1  # /set value reached the worker request
    assert [m for m in body["messages"] if m["role"] == "user"][-1]["content"] == "hello"


def test_repl_clear_resets_history(nvllm_env, stub_captured):
    out: list[str] = []
    lines = iter(["first", "/clear", "second", "/bye"])
    c.repl(
        nvllm_env,
        "acme/TinyLM",
        in_fn=lambda prompt: next(lines),
        out_fn=lambda *a, **k: out.append("".join(str(x) for x in a)),
    )
    assert "conversation cleared" in "".join(out)
    last = stub_captured[-1]
    contents = [m["content"] for m in last["messages"]]
    assert "first" not in contents
    assert "second" in contents


def test_repl_help_and_eof(nvllm_env):
    out: list[str] = []
    lines = ["/help"]

    def in_fn(prompt: str) -> str:
        if lines:
            return lines.pop(0)
        raise EOFError  # simulate Ctrl-D

    c.repl(
        nvllm_env,
        "acme/TinyLM",
        in_fn=in_fn,
        out_fn=lambda *a, **k: out.append("".join(str(x) for x in a)),
    )
    joined = "".join(out)
    assert "/set temperature" in joined
    assert "/bye" in joined


def test_repl_unknown_command(nvllm_env):
    out: list[str] = []
    lines = iter(["/frob", "/bye"])
    c.repl(
        nvllm_env,
        "acme/TinyLM",
        in_fn=lambda prompt: next(lines),
        out_fn=lambda *a, **k: out.append("".join(str(x) for x in a)),
    )
    assert "unknown command '/frob'" in "".join(out)


# ---- refusals / help / version -------------------------------------------------


def test_pull_help_mentions_it_is_real(capsys):
    """`pull` is a real subcommand since 0.9.0 (HF download engine in the
    service); the bare top-level help must advertise it."""
    rc = cli.main(["help"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "nvllm pull MODEL" in out
    assert "nvllm webui" in out


def test_pull_bare_name_rejected(nvllm_env, capsys):
    """A name without an org/ prefix is rejected server-side (400)."""
    rc = cli.main(["pull", "llama3.2"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "org/name" in err


def test_pull_unknown_repo_error(nvllm_env, settings, monkeypatch, capsys):
    """A download that fails surfaces the job's error (CLI rc 1, no traceback)."""
    import nvllm_service.hf as h

    h.save_config(settings.state_dir(), {"mirror": "direct", "mirrors": []})  # no network probes

    def boom(*a, **k):
        raise RuntimeError("404: model not found")

    monkeypatch.setattr(h, "download", boom)
    rc = cli.main(["pull", "nope/Nope"])
    assert rc == 1
    assert "404: model not found" in capsys.readouterr().err


def test_pull_success_then_list(nvllm_env, settings, monkeypatch, capsys):
    """End-to-end: `nvllm pull` downloads (fake engine), and because the service
    re-scans the cache in place when the job finishes, the model appears in
    `nvllm list` WITHOUT a service restart."""
    import json as _json

    import nvllm_service.hf as h

    h.save_config(settings.state_dir(), {"mirror": "direct", "mirrors": []})  # no network probes

    hub = settings.hub_root()
    sha = "a" * 40  # any 40-hex ref; discovery is ref-agnostic for the listing

    def fake_download(repo_id, revision, cache_dir, endpoint, **kw):
        # build the cache entry the way the real engine would
        d = hub / f"models--{repo_id.replace('/', '--')}"
        (d / "refs").mkdir(parents=True, exist_ok=True)
        (d / "refs" / "main").write_text(sha)
        snap = d / "snapshots" / sha
        snap.mkdir(parents=True, exist_ok=True)
        (snap / "config.json").write_text(_json.dumps(
            {"architectures": ["FreshLMForCausalLM"], "model_type": "fresh", "hidden_size": 32,
             "num_hidden_layers": 1, "vocab_size": 64}
        ))
        (snap / "model.safetensors").write_bytes(b"\0" * 256)
        return str(snap)

    monkeypatch.setattr(h, "download", fake_download)
    rc = cli.main(["pull", "acme/FreshLM"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "pulling acme/FreshLM:main" in out
    assert "success" in out
    assert "acme/FreshLM is now in the local cache" in out
    # the catalog auto-refreshed: no service restart needed
    capsys.readouterr()
    assert cli.main(["list"]) == 0
    assert "acme/FreshLM:main" in capsys.readouterr().out


def test_pull_second_concurrent_rejected(nvllm_env, settings, monkeypatch, capsys):
    """One download at a time: a second pull while one is running gets a
    409 → rc 1 with an actionable message."""
    import threading

    import nvllm_service.hf as h

    h.save_config(settings.state_dir(), {"mirror": "direct", "mirrors": []})
    gate = threading.Event()

    def slow_download(*a, **k):
        gate.wait(5)  # block until the test releases it
        return str(settings.hub_root())

    monkeypatch.setattr(h, "download", slow_download)
    # start the first pull (it blocks in the job thread)
    import httpx as _httpx

    r = _httpx.post(f"{nvllm_env}/api/hf/pull", json={"model": "acme/Busy"})
    assert r.status_code == 200
    rc = cli.main(["pull", "acme/Second"])
    assert rc == 1
    assert "already running" in capsys.readouterr().err
    gate.set()  # let the blocked job finish (clean shutdown)


# NOTE: `rm` of a REAL model (guidance + rc 1) is covered by
# test_cli_create_list_rm — `rm` is now a real subcommand (virtual models),
# and `create` is no longer a refusal (see test_cli_create_*).


@pytest.mark.parametrize("cmd", ["push", "login", "cp"])
def test_other_refusals(cmd, capsys):
    assert cli.main([cmd]) == 1
    assert capsys.readouterr().out.strip()


def test_help(capsys):
    rc = cli.main(["help"])
    out = capsys.readouterr().out
    assert rc == 0
    for token in ("nvllm serve", "nvllm daemon", "nvllm list", "nvllm run",
                   "nvllm start", "nvllm stop", "nvllm restart", "nvllm status",
                   "nvllm tui", "nvllm webui", "nvllm components", "NVLLM_SERVER"):
        assert token in out


def test_no_args_prints_help(capsys):
    rc = cli.main([])
    out = capsys.readouterr().out
    assert rc == 0
    assert "nvllm serve" in out


# ---- components (the pieces NvLLM pulls into its own environment) ---------------


def test_components_status(nvllm_env, monkeypatch, capsys):
    from nvllm_service import components

    monkeypatch.setenv("NVLLM_VENV", "/nonexistent/venv")
    monkeypatch.setattr(components, "_pypi_query",
                        lambda package: {"releases": {"0.36.0": [], "2.8.0": []}})
    rc = cli.main(["components", "status"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "isolated venv:" in out
    assert "未安装" in out  # nothing in the (nonexistent) isolated venv
    assert "hf-cli" in out and "vllm-omni" in out


def test_components_install(nvllm_env, monkeypatch, capsys):
    from nvllm_service import components

    monkeypatch.setenv("NVLLM_VENV", "/nonexistent/venv")
    monkeypatch.setattr(components, "_pip_install", lambda spec, on_log=None: (0, "ok"))
    rc = cli.main(["components", "install", "hf-cli"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "component install started" in out
    assert "success" in out
    assert "组件已就绪" in out


# ---- did-you-mean (unknown commands) -------------------------------------------
# serve/daemon are special-cased in main() (not argparse subparsers), so the
# suggestion must cover them too — this is the `nvllm sever` case.


def test_unknown_command_suggests_serve(capsys):
    rc = cli.main(["sever"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "did you mean 'serve'" in err


def test_unknown_command_suggests_daemon(capsys):
    rc = cli.main(["damon"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "did you mean 'daemon'" in err


def test_version(nvllm_env, capsys):
    import nvllm_service

    rc = cli.main(["version"])
    out = capsys.readouterr().out
    assert rc == 0
    # assert against the real version so this does not break on every bump
    assert f"nvllm {nvllm_service.__version__}" in out
    assert f"server  nvllm-serve {nvllm_service.__version__}" in out


@pytest.mark.parametrize("flag", ["--version", "-V"])
def test_version_flag(flag, capsys):
    """`nvllm --version` / `-V` (the flag idiom install.sh's smoke test relies on)
    must print the version and exit 0 — not be rejected as an unknown command.

    Regression guard: the did-you-mean added in 0.8.0 ran before argparse and
    intercepted `--version` → rc 2, which made install.sh's `nvllm --version`
    smoke test fail and aborted the whole install before the symlink, the
    systemd service, and install.json were written.
    """
    import nvllm_service

    rc = cli.main([flag])
    out = capsys.readouterr().out
    assert rc == 0, f"`nvllm {flag}` should exit 0"
    assert f"nvllm {nvllm_service.__version__}" in out


# ---- create / rm (virtual models) -----------------------------------------------


def test_cli_create_list_rm(nvllm_env, capsys):
    assert cli.main(["create", "assistant", "--from", "acme/TinyLM", "--system", "be brief"]) == 0
    assert "created 'assistant'" in capsys.readouterr().out
    capsys.readouterr()
    cli.main(["list"])
    assert "assistant" in capsys.readouterr().out
    assert cli.main(["rm", "assistant"]) == 0
    assert "deleted 'assistant'" in capsys.readouterr().out
    # a real cache model: never deleted — guidance + non-zero exit
    assert cli.main(["rm", "acme/TinyLM"]) == 1
    assert "huggingface" in capsys.readouterr().out.lower()


def test_cli_create_validation_error(nvllm_env, capsys):
    assert cli.main(["create", "assistant", "--from", "nope/Nope"]) == 1
    assert "not found" in capsys.readouterr().err


def test_show_created_model_shows_wrapper(nvllm_env, capsys):
    """`nvllm show <virtual>` displays the injected system prompt + options."""
    assert cli.main(["create", "assistant", "--from", "acme/TinyLM", "--system", "be brief", "--temperature", "0.3"]) == 0
    capsys.readouterr()
    assert cli.main(["show", "assistant"]) == 0
    out = capsys.readouterr().out
    assert "system prompt:" in out
    assert "be brief" in out
    assert "temperature = 0.3" in out
    capsys.readouterr()
    cli.main(["rm", "assistant"])


# ---- router activation (nvllm router on/off/status) ----------------------------


def test_router_status_not_activated(nvllm_env, capsys):
    assert cli.main(["router", "status"]) == 0
    out = capsys.readouterr().out
    assert "not activated" in out
    # the decision model in the cache is listed
    assert "acme/DecisionLM:main" in out


def test_router_on_interactive_picks_judge(nvllm_env):
    out: list[str] = []
    lines = iter(["1"])  # pick the first (only) decision model

    rc = c.cmd_router(
        nvllm_env, "on",
        in_fn=lambda prompt: next(lines),
        out_fn=lambda *a, **k: out.append(" ".join(str(x) for x in a)),
    )
    joined = "".join(out)
    assert rc == 0
    assert "router activated" in joined
    assert "acme/DecisionLM" in joined


def test_router_on_with_recommend_then_pick(nvllm_env):
    out: list[str] = []
    lines = iter(["R", "1"])  # ask for a recommendation, then pick #1

    rc = c.cmd_router(
        nvllm_env, "on",
        in_fn=lambda prompt: next(lines),
        out_fn=lambda *a, **k: out.append(" ".join(str(x) for x in a)),
    )
    joined = "".join(out)
    assert rc == 0
    assert "recommend" in joined.lower()
    assert "router activated" in joined


def test_router_on_direct_judge_flag(nvllm_env, capsys):
    assert cli.main(["router", "on", "--judge", "acme/DecisionLM"]) == 0
    assert "router activated" in capsys.readouterr().out


def test_router_status_configured_then_off(nvllm_env, capsys):
    cli.main(["router", "on", "--judge", "acme/DecisionLM"])
    capsys.readouterr()
    assert cli.main(["router", "status"]) == 0
    out = capsys.readouterr().out
    assert "CONFIGURED" in out or "ACTIVE" in out
    assert "acme/DecisionLM" in out
    # deactivate
    assert cli.main(["router", "off"]) == 0
    assert "deactivated" in capsys.readouterr().out


def test_router_on_no_decision_model_reports_none(no_dm_live_server):
    """A hub with no decision model (no ``model_router.yaml``) surfaces an empty
    decision-model list, and ``nvllm router on`` reports activation failed + guidance."""
    # server side: the detection yields no decision models
    body = httpx.get(f"{no_dm_live_server}/api/router").json()
    assert body["decision_models"] == []
    # client side: `nvllm router on` against that cache reports the failure + guidance
    out: list[str] = []

    def _eof(prompt):
        raise EOFError  # never reached: the "no dms" branch returns before reading input

    rc = c.cmd_router(
        no_dm_live_server, "on",
        in_fn=_eof,
        out_fn=lambda *a, **k: out.append(" ".join(str(x) for x in a)),
    )
    assert rc == 1
    joined = "".join(out)
    assert "could not activate the router" in joined
    assert "no System One decision models" in joined
    assert "hf download" in joined


# ---- vision + tools (run + REPL) --------------------------------------------------


def _png(tmp_path):
    p = tmp_path / "x.png"
    p.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 8)
    return p


def test_cli_run_image_and_tools(nvllm_env, tmp_path, stub_captured, capsys):
    import json as _json

    img = _png(tmp_path)
    tf = tmp_path / "tools.json"
    tf.write_text(_json.dumps([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]))
    rc = cli.main(["run", "acme/TinyLM", "what is this?", "--image", str(img), "--tools", str(tf)])
    assert rc == 0
    body = stub_captured[-1]
    assert body["tools"][0]["function"]["name"] == "get_weather"
    parts = body["messages"][0]["content"]
    assert any(p.get("type") == "text" and p["text"] == "what is this?" for p in parts)
    assert any(p.get("type") == "image_url" for p in parts)


def test_repl_image_turn_and_tools(nvllm_env, tmp_path, stub_captured):
    img = _png(tmp_path)
    tf = tmp_path / "tools.json"
    tf.write_text('[{"type":"function","function":{"name":"t","parameters":{"type":"object"}}}]')
    lines = iter([str(img), f"/tools {tf}", "hello", "/bye"])
    c.repl(nvllm_env, "acme/TinyLM", in_fn=lambda prompt: next(lines), out_fn=lambda *a, **k: None)
    bodies = list(stub_captured)
    # image turn: the user message carries an image_url part
    parts = bodies[0]["messages"][0]["content"]
    assert any(p.get("type") == "image_url" for p in parts)
    # after /tools, the next turn carries the tool definitions
    assert bodies[1]["tools"][0]["function"]["name"] == "t"


def test_repl_bad_tools_file_message(nvllm_env, capsys):
    lines = iter(["/tools /no/such/file.json", "/bye"])
    outs = []
    c.repl(
        nvllm_env, "acme/TinyLM",
        in_fn=lambda prompt: next(lines),
        out_fn=lambda *a, **k: outs.append(" ".join(str(x) for x in a)),
    )
    assert any("could not load tools" in s for s in outs)


# ---- error paths ----------------------------------------------------------------


def test_server_down_clear_error(monkeypatch, capsys):
    monkeypatch.setenv("NVLLM_SERVER", "http://127.0.0.1:1")  # nothing listens on :1
    rc = cli.main(["list"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "nvllm serve" in err
    assert "NVLLM_SERVER" in err


def test_server_flag_beats_env(nvllm_env, monkeypatch, capsys):
    # --server pointing at a dead port must fail even though NVLLM_SERVER is live
    rc = cli.main(["list", "--server", "http://127.0.0.1:1"])
    assert rc == 1
    assert "nvllm serve" in capsys.readouterr().err
