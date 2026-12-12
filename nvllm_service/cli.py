"""Command-line entry.

``nvllm`` (console script) and ``python -m nvllm_service`` are the same
Ollama-style subcommand CLI: serve / list / run / ps / stop / show / launch /
version. No arguments prints help.
"""
from __future__ import annotations

import argparse
import difflib
import logging
import os
import shutil
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import __version__, client, daemon, launch, webui
from .config import Settings
from .main import create_app


def attach_file_logging(logs_dir: Path | str) -> Path:
    """Also write service logs to ``<logs_dir>/service.log`` (rotating).

    Under systemd the service's stderr goes to journald, but the file log is
    the one ``nvllm logs`` reads (and works the same in the foreground). One
    handler on the root logger captures nvllm's loggers; uvicorn's propagate
    to root as well. Returns the service-log path.
    """
    logs_dir = Path(logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)
    target = logs_dir / "service.log"
    handler = RotatingFileHandler(target, maxBytes=10 * 1024 * 1024, backupCount=3, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)
    return target


def _preflight_vllm() -> None:
    """Fail fast, with actionable guidance, if the vLLM engine binary is missing.

    Without this, the absence of vLLM would only surface on the first request,
    deep inside worker spawn (a confusing 'worker exited' error). Reuses the
    same resolution the worker manager uses, so what we check is what we'd run.
    """
    from .workers import _vllm_bin

    bin_path = _vllm_bin()
    if not os.path.isabs(bin_path) and shutil.which(bin_path) is None:
        sys.exit(
            "nvllm: the vLLM engine was not found on this system.\n"
            "  Install it with the one-click installer (from this repo):\n"
            "      scripts/install.sh\n"
            "  or, in the same Python environment as nvllm:\n"
            "      pip install 'vllm==0.31.0'   # validated baseline; see README\n"
        )


def run_server(argv: list[str] | None = None, prog: str = "nvllm serve") -> int:
    """Start the service (the whole body of the original `nvllm-serve` main)."""
    p = argparse.ArgumentParser(
        prog=prog,
        description="Ollama-style resident inference service backed by vLLM.",
    )
    p.add_argument("--version", action="version", version=f"{prog} {__version__}")
    p.add_argument("--host", default=None, help="bind host (default $NVLLM_HOST or 0.0.0.0)")
    p.add_argument("--port", type=int, default=None, help="bind port (default $NVLLM_PORT or 8004)")
    p.add_argument("--hf-hub-root", default=None, help="HuggingFace hub cache directory to scan")
    p.add_argument("--keep-alive", type=int, default=None, help="default idle seconds before unload (-1 keep, 0 immediate)")
    p.add_argument("--max-models", type=int, default=None, help="max non-judge models resident at once (default $NVLLM_MAX_MODELS or 1)")
    p.add_argument("--max-model-len", type=int, default=None, help="pass --max-model-len to workers")
    p.add_argument("--gpu-memory-utilization", type=float, default=None, help="pass to workers")
    p.add_argument("--router-judge", default=None, help="model name to act as the Router judge (a decision model, or any LLM)")
    p.add_argument("--router-candidates", default=None, help="comma-separated repos to restrict routing candidates (default: all supported)")
    p.add_argument("--router-backend", default=None, help="router judge backend: vllm (default, serve+logprob scoring) or transformers (in-process)")
    p.add_argument("--router-top-logprobs", type=int, default=None, help="top-k logprobs to request from the judge for option scoring (default 32)")
    p.add_argument("--log-level", default="info", help="log level")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )

    s = Settings.from_env()
    if args.host:
        s.host = args.host
    if args.port:
        s.port = args.port
    if args.hf_hub_root:
        s.hf_hub_root = args.hf_hub_root
    if args.keep_alive is not None:
        s.default_keep_alive = args.keep_alive
    if args.max_models is not None:
        s.max_models = max(1, args.max_models)  # guard against 0 / negative
    if args.max_model_len is not None:
        s.worker_max_model_len = args.max_model_len
    if args.gpu_memory_utilization is not None:
        s.worker_gpu_memory_utilization = args.gpu_memory_utilization
    if args.router_judge:
        s.router_judge = args.router_judge
    if args.router_candidates:
        s.router_candidates = [c.strip() for c in args.router_candidates.split(",") if c.strip()]
    if args.router_backend:
        s.router_backend = args.router_backend
    if args.router_top_logprobs is not None:
        s.router_top_logprobs = max(1, args.router_top_logprobs)

    attach_file_logging(s.logs_dir())  # service.log — readable via `nvllm logs`
    _preflight_vllm()
    app = create_app(s)

    import uvicorn

    uvicorn.run(app, host=s.host, port=s.port, log_level=args.log_level)
    return 0


# Ollama muscle-memory commands we deliberately do NOT implement: NvLLM has no
# model registry (`pull` IS implemented since 0.9.0 — it downloads from HuggingFace
# (or a configured mirror) into the local cache). `create`/`rm` are implemented
# for *virtual* models over cache models.
_REFUSALS: dict[str, str] = {
    "push": (
        "nvllm has no model registry. To publish a model, use the HuggingFace\n"
        "Hub CLI:  hf upload <local-dir> <org>/<name>\n"
    ),
    "login": (
        "nvllm has no accounts — it serves models from your local HuggingFace\n"
        "cache, not a registry. (For Hub auth use `hf auth login`.)\n"
    ),
    "cp": (
        "nvllm does not copy models — they live in your HuggingFace cache.\n"
        "Copy the `models--<org>--<name>` directory if you need a second copy.\n"
    ),
}

# Every top-level command (for did-you-mean suggestions). Keep in sync with
# main()'s special cases (serve/daemon/help) + _build_parser()'s subparsers.
_COMMANDS = (
    "serve", "daemon", "help",
    "start", "stop", "restart", "status",  # resident service lifecycle (0.10.0)
    "tui", "webui", "engine",
    "list", "ls", "ps", "show", "run", "create", "rm", "pull", "unload",
    "route", "router", "launch", "logs", "doctor", "version",
    "push", "login", "cp",  # _REFUSALS above (print guidance)
)

_TOP_HELP = f"""\
NvLLM — Ollama-style CLI for models in your local HuggingFace cache
(backend: vLLM workers managed by the nvllm server)

Usage:
  nvllm start                 start the resident service (autostart at boot +
                              auto-restart after a crash)
  nvllm stop                  stop the resident service (also cancels autostart
                              and auto-restart)
  nvllm restart               restart the resident service (autostart unchanged)
  nvllm status                service state: installed / enabled / active / URL
  nvllm tui                   the terminal control interface (same features as the WebUI)
  nvllm webui [--open]        the browser control interface — on the service port (8004)
  nvllm engine status|pull    the vLLM engine inside NvLLM's isolated environment
  nvllm serve [flags]         start the server in the foreground (see `nvllm serve --help`)
  nvllm daemon <action>       manage the systemd user service: install | status |
                              start | stop | restart | uninstall
                              (installed by default since 0.8.0 — `nvllm daemon help`)
  nvllm list [PREFIX]         list models found in the HF cache
  nvllm pull MODEL            download a model from HuggingFace (or a configured mirror)
  nvllm run MODEL [PROMPT]    chat with a model — one-shot, or an interactive REPL
  nvllm create NAME --from MODEL [--system "..."]   virtual model over a cache model
  nvllm rm NAME               delete a created (virtual) model (cache models are never deleted)
  nvllm router on|off|status  activate/deactivate auto-routing (resident decision-model judge -> AutoRouter)
  nvllm route TEXT            preview which model 'auto' would route to (dry-run; runs only the judge)
  nvllm launch [AGENT] [EXTRA]  start an agent CLI (claude/codex/…) on the local service
  nvllm ps                    show loaded (resident) models
  nvllm unload MODEL          unload a model (nvllm stop now stops the *service*)
  nvllm show MODEL            show model details
  nvllm version               show CLI and server versions
  nvllm help                  show this help

Models: `nvllm pull <org>/<name>` downloads from HuggingFace into your local
HuggingFace cache (default: ~/.cache/huggingface/hub) — with automatic mirror
selection when mirrors are configured (the WebUI and the CLI share one
`hf.json`). Once the download finishes the model appears in `nvllm list`
without a service restart; a bare name (no org/) is rejected, use `:tag`
to pin a revision.

Launching agents: `nvllm launch claude -p "hello"` runs Claude Code against the
local models (Anthropic API served at /v1/messages); codex/qwen/gemini/opencode/
aider go through the OpenAI API at /v1. See `nvllm launch --list`.

Routing (opt-in): `nvllm router on` scans the cache for "System One" decision
models, lets you pick the judge (optionally asking a running local model to
recommend one), and persists the choice — on the next `nvllm serve` the judge is
resident and a new model option "AutoRouter" appears; send model "AutoRouter" (or
"auto") and the judge picks the best local model for the request. `nvllm router
status` / `off` show/clear it. (A judge can also be set per-run with
`--router-judge`; the default backend is vLLM + logprob scoring.) Preview a
decision without consuming a backend model: `nvllm route "your text"`.

Engine: the vLLM project files live in NvLLM's own isolated environment
(<NVLLM_HOME>/engine + <NVLLM_HOME>/venv) — never in the system Python.
`nvllm engine pull` (or the 引擎 tab in the TUI / WebUI) fetches them and can
install them into that venv; `nvllm engine status` shows what is there.

Control surfaces: `nvllm tui` (terminal) and `nvllm webui` (browser, on the
service port) offer the same features — dashboard, models, model pull, mirror
settings, the engine and the logs. Neither is privileged over the other.

Environment: NVLLM_SERVER — server URL (default {client.DEFAULT_URL})
"""


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="nvllm",
        description="Ollama-style CLI for the nvllm server (vLLM models from your HF cache).",
    )
    p.add_argument("--version", action="version", version=f"nvllm {__version__}")
    sub = p.add_subparsers(dest="command", metavar="command")

    l = sub.add_parser("list", aliases=["ls"], help="list models in the HF cache")
    l.add_argument("prefix", nargs="?", default=None, help="only show names starting with this")
    l.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    ps = sub.add_parser("ps", help="list loaded models")
    ps.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    sh = sub.add_parser("show", help="show model details")
    sh.add_argument("model")
    sh.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    r = sub.add_parser("run", help="chat with a model (one-shot prompt or interactive REPL)")
    r.add_argument("model")
    r.add_argument("prompt", nargs="*", default=[], help="one-shot prompt (omit for the interactive REPL)")
    r.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")
    r.add_argument("-v", "--verbose", action="store_true", help="print throughput stats after the reply")
    r.add_argument("--temperature", type=float, default=None, help="sampling temperature")
    r.add_argument("--top-p", dest="top_p", type=float, default=None, help="nucleus sampling")
    r.add_argument("--num-predict", type=int, default=None, help="max tokens per reply")
    r.add_argument("--image", action="append", default=[], metavar="FILE", help="attach an image (repeatable; one-shot only)")
    r.add_argument("--tools", default=None, metavar="FILE", help="OpenAI-style tools JSON file (one-shot only; REPL: /tools FILE)")

    cr = sub.add_parser("create", help="create a virtual model over a cache model (system prompt + params)")
    cr.add_argument("name", help="short name for the new model (e.g. 'assistant')")
    cr.add_argument("--from", dest="base", required=True, metavar="MODEL", help="base catalog model to wrap")
    cr.add_argument("--system", default="", help="system prompt")
    cr.add_argument("--temperature", type=float, default=None, help="sampling temperature")
    cr.add_argument("--top-p", type=float, default=None, help="nucleus sampling")
    cr.add_argument("--num-predict", type=int, default=None, help="max tokens per reply")
    cr.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    rm = sub.add_parser("rm", help="delete a created (virtual) model — cache models are never deleted")
    rm.add_argument("name")
    rm.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    pl = sub.add_parser("pull", help="download a model from HuggingFace (or a configured mirror) into the local cache")
    pl.add_argument("model", help="org/name (optionally :tag), e.g. nvidia/Qwen3-8B-NVFP4")
    pl.add_argument("--mirror", default=None, metavar="URL", help="force a specific Hub endpoint (overrides the mirror config)")
    pl.add_argument("--direct", action="store_true", help="force the official endpoint https://huggingface.co (skip mirrors)")
    pl.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    rt = sub.add_parser("route", help="preview which model 'auto' would route to for a text (dry-run; runs only the judge)")
    rt.add_argument("text", help="the request text to route")
    rt.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    rtr = sub.add_parser("router", help="activate / deactivate / show the auto-routing (a resident decision-model judge)")
    rtr.add_argument("action", choices=["on", "off", "status"], help="on = activate (interactive judge pick), off = deactivate, status = show")
    rtr.add_argument("--judge", default=None, metavar="MODEL", help="for `on`: skip the interactive prompt and use this decision model directly")
    rtr.add_argument("--candidates", default=None, metavar="REPOS", help="for `on`: comma-separated repos to restrict routing to (default: all servable non-decision models)")
    rtr.add_argument("--backend", default=None, choices=["vllm", "transformers"], help="for `on`: judge backend (default vllm)")
    rtr.add_argument("--top-logprobs", dest="top_logprobs", type=int, default=None, help="for `on`: option-logprob depth (default 32)")
    rtr.add_argument("--no-recommend", action="store_true", help="for `on`: skip the 'let a local model recommend' prompt")
    rtr.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    la = sub.add_parser("launch", help="launch an agent CLI (claude/codex/…) wired to the nvllm server")
    la.add_argument("--model", "-m", default=None, help="model to use (default: largest completion-capable model, or $NVLLM_LAUNCH_MODEL)")
    la.add_argument("--list", action="store_true", help="show supported agents and their availability")
    la.add_argument("agent", nargs="?", default=None, help="agent name (default: first available on PATH)")
    la.add_argument("extra", nargs=argparse.REMAINDER, help="arguments passed through to the agent (nvllm flags go BEFORE the agent name)")
    la.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    ul = sub.add_parser("unload", help="unload a loaded model (nvllm stop stops the service)")
    ul.add_argument("model")
    ul.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    tu = sub.add_parser("tui", help="the terminal control interface (same features as the WebUI)")
    tu.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    en = sub.add_parser("engine", help="the vLLM engine inside NvLLM's isolated environment")
    en.add_argument("action", choices=["status", "pull"], help="status | pull")
    en.add_argument("--ref", default=None, help="vLLM version or branch to pull (default: main)")
    en.add_argument("--no-install", action="store_true", help="fetch the sources only, do not install them")
    en.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    lg = sub.add_parser("logs", help="list log files, or tail/follow one (default: service.log)")
    lg.add_argument("name", nargs="?", default=None, help="log file to read (service.log or a model name)")
    lg.add_argument("-n", "--lines", type=int, default=50, help="number of lines to show (default 50)")
    lg.add_argument("-f", "--follow", action="store_true", help="keep printing new lines as they appear")
    lg.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    dc = sub.add_parser("doctor", help="health check: versions, models, workers, router, GPU, paths")
    dc.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    v = sub.add_parser("version", help="show CLI and server versions")
    v.add_argument("--server", default=None, help="server URL (default $NVLLM_SERVER or http://127.0.0.1:8004)")

    return p


def main(argv: list[str] | None = None) -> int:
    """``nvllm`` console script (and ``python -m nvllm_service``). No args → help."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print(_TOP_HELP)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd == "serve":
        return run_server(rest, prog="nvllm serve")
    if cmd == "daemon":
        return daemon.cmd_daemon(rest)
    if cmd == "webui":
        return webui.cmd_webui(rest)
    # ---- resident service lifecycle (0.10.0) — local commands, no server needed
    if cmd == "start":
        return daemon.service_start()
    if cmd == "stop":
        # `nvllm stop` = stop the *service* (the product contract).
        # A model argument is the old Ollama-style unload — point at `nvllm unload`.
        if rest and not rest[0].startswith("-"):
            print("nvllm: 'stop' stops the resident service — to unload a model use:  nvllm unload "
                  + rest[0], file=sys.stderr)
            return 2
        return daemon.service_stop()
    if cmd == "restart":
        return daemon.service_restart()
    if cmd == "status":
        return daemon.service_status()
    # `--version` / `-V` are flags, not commands — answer them here (before the
    # did-you-mean below) so the natural `nvllm --version` idiom keeps working
    # and the installer's smoke test passes. (0.8.1: the did-you-mean added in
    # 0.8.0 otherwise rejected `--version` as an unknown command → rc 2.)
    if cmd in ("--version", "-V"):
        print(f"nvllm {__version__}")
        return 0
    if cmd in ("help", "--help", "-h"):
        print(_TOP_HELP)
        return 0
    if cmd in _REFUSALS:
        print(_REFUSALS[cmd])
        return 1

    # Unknown command: suggest the closest real one. serve/daemon are special-
    # cased above (not argparse subparsers), so they would be missing from
    # argparse's "invalid choice" list — this is where a typo'd `nvllm sever`
    # lands:  →  "did you mean 'serve'?"
    # Only fire for commands NOT in the table — a valid one (e.g. `run`) would
    # otherwise "suggest itself" and be rejected.
    guess = [] if cmd in _COMMANDS else difflib.get_close_matches(cmd, _COMMANDS, n=1, cutoff=0.6)
    if guess:
        print(
            f"nvllm: unknown command '{cmd}' — did you mean '{guess[0]}'?\n"
            f"  try: nvllm {guess[0]} --help",
            file=sys.stderr,
        )
        return 2

    p = _build_parser()
    # parse the full argv (command name included): the subparsers need it
    args = p.parse_args(argv)
    url = client.server_url(args.server)
    try:
        if args.command in ("list", "ls"):
            return client.cmd_list(url, args.prefix)
        if args.command == "ps":
            return client.cmd_ps(url)
        if args.command == "show":
            return client.cmd_show(url, args.model)
        if args.command == "run":
            options: dict = {}
            if args.temperature is not None:
                options["temperature"] = args.temperature
            if args.top_p is not None:
                options["top_p"] = args.top_p
            if args.num_predict is not None:
                options["num_predict"] = args.num_predict
            tools = client.load_tools_file(args.tools) if args.tools else None
            prompt = " ".join(args.prompt).strip()
            if prompt:
                return client.run_prompt(
                    url, args.model, prompt, options, verbose=args.verbose,
                    images=args.image or None, tools=tools,
                )
            return client.repl(url, args.model, options, tools=tools)
        if args.command == "create":
            options = {}
            if args.temperature is not None:
                options["temperature"] = args.temperature
            if args.top_p is not None:
                options["top_p"] = args.top_p
            if args.num_predict is not None:
                options["num_predict"] = args.num_predict
            return client.cmd_create(url, args.name, args.base, args.system, options)
        if args.command == "rm":
            return client.cmd_rm(url, args.name)
        if args.command == "pull":
            return client.cmd_pull(url, args.model, mirror=args.mirror, direct=args.direct)
        if args.command == "route":
            return client.cmd_route(url, args.text)
        if args.command == "router":
            candidates = [c.strip() for c in (args.candidates or "").split(",") if c.strip()]
            return client.cmd_router(
                url,
                args.action,
                judge=args.judge,
                candidates=candidates or None,
                backend=args.backend,
                top_logprobs=args.top_logprobs,
                recommend=not args.no_recommend,
            )
        if args.command == "launch":
            extra = list(args.extra or [])
            if extra and extra[0] == "--":  # argparse's REMAINDER separator
                extra = extra[1:]
            return launch.cmd_launch(url, args.agent, args.model, extra, list_only=args.list)
        if args.command == "unload":
            return client.cmd_stop(url, args.model)
        if args.command == "tui":
            # lazy import: the TUI is an optional surface — the CLI stays usable
            # even when its module is not installed.
            from . import tui

            return tui.run_tui(url)
        if args.command == "engine":
            return client.cmd_engine(url, args.action, ref=args.ref, install=not args.no_install)
        if args.command == "logs":
            return client.cmd_logs(url, name=args.name, lines=args.lines, follow=args.follow)
        if args.command == "doctor":
            return client.cmd_doctor(url)
        if args.command == "version":
            return client.cmd_version(url)
        p.print_help()
        return 2
    except client.CLIError as e:
        print(f"nvllm: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
