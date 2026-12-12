# CLAUDE.md — nvllm-serve

Ollama-style resident inference service backed by vLLM. `README.md` is the
user-facing doc; this file is for working on the code.

## Packaging principle (charter)

**The repo and the release tarball contain ONLY nvllm's own files** (source +
installer + docs). Every other runtime dependency — vLLM, torch, CUDA, and the
JIT-compiled FlashInfer/CUTLASS kernels — is **fetched after install and compiled
for the target environment** (pip at install time; CUDA-kernel JIT at first
`serve`). So the artifact is a few-MB pure-source bundle (single GitHub asset,
no 2 GB split), and nothing environment-specific is ever prebuilt or bundled.
Don't start bundling wheels / a venv / compiled kernels into the repo or the
tarball — that is exactly what the 0.4.0 "self-contained" release got wrong.

## Running

- Tests (no GPU, no real vLLM needed): `.venv/bin/python -m pytest -q` (309 tests)
- Dev server (default bind `0.0.0.0:8004`): `nvllm serve` or
  `.venv/bin/python -m nvllm_service serve --hf-hub-root <cache>`
- **Single entry (0.3.0, breaking):** `nvllm` (= `nvllm_service.cli:main`) and
  `python -m nvllm_service` are the same Ollama-style CLI:
  `serve`/`list`/`run`/`ps`/`show`/`launch`/`version`; no args → help.
  ⚠️ **0.10.0:** `nvllm stop` now **stops the resident service** (the product
  contract: start/stop/restart/status are the service verbs). Unloading a
  *model* moved to `nvllm unload MODEL`; `nvllm stop MODEL` prints a pointer
  to it instead of silently doing the wrong thing.
  The legacy `nvllm-serve` binary was **removed on purpose** (early-stage project;
  no compat layer) — `install.sh` retires old symlinks/units.
- CLI client commands talk to a running server (default `http://127.0.0.1:8004`,
  `NVLLM_SERVER` env / `--server` flag). They must NOT require vLLM locally and
  must NOT call `_preflight_vllm`.
- Production install (for users): `scripts/install.sh` — venv + `vllm==0.31.0` (pinned
  validated baseline) into `~/.nvllm/`, symlink in `~/.local/bin`, and — **0.8.0:
  installs + enables the systemd user service by default** (NvLLM is a resident
  service; `--no-service` opts out for containers/CI; `--with-service` is kept as a
  back-compat no-op). The unit itself is delegated to `nvllm daemon install`
  (`daemon.py` = one source of truth); no systemd → warning, not failure (the
  foreground path still works); `install.json`'s `service` records the real outcome.
  `scripts/update.sh` upgrades (vLLM stays pinned unless `--upgrade-vllm`; the
  release path re-runs install.sh, so the service self-heals); `scripts/uninstall.sh`
  restores the environment (models/caches kept unless `--purge`). All honor
  `NVLLM_HOME` to relocate the root.
- **Release (0.6.0, Ollama-style small artifact):** `scripts/build-release.sh`
  stages `install.sh` + `nvllm_service/` source + `pyproject.toml` + `scripts/`
  (update/uninstall/bootstrap) + LICENSE/README → a **few-MB tarball** (NO bundled
  venv — the vLLM engine is pulled at install time). `scripts/bootstrap.sh` is the
  `curl|bash` front-end (download → extract → bundled install.sh). `install.sh`
  pip-installs `vllm==<pin>` + nvllm into a fresh venv (needs network + Python
  3.11-3.13). It **still** auto-detects a sibling prebuilt `venv/` and skips pip if
  one is bundled (0.4.0 back-compat), so both layouts keep working. Single GitHub
  asset (no 2 GB split).

## Layout

- `discovery.py` — scan HF hub cache → `list[ModelInfo]`; `by_name()` resolves
  `org/name[:tag]` and bare names. Tag-less means `'latest'` and prefers a
  `main`/`latest` ref (HF caches usually only have `main`). Sets
  `ModelInfo.is_decision_model` from the snapshot (`is_decision_snapshot`).
- `catalog.py` — `ModelInfo`, `Capability` (completion / embedding / tools).
  **Decision models (0.6.0):** `ModelInfo.is_decision_model` (bool). `is_decision_snapshot(dir, repo)`
  is **multi-signal and generic** (never tied to one local model — E2E-verified to
  catch all of the user's StartLux/Intern/SII decision models): (1) a decision-marker
  **file** at the snapshot root — `DECISION_MARKER_FILES = ("decision_config.json",
  "model_router.yaml")` (StartLux ships `decision_config.json`; other families ship
  `model_router.yaml`); (2) fallback: the **repo name** carries `DECISION_NAME_KEYWORD`
  (`"decision"` — StartLux/Intern/SII all name them `*-Decision`). `read_decision_info(dir, repo)`
  reads metadata from whichever marker file is present (`decision_config.json` →
  `format`/`max_options_per_pass`; `model_router.yaml` → `name`/`base_model`/
  `description`/`parameter_size`), degrading to a minimal dict (or `{}`) on missing/
  unparseable files or absent `pyyaml`. `discovery` passes `repo` in. `nvllm router on
  --judge` always overrides. **Do NOT hardcode specific local model names** (NvLLM is a
  general-purpose engine; NVFP4/DGX Spark is one optimization focus, not a cap).
- `hf.py` — **HuggingFace pull engine (0.9.0):** `parse_ref` (org/name[:tag],
  bare names rejected), `load_config`/`save_config` (atomic `<state_dir>/hf.json`:
  `mirror` = auto|direct|<url> + `mirrors` list + `endpoint_cache`),
  `choose_endpoint` (probe official then mirrors; first reachable wins; 600s
  cache; nothing reachable → official with an honest error; never touches
  `HF_ENDPOINT`), `make_progress_class` (tqdm subclass forwarding to the job's
  progress hook), `download` (huggingface_hub `snapshot_download`, lazy import),
  `cache_entries`/`remove_from_cache` (the `/api/hf/cache` backing), `PullJob`
  (+`on_done` hook — main.py re-scans the catalog in place when a pull finishes,
  so new models appear in `nvllm list` without a restart) and `JobStore` (one
  download at a time → 409 on a concurrent pull; in-memory, pruned >1h — lives in
  the resident service, so downloads survive the WebUI/CLI going away).
- `webui.py` — **the browser control surface (0.10.0):** the page is
  served by the **resident service itself** (`GET /` → `webui.html`, same
  port, same origin — no proxy, no second process). The module only holds
  `page_html()` (reads the single-file page), `webui_url()`/`is_up()` and
  `cmd_webui()` (`nvllm webui [--open] [--port P]` → print / open the URL).
  The 0.9.0 "separate WebUI process on :8024" is gone — the WebUI and the TUI
  are **equal** surfaces (same features), only the interaction differs.
- `tui.py` — **the terminal control surface (0.10.0):** `run_tui(url, in_fn,
  out_fn, poll_interval)` — a numbered menu (概览 / 模型 / 下载模型 / 镜像站 /
  引擎 / 日志 / 服务) over the same `/api/*` endpoints the WebUI uses, plus
  the local service screen (calls `daemon.service_start/stop/restart`).
  All HTTP goes through two seams (`_get_json` / `_post_json`) so the tests
  need no server. ⚠️ the CLI imports it **lazily** (inside the dispatch), so a
  missing module never breaks the rest of the CLI.
- `engine.py` — **the vLLM engine inside NvLLM's isolated environment
  (0.10.0):** `install_root()` (`$NVLLM_HOME`, default `~/.nvllm`),
  `engine_root()` (`$NVLLM_ENGINE_DIR`, else `<root>/engine`),
  `engine_source_dir()` (`<root>/engine/vllm`), `isolated_venv()` /
  `isolated_python()` (`<root>/venv`). `source_state()` / `installed_version()`
  (a dist-info scan — no import) / `status()` describe what is there;
  `clone_source()` (shallow git clone of `vllm-project/vllm`, or fetch +
  checkout when the tree exists) and `_pip_install()` (`pip install -e` into
  the **isolated** venv — never the system Python) are the two seams the tests
  monkeypatch. `EngineJob` + `EngineStore` mirror `hf.PullJob` (one at a
  time → 409 on a concurrent pull).
- `config.py` — `Settings` dataclass. `hf_hub_root` is a **field** (`Path|None`);
  `hub_root()` is the **method** that applies the default.
  ⚠️ **Call `hub_root()`, not `hf_hub_root()`** — the field is a `Path` (or
  `None`), so calling it raises `TypeError`. This is a known footgun that
  regressed once. Same pattern again: `state_root` (field) + `state_dir()`
  (method; env `NVLLM_STATE_DIR`, default `~/.local/share/nvllm-serve`) — the
  field *cannot* share the method's name, so it is deliberately `state_root`.
  Every env-backed knob is parsed in its `default_factory` — `from_env()` is a
  documented alias for `cls()`, so there is no second place to wire a new env var.
- `daemon.py` — **Service management (0.8.0):** the `nvllm daemon` subcommand
  (`install|status|start|stop|restart|uninstall`) + the unit template. A *local*
  command (like `serve`): manages the systemd **user** unit
  (`$XDG_CONFIG_HOME/systemd/user/nvllm.service`) directly — no HTTP, no server
  needed. `render_unit(root, port)` is pure (unit-tested); `_systemctl` is the
  single subprocess seam (tests monkeypatch it — suite stays systemd-free);
  `service_port()` = install.json → `$NVLLM_PORT` → 8004. `_record_service()` keeps
  `install.json`'s `service` field honest. `install.sh` delegates here, so the
  template never drifts.
  **0.10.0 — the resident-service contract:** `service_start()` (enable --now
  → autostart at boot + auto-restart after a crash), `service_stop()`
  (disable --now → cancels both), `service_restart()` (restart only → the
  autostart state is untouched), `service_status_data()` (structured
  {installed,enabled,active,unit,port,url,root}) and `service_status()`
  (the `nvllm status` screen). `install()` no longer starts the service —
  installing and starting are two verbs (`nvllm start` after the install).
  The unit template uses `Restart=always` (the service must come back after
  any exit, not only after a failure).
- `created.py` — `CreatedModel` (name/base/system/options/created_at) +
  `CreatedStore`: the virtual-model store (`created.json`, atomic tmp+rename
  write; `list/get/names/create/delete`). Pure stdlib, independently testable.
  A created model is **metadata only** — it resolves to the base catalog model
  (shares its worker); the wrapper is injected per request in `main.py`.
- `router_config.py` — **Router activation state (0.6.0):** `RouterConfig`
  (frozen dataclass: `enabled, judge, candidates, backend, top_logprobs,
  activated_at`; `to_api()`) + `RouterConfigStore` (`state_dir()/router.json`,
  atomic tmp+rename write — same pattern as `CreatedStore`; `load()` returns
  `None` for absent/corrupt/`enabled:false`, `save(cfg)` validates judge +
  backend, `clear()` removes the file; static `activate(...)` helper). Pure
  stdlib, independently testable.
- `workers.py` — `WorkerManager`: one `vllm serve` subprocess per model.
  `_vllm_bin()` resolves the worker binary (next to the running interpreter, else
  `PATH`). Up to `settings.max_models` non-judge models resident at once (default
  `1`); on `ensure()` the least-valued residents are evicted to make room —
  expired (past `keep-alive`) first, then least-recently-used; the Router judge is
  never counted, never evicted, and never evicts. `Worker.inflight` tracks
  in-flight requests; `track(worker)` (an async context manager) is how `main.py`
  holds one during the request, and the **streaming** forwards in `forward.py`
  hold it themselves for the stream's lifetime (a streaming body is delivered
  *after* the endpoint returns, outside `track()`'s window — so a `keep-alive=0`
  worker is never reaped mid-stream). The monitor (`_reap_once()`, every
  `monitor_interval` s) marks crashed workers errored and
  unloads idle workers past their keep-alive (skipping the judge and any worker
  with `inflight > 0`). Loading is serialized (the `ensure` lock spans spawn+
  `_wait_ready`), so at most one model loads at a time; loaded models serve
  concurrently.
  **Startup failure fast-fail + actionable errors:** the worker log is
  **truncated per spawn** (`"wb"` — a fresh load must not inherit a stale fatal
  line from a previous failed attempt), and `_wait_ready` scans the log tail
  each poll for `_FATAL_MARKERS` (e.g. `Engine core initialization failed`,
  `No available memory for the cache blocks`) — so a dead load fails within
  ~1.5 s even when the parent `vllm serve` hangs in teardown after an
  engine-core crash (the 2026-11-06 128B OOM incident: the triggering request
  otherwise sat until the 30-min `load_timeout` before 502-ing with no clue).
  Both failure paths (process exited / fatal marker / timeout) build the
  message via `_startup_failure()`, which appends the worker log tail — the API
  error (`502 failed to load model: …` in `main.py`) thus carries the *reason*
  (e.g. the OOM line) without the client hunting the log. `_FATAL_HINTS` maps
  a marker onto NvLLM's own knob (the OOM line → raise
  `NVLLM_GPU_MEMORY_UTILIZATION`, default 0.5 on unified-memory boxes) so the
  error is actionable as-is. ⚠️ `test_workers.py`
  sets `NVLLM_LOG_DIR` to `tmp_path` (autouse fixture) — worker logs must never
  land in the real `~/.local/share/nvllm-serve/logs` (stale content would trip
  the fast-fail scan and pollute the user's logs).
- `main.py` — FastAPI assembly; `create_app(settings)` is what tests target.
  **CORS**: `CORSMiddleware` allows any origin (browser clients + the `index.html`
  demo panel; the service is an unauthenticated LAN tool — see README "Security").
  `_resolve_model(body)` resolves the request's model — **registered aliases**
  (`app.state.model_aliases`, set via `POST /v1/aliases`) are mapped back to the
  real catalog model first, then a routing trigger name (`ROUTE_TRIGGERS` =
  `"auto"` hidden alias or `"AutoRouter"` — see `router.py`) triggers the Router
  via the `_route(text)` helper — which dispatches on
  `router.backend`: `"vllm"` (default) does `ensure(judge, keep_alive=-1)` then
  `router.decide(...)`; `"transformers"` calls `app.state.transformer_judge.decide(...)`
  (created in `create_app` only for that backend, so the `vllm` path never imports
  it). `RouterDecision` is returned; `_resolve_model` uses `.chosen`. `POST /api/route`
  is the dry-run (runs only the judge, never the backend model) and returns the
  decision + distribution. All inference endpoints share this one resolution path.
  Endpoints then `ensure()` a worker and delegate to `forward`.
  **Router activation (0.6.0):** `app.state.router_config = RouterConfigStore(...)`.
  `create_app` resolves the router config with precedence **explicit
  `settings.router_judge` (0.5.0 flag) > persisted activation (`enabled`) > off**;
  candidates exclude every `is_decision_model` model (a judge is not a general
  chat target). `GET /api/router` reports `enabled` (live), `configured`
  (persisted or live), alias/autorouter, backend/judge/candidates, and
  `decision_models` (from `read_decision_info`). `POST /api/router` (`on`
  validates the judge — 404 unknown / 400 unservable / 400 if no non-judge
  target — then `save`; `off` clears). `POST /api/router/recommend` runs an
  already-loaded recommender model over the decision-models' metadata and returns
  `{recommender, recommendation, suggested}`. `_autorouter_entry_ollama()`
  injects the **`AutoRouter`** virtual option into `/api/tags` + `/v1/models` +
  `/api/show` (only when a router is active; `find_model` never matches it — it
  is handled in the routing branch only). ⚠️ closure note: activation is
  "next `serve`" (router built once in `create_app`), so `_route`/`ensure`
  capture the router by closure var without needing runtime re-binding.
  **Observability (0.7.0):** a request-log middleware (registered after CORS)
  writes one line per request — `METHOD PATH -> status in N ms requested=… model=…` —
  INFO normally, WARNING on 4xx, ERROR on 5xx. The model-resolution context is
  carried out via the shared `request.scope` dict: `_resolve_model` /
  `_resolve_with_spec` take a `scope=request.scope` arg and set
  `scope["nvllm_route"] = {"requested", "model"}` (the spec path rewrites
  `requested` back to the virtual name it preserved) — ⚠️ contextvars set in the
  endpoint do **not** propagate to the middleware frame, the scope dict does.
  `GET /api/logs` lists `*.log` in `settings.logs_dir()` (name/bytes/modified) and
  tails one file: `name` is validated (basename only — no `/`, `..`, dotfiles,
  non-`.log` → 400; missing → 404), `lines` clamped 1–1000; `_tail_lines` scans
  backwards in 64 KiB blocks so memory stays O(n lines). `GET /api/doctor`
  returns a snapshot: version, settings (port/limits/hub_root/logs_dir/state_dir),
  models (total/supported/decision/loaded), workers (state/pid/port/inflight/is_judge/log),
  router (enabled/configured/judge/backend/candidates), and GPU via `nvidia-smi`
  (`_gpu_info` is permissive — GB10 unified memory reports `[N/A]` → `None`,
  never an error; returns `None` if the binary is absent, e.g. in CI).
  **Virtual models (0.4.0):** `app.state.created = CreatedStore(...)`;
  `_resolve_with_spec(body)` = alias/auto resolution + created-model check
  (virtual name → rewrite `body["model"]` to the base; returns the
  `CreatedModel` or `None`). `/api/chat`, `/v1/chat/completions`,
  `/v1/messages` then `_inject_*_spec()` (system message/field + option merge,
  request options win) and echo the **requested** name in the response.
  `POST /api/create` / `POST /api/rm` manage the store (rm only for created
  models; anything else 404 — the CLI turns that into HF-cache-delete guidance).
  `/api/tags` + `/v1/models` + `/api/show` list created models
  (`details.parent_model` = base). Spec injection is shared (`_apply_system_to_messages`
  + `_apply_sampling` under the three `_inject_*_spec()`); `/api/unload` on a
  created name resolves to its base (virtuals share the base's worker);
  `/v1/messages` enforces the COMPLETION capability like `/api/chat`; a created
  model whose base left the cache is an actionable 404.
  **The WebUI + engine endpoints (0.10.0):** `GET /` returns the WebUI page
  (`webui_mod.page_html()`) — the **service serves the page on its own port**
  (same origin, no proxy); `GET /api/service` returns
  `{up, version, service{installed,enabled,active,unit,port,url,root},
  engine{...}}` (the WebUI header + the dashboard); `GET /api/engine`,
  `GET /api/engine/jobs`, `GET /api/engine/jobs/{id}`, `POST /api/engine/pull`
  (409 when another engine pull is running) drive the engine panel.
  `app.state.engine_jobs = engine_mod.EngineStore()`.
- `forward.py` — Ollama↔OpenAI translation + streaming (OpenAI SSE in, Ollama
  NDJSON out). Keep it worker-agnostic: it only needs a `Worker` exposing
  `base_url`, `name`, and `inflight` (streaming forwards hold `inflight` for the
  stream's lifetime so a `keep-alive=0` worker can't be reaped mid-stream — see
  `tests/test_forward_stream.py`).
- `router.py` — `Router` (0.5.0: **decision-model judge**). The judge is a
  *System One* decision model, not a chat LLM. `build_choice_prompt()` lists the
  candidates as options **A/B/C…**; `decide()` (vLLM backend) asks the judge for
  `max_tokens=1, logprobs=true, top_logprobs=K` and `score_logprobs()` renormalizes
  the option letters' logprobs into a distribution → argmax. Fallback chain:
  logprob scoring → `parse_choice_text()` (a bare option letter, else the old
  name-based `parse_choice()`) → `fallback()` (largest). Returns a
  `RouterDecision` (chosen + distribution + backend + raw). `option_symbol(i)`
  maps index→letter (A…Z, a…z, 0…). `top_logprobs` auto-grows to cover the
  candidate count. `ROUTE_ALIAS` = `"auto"` (hidden back-compat); **`AUTOROUTER_NAME`
  = `"AutoRouter"`** (0.6.0, the visible option) and `ROUTE_TRIGGERS =
  (ROUTE_ALIAS, AUTOROUTER_NAME)` — both trigger routing in `main.py`.
  **`softmax_topk(pairs)`** is the
  shared pure scoring core (numerically-stable softmax over a subset of
  log-scale values → `(argmax_index, probs)`): used by `score_logprobs` (vLLM
  logprobs) *and* `transformer_router._decide_sync` (raw logits), and unit-tested
  directly (`test_router.py`) since it is the one piece common to both judge backends.
- `transformer_router.py` — the **`transformers` judge backend**: `TransformerJudge`
  loads the decision model in-process (HuggingFace `AutoModelForCausalLM`, lazy +
  thread-safe) and reads the choice with **one forward pass** — the option symbols'
  token ids at the last prompt position, scored via the shared `softmax_topk`.
  torch/transformers are imported **lazily inside methods** so the default `vllm`
  backend never pulls them. `decide()` is async (blocking work via
  `asyncio.to_thread`). Only used when `settings.router_backend == "transformers"`.
- `cli.py` — the single entry. `run_server()` is the server body (flags — keep in
  sync with `config.py` when adding flags); `main()` special-cases the local
  commands **`serve`** and **`daemon`** (0.8.0 → `daemon.cmd_daemon()`) *before*
  argparse, then dispatches the rest; unknown commands get a did-you-mean hint
  (`difflib` over `_COMMANDS`, fired only for names NOT in the table — a valid
  command must never "suggest itself" and be rejected). serve/daemon/help are not
  argparse subparsers, so they are absent from the "invalid choice" list — that is
  exactly what the hint compensates for (`nvllm sever` → `did you mean 'serve'?`).
  ⚠️ `--version`/`-V` (and `--help`/`-h`) are answered at the top of `main()`
  *before* the did-you-mean — `install.sh`'s install-time smoke test runs
  `nvllm --version`, so the version flag MUST keep working (the 0.8.1 hotfix is
  the cautionary tale: 0.8.0's did-you-mean rejected `--version` → rc 2 → the
  install aborted before the symlink / service / `install.json` were written).
  `_REFUSALS` holds the polite refusals for `push`/`login`/`cp` only — **`pull` is
  a real command since 0.9.0** (downloads from HuggingFace into the same hub cache
  the service already serves from; `hf.py` is the engine, `client.cmd_pull` polls
  the service's job store). Publishing remains refused (that was the original
  deliberate NvLLM trait). `create` and `rm` are **real subcommands** since 0.4.0:
  `create NAME --from MODEL [--system …] [--temperature …] [--top-p …]
  [--num-predict …]` and `rm NAME` (rm on a non-created model still prints the
  HF-cache-delete guidance, via the server 404). **0.5.0:** `route TEXT`
  (dry-run routing preview → `client.cmd_route` → `POST /api/route`); `serve`
  gains `--router-backend` and `--router-top-logprobs`. **0.6.0:** `router
  on|off|status` (activate/deactivate/inspect the decision-model Router →
  `client.cmd_router`; `on` takes `--judge` / `--candidates` / `--backend` /
  `--top-logprobs` / `--no-recommend`, mirroring the serve flags and persisting
  to `router.json`; `status` distinguishes ACTIVE / CONFIGURED / not-activated).
  **0.7.0:** `logs [name] [-n N] [-f]` (list service/worker logs or tail one →
  `client.cmd_logs` → `GET /api/logs`; no name = list, then tail `service.log` or the
  newest; `-f` polls every 1 s and re-syncs on window overrun) and `doctor`
  (`client.cmd_doctor` → `GET /api/doctor` → one screen: GPU / models / workers /
  router / limits / paths). `run_server` calls `attach_file_logging(s.logs_dir())`
  (rotating handler on the root logger, 10 MB × 3 → `service.log`) **before** the
  vLLM preflight, so startup logs land in the file too. **0.9.0:** `webui` is
  special-cased locally like serve/daemon (`webui.cmd_webui(rest)` —
  start|stop|restart|status, `--port P`) and `pull MODEL` is a real subparser
  (`--mirror URL` / `--direct` / `--server` → `client.cmd_pull`).
  **0.10.0:** the service lifecycle is **special-cased locally** like serve/daemon:
  `start` → `daemon.service_start()`, `stop` → `daemon.service_stop()`
  (a model argument prints a pointer to `nvllm unload` — it never silently
  unloads), `restart` → `daemon.service_restart()`, `status` →
  `daemon.service_status()`. New subparsers: `unload MODEL`, `tui`
  (`tui.run_tui(url)` — imported **lazily** inside the dispatch),
  `engine status|pull` (`--ref`, `--no-install` → `client.cmd_engine`).
  `webui` is now `webui.cmd_webui(rest)` = print/open the URL (the 0.9.0
  `webui start|stop|restart|status` verbs are gone — the service owns the page).
- `client.py` — the Ollama-style client commands (list/ps/show/run/stop/version/
  create/rm/route/router/logs/doctor). Synchronous `httpx` (CLI is a foreground process; no event loop).
  `repl()` takes injectable `in_fn`/`out_fn` so tests script the whole session.
  **0.6.0:** `cmd_router(url, action, *, judge, candidates, backend, top_logprobs,
  recommend, in_fn, out_fn)` — `status`/`off` are simple GET/POST; `on` does
  `GET /api/router` (empty `decision_models` → report activation failed +
  `hf download` guidance → rc 1), else a numbered pick (+ optional `R` recommend
  step: `_pick_recommender(url)` = loaded non-decision completion model, else the
  largest servable chat model; `POST /api/router/recommend`) then
  `POST /api/router {on}`. `_router_on_body(...)` builds the payload.
  0.4.0 additions: `run_prompt(…, images, tools)` (image files → base64 `images`
  on the last user message; `⚙ tool: name(args)` printed from streamed
  tool_calls) and REPL image-path turns + `/tools <file>` (⚠️ the image-path
  check runs **before** the slash-command check — image paths start with `/`).
  **0.5.0:** `cmd_route(url, text)` — POST `/api/route`, prints the chosen model +
  the judge's probability distribution.
  **0.7.0:** `cmd_logs(url, name=None, lines=50, follow=False)` (no name →
  `GET /api/logs` list then tail `service.log`/newest; named → tail it; `-f` →
  `_follow_logs` polls 1 s, prints new lines, re-syncs the tail on window overrun)
  and `cmd_doctor(url)` (one-screen report from `GET /api/doctor`).
  **0.9.0:** `cmd_pull(url, model, *, mirror, direct)` — Ollama-style: POST
  `/api/hf/pull`, then poll `GET /api/hf/jobs/{id}` printing `fetching F/T files`
  (or bytes + MB/s), ending in `success` + the snapshot dir + a
  "now in the local cache — try: nvllm list" line; Ctrl-C returns 0 and notes
  the download keeps going in the service (the job store is the source of
  truth, so the pull survives the CLI exiting — and the WebUI stopping).
  **0.10.0:** `cmd_engine(url, action, *, ref, install)` — `status` prints the
  isolated engine picture (root / venv / source ref / installed version),
  `pull` POSTs `/api/engine/pull` and polls `/api/engine/jobs/{id}` until
  done (Ctrl-C detaches; the job keeps running in the service).
- `launch.py` — `nvllm launch`: agent registry (`AGENTS`: claude/codex/qwen/
  gemini/opencode/aider) as pure data (env + args templates with `<base>`/`<model>`/
  `<alias>` placeholders) + shared exec path. Adding an agent = one `Agent(...)` entry.
  `launch_config()` is the testable seam (no exec); `cmd_launch` does require_server
  → model default (largest completion model / `--model` / `$NVLLM_LAUNCH_MODEL`) →
  foreground `subprocess.call` with stdio inherited. ⚠️ `pick_default_model`
  **skips decision models** (`details.decision_model`) — a judge is not a general
  chat target, so it is never the default launch model.
  ⚠️ **Claude Code model-name gate (verified on the native 2026 build):**
  `ANTHROPIC_MODEL` env / `--model` flag are validated against a known-claude
  whitelist (rejected locally, **zero requests sent**); but the `model` key in a
  `settings.json` (a "custom model option") accepts **any** name. So
  `launch claude` writes `<state-dir>/claude-launch/settings.json`
  (base URL + token + real model) and execs with `CLAUDE_CONFIG_DIR` — see
  `claude_config_dir()`. `launch_config` also **strips an ambient
  `ANTHROPIC_MODEL` from the child env** — the model name travels via
  settings.json only; an inherited one (e.g. `nvllm launch claude` run from a
  shell whose own Claude Code session is served through NvLLM) would either die
  on the whitelist locally (zero requests) or silently override the
  settings.json model. Claude Code also always sends `tools`+`tool_choice:"auto"`
  → the worker needs `NVLLM_WORKER_EXTRA_ARGS="--enable-auto-tool-choice
  --tool-call-parser hermes"` or requests 400.
- `anthropic.py` — Anthropic Messages API ↔ OpenAI translation (request body,
  non-streaming message, `AnthropicStream` state machine for SSE). ⚠️ the
  `AnthropicStream.finish` **attribute** (finish_reason) is distinct from the
  `close()` **method** that emits the tail events — don't rename one onto the
  other (instance attribute would shadow the method). Served at `POST /v1/messages`
  so Claude Code (`nvllm launch claude`) works against local models.
- `render.py` — pure rendering helpers (`human_bytes`, `human_time`, `render_table`);
  no I/O, no deps — keep it that way.
- `index.html` — **single-file interactive demo report** (zero external deps, opens
  offline): feature/usage walkthrough + a live connect-and-chat panel that hits a
  running service's `/api/*` (needs the CORS middleware above).
  **Standing rule: keep it in sync with the code — update it on every GitHub sync**
  (version numbers, features, CLI flags, endpoint changes).

## Conventions / gotchas

- Most tests monkeypatch `WorkerManager.ensure` to a stub server
  (`tests/conftest.py`). Real subprocess spawning is covered separately by
  `tests/test_workers.py`, which fakes the `vllm` binary so `ensure` actually
  spawns a process.
- Reaping is tested **deterministically** by calling `WorkerManager._reap_once()`
  directly (no sleeps): set `worker.expires_at` to the past to force expiry, and
  toggle `worker.inflight` to exercise the mid-request protection.
- `Settings` precedence is **CLI > env > default**; add new options to both
  `config.py` and `cli.py`. (Internal knobs like `monitor_interval` are env-only,
  matching `worker_max_num_seqs`/`worker_trust_remote_code` — no CLI flag needed.)
- Workers bind `127.0.0.1` and speak OpenAI natively; the proxy rewrites only
  the `model` field on `/v1/*` passthrough.
- Streaming helpers are async so connect-failures / worker 4xx surface as proper
  HTTP errors *before* the response stream starts.
- **Worker process env (`_worker_env`)**: the venv's `bin` dir is prepended to
  `PATH` so a worker finds `ninja` even when the service is started via
  `.venv/bin/python -m nvllm_service` (no activation) — torch's inductor otherwise
  dies with `FileNotFoundError: 'ninja'`. `worker_max_jobs` sets `MAX_JOBS`, which
  FlashInfer's `run_ninja` honors to cap parallel CUTLASS kernel JIT; the default
  (~nproc) parallelism OOM-kills `nvcc` on the Spark's shared 128G (exit 137).
- **vLLM version drift**: the venv pins vLLM 0.31, which *removed*
  `--disable-log-requests` and groups CLI help into "Config Groups" (probe a flag
  with `vllm serve --help=<flag>`). Don't re-add removed flags to the worker cmd —
  a worker that exits `rc=1` during startup is usually an unrecognized argument.
- **Worker log dir**: `NVLLM_LOG_DIR` (env-only, read by `Settings.from_env()`;
  default `~/.local/share/nvllm-serve/logs`). `install.sh` / the systemd unit set it
  to `<install_root>/logs` so an uninstall removes logs with the rest.
- **Startup preflight**: `run_server` (the `serve` path) exits early with
  actionable guidance when the `vllm` binary cannot be resolved
  (`_preflight_vllm`, reuses `workers._vllm_bin()`; tests build the app directly
  and never hit it — and client commands must never trigger it either).
- **CLI tests**: `tests/test_cli.py` runs the client commands against the real
  app on a **real port** (uvicorn thread; the `live_server` fixture reuses the
  conftest stub pattern) because the CLI talks real HTTP — TestClient can't be
  used. REPL tests inject `in_fn`/`out_fn` to script the whole session (no sleeps).
- **CI**: `.github/workflows/ci.yml` runs the suite on ubuntu / Python 3.12 — keep
  the test suite GPU-free and vLLM-free (stub worker + fake hub cache).
