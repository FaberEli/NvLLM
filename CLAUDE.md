# CLAUDE.md — nvllm-serve

Ollama-style resident inference service backed by vLLM. `README.md` is the
user-facing doc; this file is for working on the code.

## Packaging principle (charter)

**The repo and the release tarball contain ONLY nvllm's own files** (source +
installer + docs). Every other runtime dependency — vLLM, torch, CUDA, and the
JIT-compiled FlashInfer/CUTLASS kernels — is **fetched after install and compiled
for the target environment** (0.11.0: install pip-only-installs the pure service;
the engine and the download CLI are pulled *after `nvllm start`*, on demand,
into NvLLM's own isolated venv via `nvllm components install`; CUDA-kernel JIT
at first `serve`). So the artifact is a few-MB pure-source bundle (single
GitHub asset, no 2 GB split), and nothing environment-specific is ever
prebuilt or bundled. Don't start bundling wheels / a venv / compiled kernels
into the repo or the tarball — that is exactly what the 0.4.0 "self-contained"
release got wrong. **Purification contract (0.11.0):** NvLLM is a pure model
service — it ships no inference engine, no model-download tool, and no
agent-launch feature; the user pulls hf-cli / vllm / vllm-omni (latest stable,
`--version` to pin) into the isolated venv from the TUI/WebUI/CLI, and NvLLM
drives everything from there. The service **must start without the engine**.

## Running

- Tests (no GPU, no real vLLM needed): `.venv/bin/python -m pytest -q` (335 tests)
- Dev server (default bind `0.0.0.0:8004`): `nvllm serve` or
  `.venv/bin/python -m nvllm_service serve --hf-hub-root <cache>`
- **Single entry (0.3.0, breaking):** `nvllm` (= `nvllm_service.cli:main`) and
  `python -m nvllm_service` are the same Ollama-style CLI:
  `serve`/`list`/`run`/`ps`/`show`/`pull`/`components`/`create`/`rm`/`version`/
  `route`/`router`/`logs`/`doctor`/`start|stop|restart|status`/`tui`/`webui`;
  no args → help. **0.11.0:** `launch` is **gone** (launch.py removed — agent
  CLIs point at the service's endpoints directly); `engine` is gone, replaced
  by `components`.
  ⚠️ **0.10.0:** `nvllm stop` now **stops the resident service** (the product
  contract: start/stop/restart/status are the service verbs). Unloading a
  *model* moved to `nvllm unload MODEL`; `nvllm stop MODEL` prints a pointer
  to it instead of silently doing the wrong thing.
  The legacy `nvllm-serve` binary was **removed on purpose** (early-stage project;
  no compat layer) — `install.sh` retires old symlinks/units.
- CLI client commands talk to a running server (default `http://127.0.0.1:8004`,
  `NVLLM_SERVER` env / `--server` flag). They must NOT require vLLM locally and
  must NOT call `_preflight_components` (the serve-path check is advisory anyway —
  the service starts without the engine and reports it per model load).
- Production install (for users): `scripts/install.sh` — **0.11.0: pure service
  only** (the venv gets fastapi/uvicorn/httpx/pydantic/pyyaml, **no vLLM, no
  huggingface_hub** — seconds, not GB) into `~/.nvllm/`, symlink in
  `~/.local/bin`, and — **0.8.0: installs + enables the systemd user service by
  default** (NvLLM is a resident service; `--no-service` opts out for containers/CI;
  `--with-service` is kept as a back-compat no-op). The unit itself is delegated to
  `nvllm daemon install` (`daemon.py` = one source of truth); no systemd → warning,
  not failure (the foreground path still works); `install.json`'s `service` records
  the real outcome. **Model cache: 0.11.0 moves it to `$NVLLM_HOME/hub`** — a
  one-time migration copies the legacy system-cache `models--*` entries into the
  fresh hub (COPIED, originals stay, so an upgrade never loses the user's models).
  Engine/download-tool upgrades are **component installs after start**
  (`nvllm components install vllm` / `hf-cli` / `vllm-omni`, latest stable or
  pinned) — install.sh / update.sh no longer pin or install the engine
  (`--upgrade-vllm` is gone). `scripts/update.sh` upgrades the service (the
  release path re-runs install.sh, so the service self-heals); `scripts/uninstall.sh`
  restores the environment (models/caches kept unless `--purge`). All honor
  `NVLLM_HOME` to relocate the root.
- **Release (0.6.0, Ollama-style small artifact):** `scripts/build-release.sh`
  stages `install.sh` + `nvllm_service/` source + `pyproject.toml` + `scripts/`
  (update/uninstall/bootstrap) + LICENSE/README → a **few-MB tarball** (NO bundled
  venv; 0.11.0 made it truly pure — install pip-installs **only the service**
  (fastapi/uvicorn/httpx/pydantic/pyyaml), and the engine + download CLI are
  pulled after `nvllm start` as components). `scripts/bootstrap.sh` is the
  `curl|bash` front-end (download → extract → bundled install.sh). `install.sh`
  pip-installs the pure service into a fresh venv (needs network + Python
  3.11-3.13; seconds — there is nothing large to fetch any more). Single GitHub
  asset (no 2 GB split).

## Layout

- `discovery.py` — scan HF hub cache → `list[ModelInfo]`; `by_name()` resolves
  `org/name[:tag]` and bare names. Tag-less means `'latest'` and prefers a
  `main`/`latest` ref (HF caches usually only have `main`). Sets
  `ModelInfo.is_decision_model` from the snapshot (`is_decision_snapshot`).
  **NVFP4 quant + MTP detection (0.12.0):** `_quantization(cfg, snapshot)`
  normalizes every NVFP4 checkpoint shape to `"nvfp4"` — `quant_algo`/
  `quant_method` containing `nvfp4` (incl. `W4A16_NVFP4`), any
  `config_groups` entry with a `nvfp4-pack-quantized` format or a 4-bit float
  weight group (catches MIXED_PRECISION / modelopt_mixed / compressed-tensors,
  where the FP8 group is ignored), and — when there is no `quantization_config`
  at all — the NVFP4 scale-tensor signature in the weight index
  (`weight_scale_2`, or `weight_scale`+`input_scale` co-occurrence; a bare
  `weight_scale` is not NVFP4). Non-NVFP4 schemes keep their raw lowercased
  algo/method label. `_has_mtp_head(cfg, text_cfg)` flags
  `ModelInfo.has_mtp` from the MTP marker keys in the config (top-level or
  `text_config`), the same generic "never a specific repo" rule. The Router
  `_describe`, `nvllm show` (via `quantization_level`) and `doctor` all read
  these fields, so the fix propagates without touching the consumers.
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
- `hf.py` — **HuggingFace pull engine (0.9.0; 0.11.0: subprocess-driven):**
  `parse_ref` (org/name[:tag], bare names rejected), `load_config`/`save_config`
  (atomic `<state_dir>/hf.json`: `mirror` = auto|direct|<url> + `mirrors` list +
  `endpoint_cache`), `choose_endpoint` (probe official then mirrors; first
  reachable wins; `ENDPOINT_TTL = 600.0` cache; nothing reachable → official
  with an honest error; the winner goes into the **child's env only** — the
  service's own `HF_ENDPOINT` is never touched), `_hf_bin()` (the `hf` console
  script in the isolated venv's `bin`, else `PATH`), `build_download_cmd()`
  (`hf download <repo_id> [--revision REV] --cache-dir <hub>` — the exact CLI
  shape), `_run_hf()` (**the subprocess seam tests monkeypatch**: `Popen` with
  `HF_ENDPOINT`/`HF_TOKEN` in the child env, stdout merged, a drainer thread,
  `on_poll` sampled every `poll_interval`), `_count_files`/`_download_bytes`
  (progress is sampled **from disk** — snapshot entries + bytes — not from the
  child), `_resolve_snapshot_dir` (the revision's snapshot dir, else the
  newest), `download` (choose → build → `_run_hf` → snapshot dir),
  `cache_entries`/`remove_from_cache` (the `/api/hf/cache` backing), `PullJob`
  (+`on_done` hook — main.py re-scans the catalog in place when a pull finishes,
  so new models appear in `nvllm list` without a restart) and `JobStore` (one
  download at a time → 409 on a concurrent pull; in-memory, pruned >1h — lives
  in the resident service, so downloads survive the WebUI/CLI going away).
  `make_progress_class` (the old tqdm subclass) is **removed** with the
  in-process `snapshot_download` path — 0.11.0 purification: the download tool
  is the **hf-cli component**, not an NvLLM dependency.
- `webui.py` — **the browser control surface (0.10.0; 0.11.0: 组件 + 日志 tabs):**
  the page is served by the **resident service itself** (`GET /` →
  `webui.html`, same port, same origin — no proxy, no second process). The
  module only holds `page_html()` (reads the single-file page),
  `webui_url()`/`is_up()` and `cmd_webui()` (`nvllm webui [--open] [--port P]`
  → print / open the URL). The 0.9.0 "separate WebUI process on :8024" is
  gone — the WebUI and the TUI are **equal** surfaces (same features), only
  the interaction differs. 0.11.0: the 引擎 tab became **组件** (same
  `/api/components` + `/api/components/install` + jobs the TUI/CLI use, with a
  3 s poll) and a **日志** tab was added (`GET /api/logs` list + tail, same as
  `nvllm logs`). `index.html` (the demo report) is NOT this page — see its
  own entry; `webui.html` is the real control surface.
- `tui.py` — **the terminal control surface (0.10.0; 0.11.0: 组件 screen):**
  `run_tui(url, in_fn, out_fn, poll_interval)` — a numbered menu (概览 / 模型 /
  下载模型 / 镜像站 / 组件 / 日志 / 服务; banner `NvLLM TUI — 终端控制界面`)
  over the same `/api/*` endpoints the WebUI uses, plus the local service
  screen (calls `daemon.service_start/stop/restart`). The 组件 screen (0.11.0)
  shows the component picture from `/api/components` and starts installs via
  `/api/components/install` (polls the job like the pull screen; Ctrl-C
  detaches — the install keeps running in the service).
  All HTTP goes through two seams (`_get_json` / `_post_json`) so the tests
  need no server. ⚠️ the CLI imports it **lazily** (inside the dispatch), so a
  missing module never breaks the rest of the CLI.
- `components.py` — **the pullable components (0.11.0, replaces engine.py):**
  the three pieces NvLLM can pull into its own environment — `COMPONENTS`
  (`hf-cli` → package `huggingface_hub`, entry `hf`; `vllm` → `vllm`;
  `vllm-omni` → `vllm-omni`), each with a user-facing `desc`. Locations:
  `install_root()` (`$NVLLM_HOME`, default `~/.nvllm`), `isolated_venv()` /
  `isolated_python()` (`<root>/venv`), `venv_bin_dir()`. `latest_versions()`
  queries PyPI per package (`_pypi_query` — **the seam tests monkeypatch**;
  pre-releases filtered out) with a **disk cache** `<state_dir>/components_latest.json`
  (`LATEST_TTL = 600` — repeated screen loads do not re-query PyPI).
  `installed_version()` is a **dist-info scan** of the venv's site dirs (never
  imports the package — a broken venv cannot crash the service);
  `entry_present()` checks the console script in `bin/`. `_pip_install()` (pip
  `--upgrade SPEC` into the **isolated** venv, 2 h timeout, last-40-lines log —
  the other seam the tests monkeypatch) is driven by `ComponentJob.run()` in a
  daemon thread, feeding `progress`/`log` from the output lines;
  `ComponentJob.to_api()` = `{id(component-N), component, spec, status(running|
  done|failed), phase, progress, log, error, seconds}`. `status()` returns the
  full picture directly — `{"components": {key: {package, entry, desc,
  installed, version, latest, entry_present}}, "venv", "python"}` (the same
  shape `/api/service` embeds). `ComponentStore` mirrors `hf.JobStore` (one
  install at a time → 409 on a concurrent install; in-memory, pruned >1h —
  lives in the resident service, so an install survives the CLI/WebUI going
  away). engine.py's `clone_source` / `engine_root` / editable-install flow is
  **gone** — components are PyPI packages, latest stable by default, pin with
  a version.
- `config.py` — `Settings` dataclass. `hf_hub_root` is a **field** (`Path|None`);
  `hub_root()` is the **method** that applies the default — `default_hf_hub_root()`
  (0.11.0: **NvLLM's own cache**, `HF_HUB_CACHE` / `HUGGINGFACE_HUB_CACHE` /
  `HF_HOME`+`hub` / `HUGGINGFACE_HUB`+`hub` keep higher precedence so an
  operator can override, e.g. a mounted shared cache; else `$NVLLM_HOME/hub`,
  default `~/.nvllm/hub`).
  ⚠️ **Call `hub_root()`, not `hf_hub_root()`** — the field is a `Path` (or
  `None`), so calling it raises `TypeError`. This is a known footgun that
  regressed once. Same pattern again: `state_root` (field) + `state_dir()`
  (method; env `NVLLM_STATE_DIR`, default `~/.local/share/nvllm-serve`) — the
  field *cannot* share the method's name, so it is deliberately `state_root`.
  Every env-backed knob is parsed in its `default_factory` — `from_env()` is a
  documented alias for `cls()`, so there is no second place to wire a new env var.
  **NVFP4 worker knobs (0.12.0):** `worker_load_format` (`NVLLM_LOAD_FORMAT`,
  default `auto`), `worker_max_batched_tokens` (`NVLLM_MAX_BATCHED_TOKENS`,
  default `8192`), `worker_speculative` (`NVLLM_SPECULATIVE`, `auto`/`on`/`off`,
  default `auto`) and `worker_spec_tokens` (`NVLLM_SPEC_TOKENS`, default `3`) —
  all consumed by `workers._serve_cmd` for NVFP4 non-judge workers only.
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
  `_vllm_bin()` / `_omni_bin()` resolve the worker binary **in the isolated
  venv's `bin`** (else `PATH`); `is_omni_model(info)` (generic marker scan —
  `_OMNI_MODEL_TYPE_MARKERS` / `_OMNI_ARCH_MARKERS`, extendable via
  `NVLLM_OMNI_MARKERS`, same "never a specific repo" rule as decision-model
  detection) and `_serve_cmd(info, s, port, is_judge=False)` build the worker
  command: plain `vllm serve` for normal models, `vllm-omni serve … --omni` for
  omni-modality ones (the vllm-omni wheel intercepts the vLLM CLI, so it needs
  vllm installed first — see the components order in the README).
  **NVFP4 fast path (0.12.0):** an NVFP4-quantized, non-judge worker
  (`info.quantization == "nvfp4"`) additionally gets the GB10-validated flag set:
  `--load-format fastsafetensors` (only when `_fastsafe_available()` — a
  dist-info / package-dir scan of the running interpreter site-packages, no
  import — is true; an explicit `settings.worker_load_format` value other than
  `auto` is passed through verbatim), `--async-scheduling`,
  `--max-num-batched-tokens <worker_max_batched_tokens>` (default 8192; vLLM
  default is 2048), and MTP speculative decoding
  (`--speculative-config` as a JSON string — `{"method": "mtp",
  "num_speculative_tokens": <worker_spec_tokens>}`) only when the checkpoint
  ships an MTP head (`info.has_mtp`; `worker_speculative` in auto/on). A model
  without the head is never spec-decoded — that would fail engine startup.
  Omni models and the Router judge get none of these. The user
  `worker_extra_args` are appended **last** so they can override any of the
  auto flags (see the NVFP4 tests in `tests/test_workers.py`). Up to `settings.max_models` non-judge models resident at once (default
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
  models (total/supported/decision/nvfp4/mtp/loaded — the `nvfp4`/`mtp` counts
  are the 0.12.0 quantization + MTP-head detection surfaced for the operator),
  workers (state/pid/port/inflight/is_judge/log),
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
  **The WebUI + components endpoints (0.10.0; 0.11.0: engine → components):**
  `GET /` returns the WebUI page (`webui_mod.page_html()`) — the **service
  serves the page on its own port** (same origin, no proxy); `GET
  /api/service` returns `{up, version, service{installed,enabled,active,unit,
  port,url,root}, components{...}}` (the WebUI header + the dashboard — the
  components picture is `components_mod.status()` itself). `GET
  /api/components` (same shape), `GET /api/components/jobs`, `GET
  /api/components/jobs/{id}` (404 unknown), and `POST /api/components/install`
  (body `{component, version?}` — 400 unknown component / bad version, **409
  when another install is running**) drive the 组件 panel.
  `app.state.component_jobs = components_mod.ComponentStore()`.
  The 0.10.0 `/api/engine*` endpoints and `engine_jobs` are **gone**.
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
  a real command since 0.9.0** (downloads from HuggingFace into NvLLM's own hub
  cache, `$NVLLM_HOME/hub`, which the service already serves from; `hf.py` runs
  the **hf-cli component** as a subprocess, `client.cmd_pull` polls the
  service's job store — 0.11.0: if the hf-cli component is missing the pull
  fails with install guidance). Publishing remains refused (that was the
  original deliberate NvLLM trait). `create` and `rm` are **real subcommands** since 0.4.0:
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
  (rotating handler on the root logger, 10 MB × 3 → `service.log`) **before**
  the components preflight, so startup logs land in the file too. **0.9.0:** `webui` is
  special-cased locally like serve/daemon (`webui.cmd_webui(rest)` —
  start|stop|restart|status, `--port P`) and `pull MODEL` is a real subparser
  (`--mirror URL` / `--direct` / `--server` → `client.cmd_pull`).
  **0.10.0:** the service lifecycle is **special-cased locally** like serve/daemon:
  `start` → `daemon.service_start()`, `stop` → `daemon.service_stop()`
  (a model argument prints a pointer to `nvllm unload` — it never silently
  unloads), `restart` → `daemon.service_restart()`, `status` →
  `daemon.service_status()`. New subparsers: `unload MODEL`, `tui`
  (`tui.run_tui(url)` — imported **lazily** inside the dispatch).
  `webui` is now `webui.cmd_webui(rest)` = print/open the URL (the 0.9.0
  `webui start|stop|restart|status` verbs are gone — the service owns the page).
  **0.11.0:** `components status|install NAME [--version V]` (→
  `client.cmd_components`; `engine status|pull` is gone) and the serve path
  runs `_preflight_components()` — an **advisory warning only** (missing
  vllm / hf-cli → print install guidance + "The service is running; model
  loads will report the missing engine" — it never exits; the service MUST
  come up before the engine is installed, which is the whole point of the
  components flow).
- `client.py` — the Ollama-style client commands (list/ps/show/run/stop/version/
  pull/components/create/rm/route/router/logs/doctor). Synchronous `httpx` (CLI
  is a foreground process; no event loop).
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
  **0.11.0:** `cmd_components(url, action, *, component, version)` replaces
  `cmd_engine` — `status` prints `isolated venv: …` + each of hf-cli /
  vllm / vllm-omni (installed X（最新稳定 Y）/ 未安装, with the component's
  desc indented), `install` POSTs `/api/components/install` and polls
  `/api/components/jobs/{id}` printing `phase · progress` lines until
  `success` + 组件已就绪 (Ctrl-C detaches; the install keeps running in the
  service — the job store is the source of truth).
- `anthropic.py` — Anthropic Messages API ↔ OpenAI translation (request body,
  non-streaming message, `AnthropicStream` state machine for SSE). ⚠️ the
  `AnthropicStream.finish` **attribute** (finish_reason) is distinct from the
  `close()` **method** that emits the tail events — don't rename one onto the
  other (instance attribute would shadow the method). Served at
  `POST /v1/messages` so Claude Code and other Anthropic clients **pointed at
  the service** work against local models (0.11.0: `nvllm launch` removed —
  configure the agent CLI with its normal base URL/token; the old
  `claude-launch/settings.json` flow is gone). Claude Code always sends
  `tools` + `tool_choice:"auto"` → its worker needs
  `NVLLM_WORKER_EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser
  hermes"` (parser per model family) or requests 400.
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
- **vLLM version drift**: the engine is now the **vllm component** in the
  isolated venv (latest stable by default; pin with `nvllm components install
  vllm --version X`) — so flag compatibility is set by the *installed*
  component's version, not by NvLLM. Probe a flag with
  `vllm serve --help=<flag>` (help is grouped into "Config Groups"). Don't
  re-add flags removed in that version to the worker cmd — a worker that
  exits `rc=1` during startup is usually an unrecognized argument.
- **Worker log dir**: `NVLLM_LOG_DIR` (env-only, read by `Settings.from_env()`;
  default `~/.local/share/nvllm-serve/logs`). `install.sh` / the systemd unit set it
  to `<install_root>/logs` so an uninstall removes logs with the rest.
- **Startup preflight**: `run_server` (the `serve` path) calls
  `_preflight_components()` — an **advisory warning only, it never exits**:
  missing `vllm` / `hf-cli` in the isolated venv prints install guidance
  ("The service is running; model loads will report the missing engine") and
  the service comes up anyway (the 0.11.0 purification contract: it must start
  *before* the engine exists). Tests build the app directly and never hit it —
  and client commands must never trigger it either.
- **CLI tests**: `tests/test_cli.py` runs the client commands against the real
  app on a **real port** (uvicorn thread; the `live_server` fixture reuses the
  conftest stub pattern) because the CLI talks real HTTP — TestClient can't be
  used. REPL tests inject `in_fn`/`out_fn` to script the whole session (no sleeps).
- **CI**: `.github/workflows/ci.yml` runs the suite on ubuntu / Python 3.12 — keep
  the test suite GPU-free and vLLM-free (stub worker + fake hub cache).
