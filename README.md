# nvllm

Ollama-style **pure model service** — the **NvLLM** resident inference
service: one `nvllm` CLI, a resident model service, and two **equal** control
surfaces (TUI + WebUI). 0.11.0 purification: NvLLM ships **no inference
engine and no download tool** — after install you pull the latest-stable
**HF CLI / vLLM / vLLM-Omni** into NvLLM's own isolated environment (from the
TUI「组件」, the WebUI「组件」, or `nvllm components install`), and NvLLM
drives them. Your own agent CLIs (Claude Code, Codex, …) point at the service
directly.

> **中文文档：** [README.zh-CN.md](README.zh-CN.md)

> **0.3.0 breaking change:** the CLI is now a single `nvllm <command>` entry
> (Ollama-style). The old `nvllm-serve` binary is gone — `nvllm serve` replaces
> it (the installer retires the old symlink/unit automatically).
>
> **0.4.0:** `nvllm create` virtual models (base + system prompt + sampling
> params — metadata only, weights untouched), image & tool-call UX in `run`/REPL,
> and a self-contained one-line install (tarball bundles python + vLLM + nvllm).
>
> **0.5.0:** the Router judge is now a **decision model** (System
> One) — a small, always-resident model that picks the best backend model by
> *scoring the candidate options*, not by free text. Two judge backends
> (default: vLLM + logprob scoring; optional: in-process HuggingFace
> one-forward-pass readout), a `nvllm route` dry-run, and the license moves
> **Apache-2.0 → MIT**.
>
> **0.6.0:** routing is now an **opt-in, activatable
> capability**. `nvllm router on` scans your model cache for **System One
> decision models** (detected by a decision-marker file or a `decision` name —
> generic, never a hardcoded local model), lets you
> pick the judge — with an optional **recommendation** from an already-loaded
> local model — and persists the choice so that the next `nvllm serve` runs the
> judge **resident** and a new **`AutoRouter`** option appears in the model
> list; selecting it routes each request to the best local model. `nvllm router
> off` / `nvllm router status` deactivate and inspect it. Packaging is now
> **Ollama-style**: the Release tarball is a small source bundle (a few MB,
> single GitHub asset) and `install.sh` pulls the vLLM engine via `pip` at
> install time — no more 2 GB-split, bundled-venv tarball.
>
> **0.7.0:** **observability for real-world use.** Every request
> is now logged with its model resolution (`requested → resolved`, status,
> latency; errors at warning level); the service also writes a rotating
> `service.log` next to the per-model worker logs; and two new commands:
> `nvllm logs` (list log files, tail one, `-f` follow) and `nvllm doctor`
> (one-glance environment + service health: GPU, models, workers, router,
> limits, paths).
>
> **0.8.0:** **the resident service is now the default.** A
> plain `curl | bash` (or `install.sh`) installs *and enables* the systemd
> **user** service out of the box — NvLLM is a resident inference service, so
> that is the sensible default (`--no-service` opts out, e.g. containers/CI;
> `--with-service` is kept as a back-compat no-op). New **`nvllm daemon`**
> command manages the service from the CLI — `install | status | start | stop |
> restart | uninstall` — so (re)adding the service never needs the installer
> again. The unit template has one source of truth (`nvllm_service/daemon.py`),
> which `install.sh` delegates to. Unknown commands get a did-you-mean hint
> (`nvllm sever` → `did you mean 'serve'?`).
>
> **0.8.1:** hotfix — the 0.8.0 did-you-mean hint ran *before*
> argparse and rejected the `nvllm --version` flag (→ rc 2); that is exactly what
> `install.sh`'s install-time smoke test runs, so a 0.8.0 install aborted *before*
> the symlink, the service, and `install.json` were written. `nvllm --version` /
> `-V` are now answered at the CLI top level (like `--help`), so the natural
> version flag works again and the installer runs to completion. +2 tests → 221 green.
>
> **0.8.2:** **fast, actionable feedback when a model load fails.**
> A worker that dies during load (OOM, port in use, engine-core crash) now fails
> within seconds instead of waiting out the full `load_timeout` (default 30 min):
> the readiness wait watches the worker log for fatal signatures (e.g.
> `No available memory for the cache blocks`) and bails even when the parent
> `vllm serve` hangs in teardown. Every load-failure error — including the API's
> 502 — now carries the worker log tail, so you see the *reason* without hunting
> the log file; worker logs are fresh per load, so a retry never inherits a stale
> failure from the previous attempt. `nvllm launch claude` also no longer leaks an
> ambient `ANTHROPIC_MODEL` into the spawned session — the model name travels
> through its settings.json only. +2 tests → 223 green.
>
> **0.9.0:** **an on-demand WebUI + real model downloads.**
> `nvllm webui start|stop|restart|status` brings up a single-file control panel
> (dashboard / models / pull / mirror settings / live download progress) on its
> own process (default port 8024, `$NVLLM_WEBUI_PORT`); it consumes **nothing
> while stopped** — no unit, no process. `nvllm pull <org>/<name>[:tag]`
> (Ollama-style, `--mirror URL` / `--direct`) downloads from HuggingFace into the
> same hub cache the service already serves from; downloads run **in the
> resident service** (job store), so they survive the WebUI stopping or the
> CLI exiting — Ctrl-C just detaches. Mirror auto-selection probes the official
> endpoint then your configured mirrors (default: hf-mirror.com), caches the
> choice for 10 min, and never touches `HF_ENDPOINT`; the config lives in one
> shared `hf.json` that the WebUI's mirror tab edits. A finished pull
> re-scans the catalog in place — the model appears in `nvllm list` without a
> restart. +56 tests → 279 green.
>
> **0.10.0:** **two equal control surfaces, a real service
> lifecycle, and the vLLM engine inside NvLLM's own sandbox.**
> **TUI + WebUI, no hierarchy:** `nvllm tui` (terminal) and `nvllm webui`
> (browser) offer the *same* features — dashboard, models, model pull, mirror
> settings, the vLLM engine, the logs — and differ only in interaction. The
> WebUI is served by the resident service on **its own port (8004)**: no second
> process, no proxy.
> **Service lifecycle:** `nvllm start` (enable + start → autostart at boot and
> auto-restart after a crash), `nvllm stop` (disable + stop → cancels both),
> `nvllm restart` (restart only → the autostart settings are untouched) and
> `nvllm status`. Installing and starting are now two verbs: `install.sh`
> installs the unit, `nvllm start` brings it up. (Model unloading moved to
> `nvllm unload MODEL`.)
> **The engine, isolated:** from either surface you can pull the **vLLM project
> files** into NvLLM's own environment (`$NVLLM_HOME/engine` + a private venv)
> and install them there — the engine that drives your models never touches the
> system Python. `nvllm engine status|pull` does the same from the CLI.
> +30 tests → 309 green.

> **0.11.0 (this release):** **purification — NvLLM becomes a *pure model
> service*.** The install now ships only the service itself (fastapi / uvicorn /
> httpx / pydantic / pyyaml) — **no vLLM, no huggingface_hub, no engine
> pre-install** (the `--vllm-version` pin is gone from install.sh /
> update.sh). After `nvllm start`, pull the pieces you need into NvLLM's own
> isolated venv — *never the system environment* — from the TUI (「组件」), the
> WebUI (「组件」 tab) or the CLI (`nvllm components status|install`):
> **hf-cli** (the Hugging Face CLI — NvLLM drives `hf download` as a
> subprocess), **vllm** (the inference engine — one `vllm serve` worker per
> model), **vllm-omni** (the omni-modality extension). The **model cache is
> NvLLM's own** — `$NVLLM_HOME/hub`, isolated from the system
> `~/.cache/huggingface` (install.sh migrates existing `models--*` once).
> The service **must start with no engine** — the preflight is a warning with
> guidance, not an exit; model loads report the missing engine until it is
> pulled in. `nvllm launch` is removed — point your own agent CLIs at the
> service (Anthropic API at `/v1/messages`, OpenAI at `/v1`). The WebUI
> gains a **「日志」 tab** (TUI parity) and the 引擎 tab becomes **「组件」**.
> launch.py / engine.py removed, test_components.py added, test_hf reworked to
> the `hf` subprocess model → **311 green**.
>
> **0.12.0 (this release):** **NVFP4 fast path.** NvLLM now recognizes every
> NVFP4 checkpoint shape in the wild and tunes its workers accordingly:
> - **Quant detection fixed** — previously only the classic `quant_algo:NVFP4`
>   shape was read; the other five spellings (MIXED_PRECISION + modelopt, the
>   compressed-tensors `nvfp4-pack-quantized` group, W4A16_NVFP4, the
>   `modelopt_mixed` variant, and checkpoints that ship no `quantization_config`
>   at all) were misreported. Now all six resolve to `nvfp4` (with the
>   weight-scale-tensor signature as the last resort for no-config models), so
>   `nvllm list` / `show` / the Router / `doctor` all agree.
> - **MTP head detection** — a snapshot that ships a multi-token-prediction
>   head (the marker keys NVIDIA and several families set in `config.json`) is
>   flagged `has_mtp`. 30 of the local models carry one.
> - **Automatic NVFP4 worker flags** — an NVFP4-quantized, non-judge worker now
>   gets the flag set that was validated by hand on GB10: `--load-format
>   fastsafetensors` (only when the venv actually ships the loader),
>   `--async-scheduling`, `--max-num-batched-tokens 8192`, and **MTP
>   speculative decoding** (`--speculative-config {method: mtp, ...}`) when the
>   model has the head. No manual `NVLLM_WORKER_EXTRA_ARGS` needed.
> - **New knobs** (env, same `NVLLM_` style): `NVLLM_LOAD_FORMAT` (default
>   `auto`), `NVLLM_MAX_BATCHED_TOKENS` (default `8192`), `NVLLM_SPECULATIVE`
>   (`auto` / `on` / `off`, default `auto`), `NVLLM_SPEC_TOKENS` (default `3`).
> `nvllm doctor` now reports the NVFP4 / MTP model counts and the active
> tuning knobs → **335 green**.
>
Built to serve **NVFP4-quantized** models at full speed on **DGX Spark (GB10)**
unified memory. It discovers models from your local HuggingFace hub cache,
serves them on a single fixed port (default **8004**), and exposes the
**Ollama** (`/api/*`), **OpenAI** (`/v1/*`) and **Anthropic** (`/v1/messages`)
APIs. Each model runs in its own `vllm serve` subprocess so crashes are
isolated and the supervisor can reap and respawn.

> **Interactive demo report:** [`index.html`](index.html) — a single-file,
> dependency-free walkthrough of the features and usage, with a live
> connect-and-chat panel. Live at <https://FaberEli.github.io/NvLLM/>
> (GitHub Pages). For the live panel, open it on a machine where
> `nvllm serve` is running and the panel becomes a working client (the service
> sends permissive CORS headers for browser clients).

## Ollama-style CLI (`nvllm`)

The usage feels like Ollama — `nvllm <command>` — while keeping NvLLM's own
traits: **models come from your local HuggingFace cache** (discovered, not
downloaded), and model names are `org/name[:tag]`.

```bash
nvllm serve                          # start the service in the foreground (no systemd)
nvllm daemon status                  # systemd user service: install|status|start|stop|restart|uninstall
nvllm list                           # models in the local HF cache (table)
nvllm list nvidia/Qwen               # …filtered by name prefix
nvllm show nvidia/Qwen3-8B-NVFP4     # details: family, params, quant, context, capabilities
nvllm run nvidia/Qwen3-8B-NVFP4 "用一句话介绍你自己"   # one-shot prompt
nvllm run nvidia/Qwen3-8B-NVFP4      # interactive REPL: /help /bye /clear /set /show
nvllm create assistant --from nvidia/Qwen3-8B-NVFP4 \
  --system "你是一个简洁的中文助手" --temperature 0.3    # virtual model (metadata only)
nvllm rm assistant                   # remove a virtual model
nvllm route "prove sqrt(2) is irrational"   # preview which model 'auto' would pick (dry-run)
nvllm router on                            # activate auto-routing: pick a decision-model judge (interactive)
nvllm router on --judge acme/DecisionLM    # …or name the judge directly (no prompt)
nvllm router status                        # show activation state + the decision models in cache
nvllm router off                           # deactivate auto-routing
nvllm components status              # installed vs latest-stable: hf-cli / vllm / vllm-omni
nvllm components install hf-cli      # pull the HF CLI into NvLLM's own venv (fast, pure Python)
nvllm components install vllm        # then the inference engine (pulls the matching torch+CUDA)
nvllm components install vllm-omni   # the omni-modality extension (install vllm first)
nvllm ps                             # loaded (resident) models + UNTIL
nvllm unload nvidia/Qwen3-8B-NVFP4   # unload a model (nvllm stop = stop the service)
nvllm logs                           # list log files + tail the service log
nvllm logs <model> -f                # follow one log (service.log or a model)
nvllm doctor                         # environment + service health report
nvllm version                        # CLI + server version
```

### Pulling components into NvLLM's own environment (`nvllm components`)

Since 0.11.0 NvLLM is a **pure model service**: the install ships no
inference engine and no download tool. The three components below live in
NvLLM's own isolated venv (`$NVLLM_HOME/venv`) — never the system
Python — and are pulled from the TUI (「组件」), the WebUI (「组件」 tab) or
the CLI:

- **hf-cli** — the Hugging Face CLI (`huggingface_hub`). NvLLM drives
  `hf download` as a subprocess (the mirror choice travels in the
  child env's `HF_ENDPOINT` only); this is what `nvllm pull` uses.
  Pull it first — pure Python, installs in seconds.
- **vllm** — the vLLM inference engine. NvLLM spawns one `vllm serve`
  subprocess per loaded model (pulls the matching torch + CUDA wheels —
  several GB, one-time).
- **vllm-omni** — the omni-modality extension: its CLI intercepts vLLM's
  CLI (passthrough without `--omni`, omni serving with it) and a vLLM
  plugin entry point registers the omni models. Install `vllm` first.

```bash
nvllm components status                          # installed vs latest-stable, per component
nvllm components install hf-cli                  # pull the HF CLI (fast, pure Python)
nvllm components install vllm                    # the engine (a few minutes; needs network)
nvllm components install vllm-omni               # the omni extension
`nvllm components install vllm --version 0.31.0`   # pin a specific version
```

An install runs **in the resident service** (one at a time; Ctrl-C just
detaches — the job keeps running in the service). Until the engine is in
place the service still starts and serves every control surface — model
loads simply report the missing engine, with guidance. Your own agent CLIs
(Claude Code, Codex, …) point at the service directly: Anthropic clients at
`/v1/messages`, OpenAI clients at `/v1`. Claude Code always sends
`tools` + `tool_choice:"auto"`, so its worker needs
`NVLLM_WORKER_EXTRA_ARGS="--enable-auto-tool-choice --tool-call-parser hermes"`
(start the service with it; the parser name depends on the model family).

The `nvllm run` REPL keeps multi-turn history; `/set temperature 0.7` (or
`top_p` / `num_predict`) changes sampling for the session. End a line with `\`
to continue it.

### Virtual models (`nvllm create`)

The Ollama `ollama create` counterpart — with NvLLM's trait intact: **no
weights are ever copied or downloaded**. A created model is pure metadata —
a base model (from your HF cache) plus a system prompt and sampling params:

```bash
nvllm create assistant --from nvidia/Qwen3-8B-NVFP4 \
  --system "你是一个简洁的中文助手" --temperature 0.3 --top-p 0.9 --num-predict 512

nvllm show assistant     # base, system, params (details.parent_model marks it)
nvllm run assistant "用一句话介绍你自己"
nvllm rm assistant       # removes the virtual model; base model stays in the HF cache
```

Two virtual models on the same base **share one worker process** — the wrapper
is injected per request (system message + option merge, request options win),
so `nvllm ps` only ever shows the base. `nvllm rm <real-model>` is still
refused with guidance (delete the `models--*` cache dir yourself); only created
models can be removed.

### Images & tools

The proxy already speaks vision and tool-calls to vLLM; the CLI exposes both:

```bash
nvllm run <VLM模型> --image cat.png "图里有什么"            # --image repeats
nvllm run <模型> --tools tools.json "查一下北京的天气"      # OpenAI tool array, JSON file
```

In the `run` REPL, a line that is an existing **image path**
(`.png/.jpg/.jpeg/.webp/.gif/.bmp`) sends an image turn (like Ollama's paste);
`/tools tools.json` loads tool definitions for the rest of the session
(`/tools` shows the current set). Assistant tool calls print as
`⚙ tool: name({"arg": …})` and are kept in the history so follow-up turns
include them.

**`nvllm` ↔ `ollama`**

| nvllm | ollama | note |
|---|---|---|
| `nvllm serve` | `ollama serve` | start the server (foreground) |
| `nvllm daemon …` | — | NvLLM-only: install / start / stop / inspect the systemd user service (installed by default since 0.8.0) |
| `nvllm start` | — | NvLLM-only (0.10.0): start the resident service — autostart at boot + auto-restart after a crash |
| `nvllm stop` | — | NvLLM-only (0.10.0): stop the resident service (also cancels autostart + auto-restart) |
| `nvllm restart` | — | NvLLM-only (0.10.0): restart the service — the autostart settings are NOT changed |
| `nvllm status` | — | NvLLM-only (0.10.0): service state — installed / enabled / active / URL |
| `nvllm tui` | — | NvLLM-only (0.10.0): the terminal control interface — same features as the WebUI |
| `nvllm webui` | — | NvLLM-only (0.10.0): the browser control interface — on the service's own port (8004) |
| `nvllm components status|install` | — | NvLLM-only (0.11.0): the pieces NvLLM runs on — hf-cli / vllm / vllm-omni — installed into its own isolated venv |
| `nvllm list` | `ollama list` | NvLLM lists the **local HF cache**; Ollama lists registry-downloaded models |
| `nvllm run` | `ollama run` | one-shot prompt or interactive REPL |
| `nvllm ps` | `ollama ps` | loaded models |
| `nvllm unload MODEL` | `ollama stop` | unload a model (since 0.10.0 `nvllm stop` stops the **service**) |
| `nvllm show` | `ollama show` | model details |
| `nvllm create NAME --from M` | `ollama create` | **metadata only**: base + system + params (NvLLM never copies weights; Ollama builds a GGUF) |
| `nvllm pull <org>/<name>[:tag]` | `ollama pull` | **real since 0.9.0** — downloads from HuggingFace (official or an auto-selected mirror) into the hub cache the service already serves from; the download runs in the service, so it keeps going after Ctrl-C. Bare names are rejected; `:tag` pins a revision |
| `nvllm rm NAME` | `ollama rm` | works for **created** models; for HF-cache models it prints guidance (delete the `models--*` dir) |
| `nvllm router on\|off\|status` | — | NvLLM-only: **activate / deactivate / inspect** the decision-model Router (pick the judge, optional recommend) |
| `model: "AutoRouter"` | — | NvLLM-only: the resident decision-model judge routes this request to the best local model (appears once routing is activated) |
| `model: "auto"` | — | NvLLM-only: hidden back-compat alias that also triggers the Router |
| `nvllm route TEXT` | — | NvLLM-only: preview the routing decision + distribution (runs only the judge) |

Client commands talk to a running server over HTTP (default
`http://127.0.0.1:8004`; override with `NVLLM_SERVER` or `--server`).

## How it works

- **Discovery** — scans `HF_HUB_CACHE` (or `~/.cache/huggingface/hub`) and builds a
  catalog of models, detecting capabilities (completion / embedding / tools) and
  flagging anything vLLM can't serve.
- **Workers** — one `vllm serve` process per model. The manager starts it on a
  free port, polls `/health` until ready, and reaps crashed workers. Up to
  `--max-models` non-judge models (default `1`) may be resident at once; when a
  new model would exceed that, the least-valued resident is evicted (expired
  workers first, then least-recently-used). Idle workers past their `--keep-alive`
  are unloaded automatically. The configured Router judge is never evicted.
  Loading is **serialized** (one model loads at a time — safe on shared/unified
  memory), while already-loaded models serve **concurrently**.
- **Proxy** — each request is resolved against the catalog, a worker is ensured,
  then the call is forwarded. Ollama bodies are translated to OpenAI and back,
  including streaming (OpenAI SSE in, Ollama NDJSON out).

## Routing (auto model selection with a decision model)

Set `--router-judge` to a **decision model** (a *System One* structured-decision
model — e.g. `startlux-models/StartLux-Decision-v1.1-4B-Instant` or
`internlm/Intern-Decision-4B`), not a chat LLM. It stays resident and is never
evicted. Then any inference request can use `model: "auto"`: the judge reads the
request plus the list of candidate models, **scores the candidates as options
(A/B/C, …) and picks the best one**, and the service forwards to it.

Routing is a "pick one of N" decision — exactly what these models are trained
for — so instead of parsing free text the Router reads the judge's
**probability distribution over the candidate options** and takes the argmax.
That distribution is exposed (see `/api/route` below), so you see the confidence,
not just the winner.

## Activating the Router (0.6.0, opt-in)

The Router is **off by default** and is a capability you **activate** with a
command — not a flag you remember at startup. Activation is Ollama-flavored:

```bash
nvllm router on        # interactive: scan cache for decision models → pick the judge
nvllm router status    # is it active? which judge? what decision models are in cache?
nvllm router off       # deactivate
```

What `nvllm router on` does:

1. **Scans your model cache for *System One* decision models.** A model is
   recognized as a decision model when its snapshot carries a decision-marker
   file (**`decision_config.json`** or **`model_router.yaml`** — a vendor file
   convention) or its name carries the `decision` class keyword (StartLux /
   Intern / SII all ship `*-Decision`). Detection is **generic** — NvLLM does
   **not** hardcode any specific local model name. If **none** are found, it
   reports that activation failed and prints `hf download <org>/<decision-model>`
   guidance (or name one directly with `--judge`).
2. **Lists the decision models** you have, numbered, and lets you pick the judge.
   You can also pass the judge directly to skip the prompt:
   `nvllm router on --judge acme/DecisionLM`.
3. **Optional: ask a local model to recommend one.** An extra option (on by
   default) hands the decision models' metadata to an **already-loaded** local
   model (falling back to the largest servable chat model), which reads them and
   returns a recommendation; the list is shown again so you can accept or override
   it. Disable with `--no-recommend`.
4. **Persists the choice** (`state_dir()/router.json`). It takes effect on the
   **next `nvllm serve`** — at that startup the judge becomes a **resident**
   worker (never evicted) and a new **`AutoRouter`** option appears in
   `nvllm list`, `/api/tags`, and `/v1/models`. Selecting it routes each request
   through the resident judge to the best local model:

   ```bash
   nvllm run AutoRouter "prove that sqrt(2) is irrational"   # judge picks the backend
   ```

The hidden `model: "auto"` alias still works (0.5.0 back-compat), and the
`--router-judge` / `--router-candidates` / `--router-backend` /
`--router-top-logprobs` startup flags still work too — an **explicit startup flag
wins** over a persisted activation, and an activation wins over the off default.

### Judge backends

| `--router-backend` | How the judge runs | Notes |
|---|---|---|
| `vllm` (default) | the judge is a `vllm serve` worker; the choice is read from the response's `top_logprobs` over the option letters | zero new dependencies, reuses all worker lifecycle; works on DGX Spark with vLLM 0.31 |
| `transformers` | the judge is loaded **in-process** (HuggingFace + torch) and read with **one forward pass** — the native "softmax over the allowed option symbols" | more faithful; needs `transformers`+`torch` in the service env and a transformers build that knows the model's architecture |

Both backends share the same scoring core, so they agree on how a distribution
becomes a choice. If the judge can't be consulted or returns nothing usable, the
Router degrades to the **largest candidate** rather than failing the request.

### Dry-run: `nvllm route`

Preview the decision **without consuming a backend model** (only the judge runs) —
handy for exploring routing:

```bash
nvllm route "prove that sqrt(2) is irrational"
# route -> nvidia/Qwen3-14B-NVFP4:main    (backend: vllm-logprob, judge: …)
#   distribution:
#       0.3410  ##########  nvidia/Qwen3-14B-NVFP4:main
#       0.2827  ########  nvidia/Qwen3-32B-NVFP4:main
#       …
```

### Setup

**Recommended (0.6.0, opt-in):** activate the Router from the CLI, then restart
the service so the judge goes resident:

```bash
nvllm serve                                # start the service
nvllm router on                            # scan cache → pick the judge (or: --judge …)
nvllm router status                        # confirm: judge + candidates + decision models
# restart so the activation takes effect (the judge goes resident, AutoRouter appears):
nvllm serve
nvllm list                                 # note the new "AutoRouter" entry
curl -s localhost:8004/api/router | jq     # enabled + judge + candidates
nvllm route "what is 2+2?"                 # dry-run preview (runs only the judge)
curl -s localhost:8004/api/chat -d '{      # real routing via AutoRouter
  "model": "AutoRouter",
  "messages": [{"role": "user", "content": "hello"}]
}'
```

**Alternative (0.5.0, explicit startup flags):** pass the judge at `serve` time —
this path wins over a persisted activation:

```bash
nvllm serve \
  --router-judge startlux-models/StartLux-Decision-v1.1-4B-Instant \
  --router-candidates "nvidia/Qwen3-8B-NVFP4,nvidia/Qwen3-14B-NVFP4,nvidia/Qwen3-32B-NVFP4,nvidia/Phi-4-reasoning-plus-NVFP4" \
  --router-top-logprobs 10 \
  --gpu-memory-utilization 0.35     # see the DGX Spark note below
```

> **Practical notes (validated on DGX Spark GB10):**
> - **Constrain candidates** with `--router-candidates`. With dozens of models in
>   the cache the option list is long; keep it to the few models you actually
>   route between. `--router-top-logprobs` must be ≥ the number of candidates so
>   every option letter is captured.
> - **Use a decision model, and prefer the 4B class.** Measured with the same
>   prompts: a **4B** decision model picks the light model for trivial tasks and
>   the vision model for image requests (clear signal), while the **0.8B** model
>   was near a coin-flip and occasionally wrong-direction. When the candidates are
>   all similar general LLMs the distribution is naturally flatter.
> - **Licensing of the judge:** `StartLux-Decision` is CC-BY-NC-4.0 (non-commercial),
>   `Intern-Decision` / `SII-Decision` are Apache-2.0. Pick per your use.
> - **`--gpu-memory-utilization`**: the judge is a worker too. On the Spark the
>   OS/desktop hold much of the 128G, so the default `0.5` can fail to start
>   (it requests ~61G of the 122G device). Use a lower value (e.g. `0.35`) for the
>   resident judge; the decision model is small and needs little.

## Installation

### One-click (recommended)

Prerequisites: **Linux** (validated on DGX Spark GB10, aarch64) with a CUDA
GPU, and **Python ≥ 3.11**.

```bash
git clone https://github.com/FaberEli/NvLLM.git && cd NvLLM
./scripts/install.sh
```

The installer:

1. creates a self-contained install root at `~/.nvllm/` (venv + logs + metadata
   + the model cache dir `hub/`);
2. **installs only the pure service** (0.11.0) — the `nvllm` CLI + its (small)
   Python dependencies (fastapi / uvicorn / httpx / pydantic / pyyaml); **no
   vLLM, no huggingface_hub** — the engine and the download tool are pulled in
   *after* start, as components (`nvllm components install`);
3. migrates your existing `models--*` cache entries into `$NVLLM_HOME/hub`
   (once — from 0.11.0 on the model cache is NvLLM's own, isolated from the
   system `~/.cache/huggingface`);
4. symlinks `nvllm` into `~/.local/bin` (retiring any legacy `nvllm-serve` link);
5. installs + enables a systemd **user** service (autostart, restart-on-crash) —
   **the default since 0.8.0**, because NvLLM is a resident service. Pass
   `--no-service` to skip it (containers/CI). Without systemd the install still
   succeeds — run `nvllm serve` in the foreground instead.

It is idempotent — re-running it upgrades in place (and re-establishes the
service).

### Updating

```bash
./scripts/update.sh                 # updates nvllm (the service + its scripts)
```

The service update does **not** touch the components (vLLM / vLLM-Omni / HF CLI)
— they are upgraded individually with `nvllm components install <name>` (the
latest stable goes in; an installed version stays put until you ask).

### Uninstalling (restores the environment)

```bash
./scripts/uninstall.sh              # stops the service, removes ~/.nvllm/ + the PATH symlink
./scripts/uninstall.sh --purge      # …and also deletes the model/JIT caches (destructive)
```

Since 0.11.0 your model weights live in `$NVLLM_HOME/hub` — **inside** the
install root, so they are removed with it. The **legacy external caches** (the
system `~/.cache/huggingface`, flashinfer JIT, torch) are kept by default — the
script lists what it removes and what it keeps before asking.

### Release (one line)

The release tarball is **small** (the nvllm source + installer, a few MB).
The installer creates a venv and `pip install`s **only the pure service**
(0.11.0: fastapi / uvicorn / httpx / pydantic / pyyaml — no engine, no
download tool), so the target needs **network + Python 3.11-3.13** and a few GB
of disk; the engine (several GB) and the models arrive *later* — pulled into
the isolated venv as components and model pulls. This mirrors Ollama's shape
(small download; heavy bits pulled on demand) and, unlike the 0.4.0 "bundled
venv" release, uploads as a **single GitHub asset** (no 2 GB split).
`install.sh` still auto-detects a sibling `venv/` and skips pip if one is
bundled (backward-compat):

```bash
curl -fsSL https://raw.githubusercontent.com/FaberEli/NvLLM/main/scripts/bootstrap.sh | bash
# …or without the systemd user service (containers/CI):
curl -fsSL https://raw.githubusercontent.com/FaberEli/NvLLM/main/scripts/bootstrap.sh | bash -s -- --no-service
```

Build the tarball on any Linux machine (no vLLM/torch needed here — it only
stages source, so it finishes in seconds):

```bash
scripts/build-release.sh        # → dist/nvllm-<version>-linux-aarch64.tar.gz (a few MB)
```

then upload that **single** asset to a GitHub Release — the small size means no
splitting (GitHub's 2 GB single-asset cap is never hit):

```bash
gh release create 0.11.0 dist/nvllm-0.11.0-linux-aarch64.tar.gz --title "nvllm 0.11.0"
```

Knobs: `NVLLM_VERSION`, `NVLLM_RELEASE_URL`, `NVLLM_HOME`; extra args
(e.g. `--no-service`) pass through to the installer.

### Managing the resident service (`nvllm daemon`)

The service is a systemd **user** unit (`~/.config/systemd/user/nvllm.service`)
running `nvllm serve` — autostart and restart-on-crash. Since 0.8.0 the
installer sets it up by default; this command is how you manage it afterwards.
It is a **local** command — it needs no running server:

```bash
nvllm daemon install      # (re)install + enable + start (e.g. after a --no-service install)
nvllm daemon status       # installed? enabled? active?
nvllm daemon restart      # …or: start | stop
nvllm daemon uninstall    # disable + remove the unit
systemctl --user status nvllm    # the raw systemd view, if you prefer
```

### Development install

Work from the repo with an editable venv instead:

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"             # the pure service — no engine needed
python -m pytest -q                 # 311 tests, no GPU needed
```

## Quickstart

The installer already left the service running (0.8.0+) — just use it.
(No systemd, e.g. a container? Run `nvllm serve` in the foreground — default
bind is `0.0.0.0:8004`.)

With the CLI or plain HTTP:

```bash
nvllm list
nvllm run <org>/<Model> "hello"

curl -s localhost:8004/api/tags | jq
curl -s localhost:8004/v1/models | jq

# Ollama chat
curl -s localhost:8004/api/chat -d '{
  "model": "org/Model",
  "messages": [{"role": "user", "content": "hello"}],
  "stream": false
}' | jq

# OpenAI chat
curl -s localhost:8004/v1/chat/completions -d '{
  "model": "org/Model",
  "messages": [{"role": "user", "content": "hello"}]
}' | jq
```

## Configuration

Precedence: **CLI flag > environment variable > default**.

| Flag | Env | Default | Meaning |
|---|---|---|---|
| `--host` | `NVLLM_HOST` | `0.0.0.0` | bind host |
| `--port` | `NVLLM_PORT` | `8004` | bind port |
| `--hf-hub-root` | `HF_HUB_CACHE` / `HF_HOME` | `~/.cache/huggingface/hub` | HF cache to scan |
| `--keep-alive` | `NVLLM_KEEP_ALIVE` | `300` | idle seconds before unload (`-1` keep forever, `0` unload immediately) |
| `--max-models` | `NVLLM_MAX_MODELS` | `1` | max non-judge models resident at once (judge excluded) |
| `--max-model-len` | `NVLLM_MAX_MODEL_LEN` | (vLLM default) | passed to workers |
| `--gpu-memory-utilization` | `NVLLM_GPU_MEMORY_UTILIZATION` | `0.5` | passed to workers |
| `--router-judge` | `NVLLM_ROUTER_JUDGE` | — | a **decision model** to act as the Router judge |
| `--router-candidates` | `NVLLM_ROUTER_CANDIDATES` | all supported | comma-separated repos the Router may route to (keep it to the models you route between) |
| `--router-backend` | `NVLLM_ROUTER_BACKEND` | `vllm` | judge backend: `vllm` (serve + logprob scoring) or `transformers` (in-process one-forward readout) |
| `--router-top-logprobs` | `NVLLM_ROUTER_TOP_LOGPROBS` | `32` | top-k logprobs to request from the judge for option scoring (≥ number of candidates) |
| — | `NVLLM_STATE_DIR` | `~/.local/share/nvllm-serve` | state dir: created-models store (`created.json`), Router activation (`router.json`), and `launch claude` settings.json |

> The Router activation command `nvllm router on` mirrors these flags —
> `--judge`, `--candidates`, `--backend {vllm,transformers}`, `--top-logprobs`,
> plus `--no-recommend` — and stores the choice in `state_dir()/router.json`
> (an explicit `--router-judge` at `serve` time still wins over it).

Also honored by workers: `NVLLM_MAX_NUM_SEQS`, `NVLLM_TRUST_REMOTE_CODE`,
`NVLLM_WORKER_MAX_JOBS`, and `NVLLM_WORKER_EXTRA_ARGS` (raw args appended to every
`vllm serve`, e.g. `"--enable-auto-tool-choice --tool-call-parser hermes"`).
Since 0.12.0 the NVFP4 tuning knobs as well: `NVLLM_LOAD_FORMAT` (default
`auto` — resolves to `fastsafetensors` when the venv ships the loader),
`NVLLM_MAX_BATCHED_TOKENS` (default `8192`), `NVLLM_SPECULATIVE` (`auto` / `on`
/ `off`, default `auto` — only applies to models that ship an MTP head), and
`NVLLM_SPEC_TOKENS` (default `3`).

CLI client commands (the `nvllm` CLI) additionally honor `NVLLM_SERVER` —
the server URL (default `http://127.0.0.1:8004`); each command also accepts
`--server URL`.

> **DGX Spark (GB10):** the OS/desktop consumes a large share of the 128G
> unified memory, so vLLM's default `gpu-memory-utilization` of 0.92 fails at
> startup. `0.5` is a safe default there; raise it on a dedicated machine.

> **NVFP4 first load (DGX Spark):** the first request JIT-compiles the
> FlashInfer CUTLASS NVFP4 GEMM kernels into `~/.cache/flashinfer`. That is a
> large, memory-hungry one-time build — at the default parallelism it
> OOM-kills `nvcc` (SIGKILL / exit 137) on the Spark's shared 128G. Set
> `NVLLM_WORKER_MAX_JOBS=2` (or 3–4). The kernels are cached, so subsequent
> loads are fast.

> **NVFP4 fast path (0.12.0):** NVFP4 models no longer need any of the flags
> below — the worker command is built with `--load-format fastsafetensors`
> (when present in the venv), `--async-scheduling`, `--max-num-batched-tokens
> 8192`, and MTP speculative decoding for models that ship the head. The
> remaining knobs are `NVLLM_LOAD_FORMAT` / `NVLLM_MAX_BATCHED_TOKENS` /
> `NVLLM_SPECULATIVE` / `NVLLM_SPEC_TOKENS`. The hand-tuned example is still
> the way to run a *dedicated-box* tuning session (higher `gpu-memory-
> utilization`, tool-call parsers, long context): `NVLLM_WORKER_EXTRA_ARGS`
> passes raw flags to every `vllm serve` — a verified setup for running
> coding agents (e.g. Claude Code pointed at the service) on a Qwen3-class
> NVFP4 model, on a dedicated box:
>
> ```bash
> NVLLM_GPU_MEMORY_UTILIZATION=0.85 \
> NVLLM_WORKER_EXTRA_ARGS="--max-model-len 262144 --enable-chunked-prefill \
>   --async-scheduling --load-format fastsafetensors --enable-auto-tool-choice \
>   --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
>   --speculative-config.method mtp --speculative-config.num_speculative_tokens 3" \
> nvllm serve
> ```
>
> Notes: MTP speculative decoding needs a model that ships MTP heads (Qwen3.8
> does — drop `--speculative-config.*` for models that don't); the tool-call
> flags must match the model family (Claude Code always sends
> `tools` + `tool_choice: "auto"`, so workers need `--enable-auto-tool-choice`
> plus a parser — `hermes` works across families). For the **systemd service**,
> put the same env vars in a drop-in: `systemctl --user edit nvllm` →
> `[Service] Environment=…`, then `systemctl --user restart nvllm`.

## Multi-model concurrency

By default only **one** non-judge model is resident at a time (`--max-models 1`)
— safe on the Spark's shared 128G. Raise it to keep several models warm:

```bash
# keep two 8B-class models resident at once
NVLLM_MAX_MODELS=2 NVLLM_GPU_MEMORY_UTILIZATION=0.35 .venv/bin/python -m nvllm_service
```

- **Residency is concurrent, loading is serial.** Already-loaded models serve
  requests in parallel, but only one model loads at a time (two simultaneous
  `vllm serve` loads — each JIT-compiling kernels — can OOM the shared memory).
  A request for a not-yet-loaded model waits its turn.
- **Eviction is LRU, expired-first.** When a new model would exceed
  `--max-models`, the manager evicts expired residents first, then the
  least-recently-used. The judge is never evicted.
- **`keep-alive` now really unloads.** Idle workers past their keep-alive are
  reaped by the monitor; a worker mid-request is never killed.
- **Memory math (DGX Spark, 128G):** `gpu-memory-utilization` is per-worker, as
  a fraction of *total* device memory. So `N` workers × `U` must fit: at the
  default `U=0.5`, two workers already claim the whole 128G. For `N` models use
  roughly `U ≈ headroom / N` (e.g. `N=2 → U≈0.35`).

## Security

The service exposes model inference over HTTP and has **no built-in
authentication**. By default it binds `0.0.0.0` (all interfaces) on port `8004`,
so on a multi-host machine anyone on the network can use your GPUs.

- Keep it on a trusted network, or bind a specific interface:
  `--host 127.0.0.1` (local only) or `--host 192.168.1.10`.
- If you must expose it, put it behind a reverse proxy / VPN / firewall and add
  your own auth there. This service does not verify callers.
- Browser (cross-origin) access is allowed by design — `Access-Control-Allow-Origin: *`
  is sent on every response so web clients and the `index.html` demo panel work
  from any origin. Same trust posture as the open bind; don't expose it
  unauthenticated to the internet.

Workers (the `vllm serve` subprocesses) always bind `127.0.0.1` regardless of
`--host`, so only this service is directly reachable.

## Endpoints

| Method | Path | API |
|---|---|---|
| GET | `/healthz`, `/api/version` | meta |
| GET | `/api/logs` | observability — list log files (`?name=<f>&lines=N` returns the tail of one) |
| GET | `/api/doctor` | observability — environment + service health snapshot (`nvllm doctor`) |
| GET | `/api/tags` | Ollama — list models |
| GET | `/api/ps` | Ollama — loaded models |
| POST | `/api/show` | Ollama — model info |
| POST | `/api/create` | Ollama — create a virtual model (base + system + params, metadata only) |
| POST | `/api/rm` | Ollama — remove a virtual model (real models: 404 + guidance) |
| POST | `/api/unload` | Ollama — unload a loaded model (`nvllm unload`) |
| POST | `/api/chat`, `/api/generate` | Ollama — inference (stream + non-stream) |
| POST | `/api/embed`, `/api/embeddings` | Ollama — embeddings |
| GET | `/api/router` | routing status: `enabled` (live) + `configured` (persisted) + judge + candidates + the `decision_models` in cache |
| POST | `/api/router` | activate (`on`) / deactivate (`off`) the Router — persists to `state_dir()/router.json` |
| POST | `/api/router/recommend` | have an already-loaded model read the decision models' metadata and recommend a judge |
| POST | `/api/route` | dry-run: run only the judge, return the choice + distribution (`nvllm route`) |
| GET | `/v1/models` | OpenAI — list models |
| POST | `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings` | OpenAI — inference |
| POST | `/v1/messages` | Anthropic Messages API — for Claude Code & other Anthropic clients (streaming SSE included) |
| POST/GET | `/v1/aliases` | model-name aliases (client-accepted name → real model), used by Claude Code |

## Tests

```bash
pip install -e ".[dev]"
python -m pytest -q
```

The suite (311 tests) uses a fake HF hub cache, a stub OpenAI-compatible worker
(including a logprobs-returning stub for the Router) and a fake `hf` / `pip`
subprocess pair, so it runs without a GPU or a real vLLM install — it also runs
in CI.

## What NvLLM is, borrows, and pulls

**Identity.** NvLLM is an **Ollama-style, resident inference backend for models in
your local HuggingFace cache**, driven by **vLLM**. It benchmarks Ollama's API and
feel (subcommand CLI, `/api/*`, `run`/`repl`, `ps`/`stop`, `create`) and adds its
own traits: models are **discovered from the local HF cache, never downloaded**,
and it is tuned to get full speed from **NVFP4-quantized models on DGX Spark (GB10)**
unified memory (default port **8004**).

**This repository contains only NvLLM's own code.** It does **not** include the
upstream vLLM engine, the reference Ollama, or any other referenced project's
source. (The sibling `ollama/` and `vllm/` checkouts, if present, are local
references and are not part of this repo.)

**What it borrows**
- **Ollama** — the CLI shape, `/api/*` endpoints, and the "resident runner" UX.
  NvLLM speaks those protocols so Ollama-style clients work unchanged.
- **vLLM** — the inference engine. NvLLM **launches `vllm serve` as a subprocess**
  and talks to it over HTTP; it does **not** bundle or `import` vLLM's code. They
  are independent programs (analogous to Ollama ↔ llama.cpp). vLLM is a *runtime
  prerequisite*, not a code dependency of this repo.

**What it pulls at install / runtime** (none of it is in this repo):
- **Install:** only the pure service (fastapi / uvicorn / httpx / pydantic /
  pyyaml) into an **isolated venv at `~/.nvllm/venv`** — so it does **not**
  interfere with any Python you deploy yourself (0.11.0: no engine pin at all).
- **After start (components):** **hf-cli** (the HF CLI), **vllm** (the inference
  engine — its matching torch/CUDA wheels arrive with it, several GB, one-time)
  and **vllm-omni** (optional) — pulled into the *same* isolated venv via
  `nvllm components install <name>` (TUI/WebUI「组件」 do the same).
- **Runtime:** your **HuggingFace model cache** — NvLLM's own `$NVLLM_HOME/hub`
  (you supply the weights with `nvllm pull`; NvLLM drives `hf download` as a
  subprocess) and, for the optional `transformers` judge backend,
  `transformers` + `torch`.
- **Runtime:** your **HuggingFace model cache** (you supply the weights with e.g.
  `hf download <org>/<name>`; NvLLM never downloads them) and, for the optional
  `transformers` judge backend, `transformers` + `torch`.

**What it builds (original):** HF-cache model discovery & capability detection;
the resident worker supervisor (spawn / health / LRU-evict / in-flight protection);
the Ollama + OpenAI + Anthropic tri-protocol proxy with streaming translation;
the **opt-in decision-model Router** (System One judge, logprob / one-forward
readout, `nvllm router on` activation + `AutoRouter` option + local-model
recommendation, `nvllm route` dry-run); the **components** (hf-cli / vllm /
vllm-omni pulled into NvLLM's own isolated venv, 0.11.0); and
metadata-only virtual models.

## Licensing

nvllm is licensed under the **MIT License** (see [LICENSE](LICENSE)).

The decision models used as Router judges are third-party checkpoints with their
own licenses — e.g. `Intern-Decision` / `SII-Decision` (Apache-2.0),
`StartLux-Decision` (CC-BY-NC-4.0, non-commercial). They are **not** part of this
repo and are governed by their own terms; choose a judge whose license fits your
use.

## Milestones

- **M1** — catalog discovery + metadata API + worker process management. ✅
- **M2** — inference proxy (Ollama + OpenAI, streaming). ✅
- **M3** — Router / auto-routing (`--router-judge` + `model: "auto"`). ✅
- **M4** — end-to-end NVFP4 smoke test on DGX Spark (GB10): `Llama-3.1-8B-Instruct-NVFP4`
  served over both `/api/chat` (Ollama) and `/v1/chat/completions` (OpenAI). ✅
- **M5** — multi-model concurrency: `--max-models` (co-located non-judge models,
  LRU/expired-first eviction), `keep-alive` expiry reaping, and in-flight protection
  so a request is never cut off. ✅
- **M6** — Router hardening (judge-residency fix, `--router-candidates` whitelist,
  short-name parsing) plus NVFP4 throughput/latency benchmark and a real-judge
  Router smoke test on DGX Spark (see [`bench/REPORT.md`](bench/REPORT.md)). ✅
- **M7** — deep code review (streaming in-flight protection fix, dead-config and
  version cleanup) and open-source packaging (LICENSE, security notes, docs). ✅
- **M8** — one-click packaging (`scripts/install.sh` / `update.sh` / `uninstall.sh`
  into `~/.nvllm/`, pinned vLLM baseline, optional systemd user service,
  `--version` + vLLM preflight) and open-source close-out (Apache-2.0, CI). ✅
- **M9** — Ollama-style CLI (`nvllm` subcommands: serve / list / run / ps / stop /
  show / version, one-shot + interactive REPL, `POST /api/unload`) while keeping
  NvLLM's traits (HF-cache model discovery, no model download — `pull`/`rm`/…
  print guidance instead). ✅
- **M10** — local agents (`nvllm launch claude/codex/qwen/gemini/opencode/aider`
  wired to the local service) + Anthropic Messages API at `/v1/messages`
  (streaming SSE, tools, system) + CLI unification (single `nvllm` entry; the
  `nvllm-serve` dual-entry is retired in 0.3.0 — a deliberate breaking change). ✅
- **M11 (0.4.0)** — purification pass: `nvllm create` virtual models
  (base + system + params, worker-shared, per-request injection) with a real
  `nvllm rm` for them; vision (`--image`) + tool-calls (`--tools` / REPL
  `/tools`, `⚙ tool:` display) in the CLI; `launch claude` solved (Claude Code
  gates `ANTHROPIC_MODEL` client-side but accepts any name in `settings.json`
  → `CLAUDE_CONFIG_DIR`); self-contained release (`build-release.sh` tarball
  with bundled python+vLLM, `bootstrap.sh` one-line install). ✅
- **M12 (0.4.0 close-out)** — deep review & optimization: 6 correctness fixes +
  4 structural unifications (143 tests). ✅
- **M13 (0.5.0)** — the Router judge becomes a **decision model (System One)**:
  candidates are scored as options and the choice is read from the judge's
  probability distribution over the option letters (default **vLLM + logprob**
  backend, or in-process **transformers** one-forward readout); graceful
  fallback chain (logprob → letter/text → largest); `nvllm route` dry-run +
  `/api/route` exposing the distribution; deep review pass; **license moved
  Apache-2.0 → MIT**; README documents what NvLLM is / borrows / original / pulls.
  Validated end-to-end on DGX Spark against real 0.8B & 4B decision models. ✅
- **M14 (0.6.0)** — routing becomes an **opt-in, activatable capability**:
  `nvllm router on` scans the model cache for **System One decision models**
  (a decision-marker file like `decision_config.json`/`model_router.yaml`, or a
  `decision` name — generic, never hardcoded to local models),
  lets you pick the judge, and — optionally — has an **already-loaded local
  model read their metadata and recommend one**; the choice is **persisted**
  (`state_dir()/router.json`) and, on the next `nvllm serve`, the judge runs
  **resident** and a new **`AutoRouter`** model option appears (`nvllm list`,
  `/api/tags`, `/v1/models`) that routes each request through the resident
  judge; `nvllm router off` / `nvllm router status` deactivate and inspect;
  `POST /api/router` + `POST /api/router/recommend` endpoints. The 0.5.0
  explicit-flag path (`--router-judge`) and hidden `model: "auto"` alias remain
  (flag wins over persisted activation). Packaging switches to **Ollama-style**:
  the Release tarball is a small source bundle (a few MB, single GitHub asset)
  and `install.sh` pulls the vLLM engine via `pip` at install time — replacing
  the 0.4.0 bundled-venv tarball that had to be split into 2 GB parts. ✅
- **M15 (0.7.0)** — **observability for real-world use**: per-request logging
  (requested → resolved model, status, latency; 4xx/5xx at warning/error), a
  rotating `service.log` alongside the per-model worker logs, `GET /api/logs`
  (list + tail, strict path-traversal guard) and `GET /api/doctor`
  (GPU / models / workers / router / limits / paths, `nvidia-smi`-permissive so
  unified-memory SoCs like the GB10 don't sink the report), plus the CLI
  `nvllm logs` (list / tail / `-f` follow) and `nvllm doctor` one-glance health
  check. +19 tests → **205 tests green**. ✅
- **M16 (0.8.0)** — **the resident service is the default** (born of real-use
  friction: after a one-line install the service was missing and there was no
  CLI way to fix it): plain `curl|bash` / `install.sh` install *and enable* the
  systemd user service by default (`--no-service` opts out, containers/CI;
  `--with-service` kept as a back-compat no-op); new `nvllm daemon install|
  status|start|stop|restart|uninstall` (local command; the unit template has
  one source of truth in `daemon.py`, which `install.sh` delegates to; no
  systemd → warning, not failure); `install.json` records the real service
  outcome; unknown commands get a did-you-mean hint (`nvllm sever` → `serve`).
  +14 tests → **219 tests green**. ✅
- **M17 (0.8.1)** — hotfix: restore `nvllm --version` — the 0.8.0 did-you-mean
  hint ran before argparse and rejected the `--version` flag (rc 2), which is
  exactly what `install.sh`'s install-time smoke test runs, so 0.8.0 installs
  aborted before the symlink / service / `install.json` were written.
  `--version` / `-V` are now answered at the CLI top level, like `--help`.
  +2 tests → **221 green**. ✅
- **M18 (0.8.2)** — **fast, actionable feedback when a model load fails**
  (driven by the 2026-11-06 real-use incident: a 128B load OOM'd — *No
  available memory for the cache blocks* — the parent `vllm serve` hung in
  teardown, and the triggering request sat until the 30-min `load_timeout`
  before 502-ing with only "see \<log_path\>"): the readiness wait now scans
  the worker log for fatal startup signatures and fails within ~1.5 s even
  while the parent process lives; every load-failure error (incl. the API 502)
  carries the worker log tail so the *reason* is visible without hunting the
  log; worker logs are fresh per load (a retry never inherits a stale failure).
  Also: `nvllm launch claude` strips an ambient `ANTHROPIC_MODEL` from the
  child env — the model name travels via settings.json only (a leaked ambient
  value would die on the native whitelist gate or silently override the
  settings.json model — the dogfood setup where this session itself runs
  through NvLLM exposed it). +2 tests → **223 green**. ✅
- **M19 (0.9.0)** — **on-demand WebUI + real model downloads**:
  `nvllm webui start|stop|restart|status` runs the single-file control panel
  (dashboard / models / pull / mirror settings / live progress) as its own
  process (default :8024) — nothing is started, and nothing is consumed, while
  it is stopped. `nvllm pull <org>/<name>[:tag]` (Ollama-style; `--mirror URL`
  / `--direct`) downloads from HuggingFace via the new `hf.py` engine into the
  hub cache the service already serves from; mirror auto-selection probes
  official-then-mirrors, caches the choice 10 min, and never touches
  `HF_ENDPOINT` (one shared `hf.json` — the WebUI's mirror tab edits the same
  file). Downloads run in the resident service's job store (one at a time,
  409 on a concurrent pull), so a pull survives the WebUI stopping and the
  CLI exiting; finished pulls re-scan the catalog in place, so the model
  appears in `nvllm list` without a restart. +56 tests (27 test_hf + 25
  test_webui + 5 CLI pull, minus the old pull-refusal test) →
  **279 green**. ✅
- **M20 (0.10.0)** — **two equal control surfaces + a real service lifecycle +
  the vLLM engine inside NvLLM's sandbox**: `nvllm tui` (terminal) and
  `nvllm webui` (browser, now served by the resident service **on its own
  port 8004** — the separate :8024 WebUI process is gone) offer the same
  features, with no hierarchy between them; the resident-service verbs
  `nvllm start|stop|restart|status` (start = enable + start → autostart at
  boot + auto-restart; stop = disable + stop → cancels both; restart = restart
  only → autostart untouched), with `install.sh` now installing the unit
  without starting it (`Restart=always` in the unit) and model unloading
  moved to `nvllm unload`; the new `engine.py` pulls the **vLLM project
  files** into NvLLM's own environment (`$NVLLM_HOME/engine` + a private venv)
  and can install them there (`pip install -e`), so the engine never touches
  the system Python — reachable from the TUI, the WebUI (`引擎` tab) and the
  CLI (`nvllm engine status|pull`). +30 tests → **309 green**. ✅
- **M21 (0.11.0)** — **purification: NvLLM becomes a *pure model service***:
  the install ships only the service (no vLLM, no huggingface_hub — the
  `--vllm-version` pin is gone from install.sh / update.sh); after
  `nvllm start` the user pulls **hf-cli / vllm / vllm-omni** (latest stable
  on PyPI, disk-cached, pre-releases filtered) into NvLLM's own isolated venv
  from the TUI「组件」, the WebUI「组件」 tab, or `nvllm components install`;
  NvLLM drives the `hf` CLI as a subprocess for pulls (the mirror travels in
  the child env's `HF_ENDPOINT` only) and spawns `vllm serve` (or the
  omni CLI) per loaded model; the model cache moves to NvLLM's own
  `$NVLLM_HOME/hub` (install.sh migrates existing `models--*` once); the
  service starts with no engine (preflight = a warning with guidance, not an
  exit); `nvllm launch` removed (agent CLIs point at `/v1` +
  `/v1/messages` directly); the WebUI gains a 「日志」 tab (TUI parity) and
  its 引擎 tab becomes 「组件」; launch.py / engine.py removed, components.py +
  test_components.py added, test_hf reworked to the subprocess model →
  **311 green**. ✅
