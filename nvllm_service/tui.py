"""The NvLLM TUI — the terminal control interface.

The browser WebUI (nvllm_service/webui.html) and this TUI are **equal**
control surfaces: the same features (dashboard, models, model pull, mirror
settings, the components (HF CLI / vLLM / vLLM-Omni), the logs, the
resident service), only the
interaction differs — terminal vs browser. Neither is privileged.

The TUI talks to the running resident service over HTTP (like every other
client command) and additionally drives the local systemd user service (via
nvllm_service.daemon) from the 服务 screen.

Entry point:

    tui.run_tui(url, in_fn=input, out_fn=print, poll_interval=1.0) -> int

The HTTP access goes through two module-level seams (_get_json /
_post_json) so the test suite never needs a live server.
"""
from __future__ import annotations

import json
from typing import Any, Callable

BANNER = "NvLLM TUI — 终端控制界面"

MENU = """\
  1) 概览        服务 / 模型 / GPU 快照
  2) 模型        列表 · 详情 · 卸载
  3) 下载模型    从 HuggingFace 拉取（自动选镜像）
  4) 镜像站      自动 / 指定 / 直连 · 探测
  5) 组件        HF CLI / vLLM / vLLM-Omni 装入隔离环境
  6) 日志        列出 · 尾部
  7) 服务        常驻服务 start / stop / restart / status
  0) 退出"""

PROMPT = "选择 [0-7]: "


# ---- HTTP seams -----------------------------------------------------------------


def _get_json(url: str, path: str, timeout: float = 10.0) -> Any:
    """GET a JSON document (the seam the tests monkeypatch)."""
    import httpx

    r = httpx.get(url.rstrip("/") + path, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _post_json(url: str, path: str, body: dict | None = None, timeout: float = 30.0) -> Any:
    """POST JSON (the seam the tests monkeypatch)."""
    import httpx

    r = httpx.post(url.rstrip("/") + path, json=body or {}, timeout=timeout)
    r.raise_for_status()
    return r.json()


# ---- helpers --------------------------------------------------------------------


def render_menu() -> str:
    """The menu block (pure — asserted by the tests)."""
    return MENU


def _fmt_size(n: Any) -> str:
    try:
        n = float(n)
    except (TypeError, ValueError):
        return "—"
    for unit in ("B", "KiB", "MiB", "GiB"):
        if n < 1024 or unit == "GiB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1024
    return "—"


def _val(obj: dict, *names: str, default: Any = "—") -> Any:
    """First present key of `names` (payloads differ slightly between APIs)."""
    for n in names:
        if isinstance(obj, dict) and obj.get(n) not in (None, ""):
            return obj[n]
    return default


class Tui:
    """The interactive terminal UI."""

    def __init__(self, url: str, in_fn: Callable[[str], str] = input,
                 out_fn: Callable[[str], None] = print,
                 poll_interval: float = 1.0) -> None:
        self.url = url.rstrip("/")
        self.in_fn = in_fn
        self.out_fn = out_fn
        self.poll_interval = poll_interval

    # -- io ------------------------------------------------------------------
    def say(self, line: str = "") -> None:
        self.out_fn(line)

    def ask(self, prompt: str) -> str:
        try:
            return self.in_fn(prompt)
        except EOFError:
            raise KeyboardInterrupt from None

    # -- api -----------------------------------------------------------------
    def get(self, path: str) -> Any:
        return _get_json(self.url, path)

    def post(self, path: str, body: dict | None = None) -> Any:
        return _post_json(self.url, path, body)

    # -- screens -------------------------------------------------------------
    def screen_overview(self) -> None:
        d = self.get("/api/doctor")
        models = d.get("models") or {}
        gpu = d.get("gpu") or {}
        settings = d.get("settings") or {}
        workers = d.get("workers") or []
        ready = [w for w in workers if w.get("state") == "ready"]
        self.say("── 概览 " + "─" * 50)
        self.say(f"  版本        {d.get('version') or '—'}")
        self.say(f"  服务端口    {settings.get('port', '—')}")
        self.say(f"  模型        {models.get('total', 0)} 个（可服务 {models.get('supported', 0)}"
                 f" · 决策模型 {models.get('decision', 0)} · NVFP4 {models.get('nvfp4', 0)}"
                 f" · MTP {models.get('mtp', 0)}）")
        self.say(f"  已加载      {len(ready)} 个 worker")
        self.say(f"  GPU         {gpu.get('name') or '未知'}")
        self.say(f"  缓存目录    {settings.get('hub_root', '—')}")
        self.say(f"  日志目录    {settings.get('logs_dir', '—')}")
        try:
            jobs = (self.get("/api/hf/jobs") or {}).get("jobs") or []
        except Exception:
            jobs = []
        running = [j for j in jobs if j.get("status") == "running"]
        if running:
            self.say("  下载任务:")
            for j in running:
                self.say(f"    {j.get('repo')}:{j.get('revision')} · {j.get('status')}"
                         f" · {j.get('files_done')}/{j.get('files_total')} 文件")

    def screen_models(self) -> None:
        d = self.get("/api/tags")
        models = d.get("models") or []
        if not models:
            self.say("  （缓存里没有模型）")
            return
        self.say("── 模型 " + "─" * 52)
        for i, m in enumerate(models, 1):
            self.say(f"  {i:2d}. {m.get('name')}  {_fmt_size(m.get('size'))}")
        ans = self.ask("模型序号（回车返回）: ").strip()
        if not ans.isdigit() or not (1 <= int(ans) <= len(models)):
            return
        m = models[int(ans) - 1]
        name = m.get("name")
        while True:
            self.say(f"  {name}")
            self.say("  1) 详情  2) 卸载  0) 返回")
            c = self.ask("选择 [0-2]: ").strip()
            if c == "1":
                try:
                    info = self.post("/api/show", {"model": name})
                except Exception as e:
                    self.say(f"  详情失败: {e}")
                    continue
                det = info.get("model_info") or {}
                self.say(f"    家族       {_val(det, 'general.architecture', 'family')}")
                caps = info.get("capabilities")
                self.say(f"    能力       {', '.join(caps) if isinstance(caps, list) else (caps or '—')}")
                self.say(f"    参数量     {_val(det, 'general.parameter_count', 'parameter_size')}")
                self.say(f"    量化       {_val(det, 'general.quantization_level', 'quantization')}")
            elif c == "2":
                try:
                    self.post("/api/unload", {"model": name})
                    self.say(f"已卸载 {name}")
                except Exception as e:
                    self.say(f"  卸载失败: {e}")
                return
            else:
                return

    def screen_pull(self) -> None:
        model = self.ask("模型 (org/name[:tag]): ").strip()
        if not model:
            return
        try:
            job = self.post("/api/hf/pull", {"model": model})
        except Exception as e:
            self.say(f"拉取失败: {e}")
            return
        job_id = str(job.get("id"))
        repo = job.get("repo") or model
        self.say(f"  {repo}:{job.get('revision') or 'main'}  (via {job.get('endpoint')}, {job.get('source')})")
        last = ""
        while True:
            try:
                data = self.get(f"/api/hf/jobs/{job_id}")
            except Exception as e:
                self.say(f"  查询失败: {e}")
                return
            status = data.get("status")
            fdone = int(data.get("files_done") or 0)
            ftotal = int(data.get("files_total") or 0)
            key = f"{fdone}/{ftotal}:{status}"
            if key != last:
                self.say(f"  下载中 {fdone}/{ftotal} 文件 · {status}")
                last = key
            if status == "done":
                self.say(f"完成: {repo}:{data.get('revision') or 'main'}")
                return
            if status == "error":
                self.say(f"失败: {data.get('error')}")
                return
            self._sleep(self.poll_interval)

    def screen_mirror(self) -> None:
        cfg = self.get("/api/hf/config")
        mirrors = list(cfg.get("mirrors") or [])
        while True:
            self.say("── 镜像站 " + "─" * 50)
            self.say(f"  当前模式: {cfg.get('mirror') or 'auto'}")
            for i, m in enumerate(mirrors, 1):
                self.say(f"  {i:2d}. {m}")
            if not mirrors:
                self.say("  （没有配置镜像）")
            self.say("  1) 设为自动  2) 设为直连  3) 添加镜像  4) 删除镜像  5) 探测连通性  0) 返回")
            c = self.ask("选择 [0-5]: ").strip()
            if c == "1":
                cfg = self._save_mirror(cfg, "auto", mirrors)
            elif c == "2":
                cfg = self._save_mirror(cfg, "direct", mirrors)
            elif c == "3":
                url = self.ask("镜像地址（http/https 开头）: ").strip()
                if url.startswith(("http://", "https://")) and url not in mirrors:
                    mirrors.append(url)
                    cfg = self._save_mirror(cfg, cfg.get("mirror") or "auto", mirrors)
                elif url:
                    self.say("  无效的镜像地址")
            elif c == "4":
                if not mirrors:
                    self.say("  没有可删除的镜像")
                    continue
                n = self.ask("序号: ").strip()
                if n.isdigit() and 1 <= int(n) <= len(mirrors):
                    mirrors.pop(int(n) - 1)
                    cfg = self._save_mirror(cfg, cfg.get("mirror") or "auto", mirrors)
            elif c == "5":
                urls = ["https://huggingface.co"] + mirrors
                try:
                    r = self.post("/api/hf/probe", {"endpoints": urls})
                except Exception as e:
                    self.say(f"  探测失败: {e}")
                    continue
                for res in (r.get("results") or []):
                    self.say(f"    {res.get('endpoint')}  "
                             + (f"{res.get('latency_ms', 0):.0f} ms ✓" if res.get("ok") else "不可达 ✕"))
            else:
                return

    def _save_mirror(self, cfg: dict, mode: str, mirrors: list) -> dict:
        try:
            saved = self.post("/api/hf/config", {"mirror": mode, "mirrors": mirrors})
        except Exception as e:
            self.say(f"  保存失败: {e}")
            return cfg
        self.say(f"  已保存：{saved.get('mirror')}  镜像 {len(saved.get('mirrors') or [])} 个")
        return saved

    def screen_components(self) -> None:
        """The 组件 screen (0.11.0): what NvLLM has pulled into its own
        isolated venv — hf-cli / vllm / vllm-omni — and the install action
        (the engine and the download tool are NOT bundled with NvLLM)."""
        st = self.get("/api/components") or {}
        comps = st.get("components") or {}
        self.say("── 组件 " + "─" * 52)
        self.say(f"  隔离 venv    {st.get('venv') or '—'}")
        keys = [k for k in ("hf-cli", "vllm", "vllm-omni") if k in comps]
        for k in keys:
            spec = comps[k] or {}
            ver = spec.get("version")
            if ver:
                state = f"已安装 {ver}" + (f"（最新稳定 {spec.get('latest')}）"
                                           if spec.get("latest") and spec["latest"] != ver
                                           else "（已是最新）")
            else:
                state = f"未安装（最新稳定 {spec.get('latest') or '未知'}）"
            self.say(f"  {k:<11} {state}")
            self.say(f"            {spec.get('desc') or ''}")
        self.say("  选序号安装/升级到最新稳定版 · 0) 返回")
        ans = self.ask("选择 [0-%d]: " % len(keys)).strip()
        if not ans.isdigit() or not (1 <= int(ans) <= len(keys)):
            return
        key = keys[int(ans) - 1]
        try:
            job = self.post("/api/components/install", {"component": key})
        except Exception as e:
            self.say(f"  安装失败: {e}")
            return
        job_id = str(job.get("id"))
        last = ""
        while True:
            try:
                data = self.get(f"/api/components/jobs/{job_id}")
            except Exception as e:
                self.say(f"  查询失败: {e}")
                return
            status = data.get("status")
            poll = f"{data.get('phase')}:{data.get('progress')}"
            if poll != last:
                self.say(f"  {data.get('phase')} · {data.get('progress')}")
                last = poll
            if status == "done":
                self.say(f"{key} 已就绪 — 已装入 NvLLM 的隔离环境")
                return
            if status == "failed":
                self.say(f"失败: {data.get('error')}")
                return
            self._sleep(self.poll_interval)



    def screen_logs(self) -> None:
        d = self.get("/api/logs")
        files = d.get("files") or []
        if not files:
            self.say("  （没有日志文件）")
            return
        self.say("── 日志 " + "─" * 52)
        for i, f in enumerate(files, 1):
            self.say(f"  {i:2d}. {f.get('name')}  {_fmt_size(f.get('bytes'))}")
        ans = self.ask("日志序号（回车返回）: ").strip()
        if not ans.isdigit() or not (1 <= int(ans) <= len(files)):
            return
        name = files[int(ans) - 1].get("name")
        try:
            tail = self.get(f"/api/logs?name={name}&lines=20")
        except Exception as e:
            self.say(f"  读取失败: {e}")
            return
        for line in tail.get("lines") or []:
            self.say(f"  {line}")

    def screen_service(self) -> None:
        from . import daemon

        while True:
            d = daemon.service_status_data()
            self.say("── 服务 " + "─" * 52)
            self.say(f"  安装    {'是' if d.get('installed') else '否'}   ({d.get('unit')})")
            self.say(f"  开机自启 {'是' if d.get('enabled') else '否'}")
            self.say(f"  运行中  {'是' if d.get('active') else '否'}   ({d.get('url')})")
            self.say("  1) 启动 nvllm start  2) 停止 nvllm stop  3) 重启 nvllm restart  0) 返回")
            c = self.ask("选择 [0-3]: ").strip()
            if c == "1":
                daemon.service_start()
            elif c == "2":
                daemon.service_stop()
            elif c == "3":
                daemon.service_restart()
                self.say("  （服务已重启，界面会在几秒后恢复连接）")
            else:
                return

    # -- loop ----------------------------------------------------------------
    def _sleep(self, seconds: float) -> None:
        import time

        time.sleep(seconds)

    def run(self) -> int:
        self.say(BANNER)
        try:
            self.get("/api/doctor")
        except Exception:
            self.say(f"无法连接服务 {self.url} — 请先运行: nvllm start")
            return 1
        while True:
            self.say("")
            self.say(render_menu())
            try:
                choice = self.ask(PROMPT).strip()
            except KeyboardInterrupt:
                self.say("")
                self.say("再见。")
                return 0
            try:
                if choice == "0" or choice.lower() == "q":
                    self.say("再见。")
                    return 0
                if choice == "1":
                    self.screen_overview()
                elif choice == "2":
                    self.screen_models()
                elif choice == "3":
                    self.screen_pull()
                elif choice == "4":
                    self.screen_mirror()
                elif choice == "5":
                    self.screen_components()
                elif choice == "6":
                    self.screen_logs()
                elif choice == "7":
                    self.screen_service()
                else:
                    self.say("无效选择")
            except KeyboardInterrupt:
                self.say("已离开（下载仍在服务中继续）")
            except Exception as e:
                self.say(f"出错了: {e}")


def run_tui(url: str, in_fn: Callable[[str], str] = input,
            out_fn: Callable[[str], None] = print,
            poll_interval: float = 1.0) -> int:
    """`nvllm tui` — the terminal control interface."""
    return Tui(url, in_fn=in_fn, out_fn=out_fn, poll_interval=poll_interval).run()
