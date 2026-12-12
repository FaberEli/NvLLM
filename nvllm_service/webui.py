"""The NvLLM WebUI — the browser control surface.

Since 0.10.0 the WebUI is served by the **resident service itself**, on the
service's own port (8004 by default): `GET /` returns the page, and the page
talks to the same-origin `/api/*` endpoints. One process, two control
surfaces:

* `nvllm tui`   — the terminal interface (nvllm_service/tui.py)
* `nvllm webui` — this page, in the browser

They are **equal**: same features (dashboard / models / pull / mirror / engine
/ logs), only the interaction differs. The WebUI is not a privileged surface.

The page itself is a single file (webui.html — zero external assets, works
offline); `page_html()` reads it, `cmd_webui()` is the CLI entry that
prints (and optionally opens) the URL.
"""
from __future__ import annotations

import sys
import urllib.error
import urllib.request
from pathlib import Path

PAGE_FILE = Path(__file__).with_name("webui.html")

WEBUI_HELP = """\
nvllm webui — the browser control surface (served by the resident service)

  nvllm webui             print the WebUI URL
  nvllm webui --open      open it in the default browser
  nvllm webui --port P    the port to point at (default: the service's port)

The WebUI lives on the resident service's port (8004 by default) — start the
service first with `nvllm start`. It mirrors the TUI (`nvllm tui`): dashboard,
models, model pull, mirror settings, the vLLM engine and the logs.
"""


def page_html() -> str | None:
    """The WebUI page (None when the file is missing — never raises)."""
    try:
        return PAGE_FILE.read_text(encoding="utf-8")
    except OSError:
        return None


def service_port() -> int:
    """The service's port (install.json → $NVLLM_PORT → 8004)."""
    from . import daemon

    return daemon.service_port()


def webui_url(port: int | None = None) -> str:
    """The URL of the WebUI."""
    return f"http://127.0.0.1:{port or service_port()}/"


def is_up(port: int | None = None, timeout: float = 2.0) -> bool:
    """Is the service answering? (read-only probe of /healthz)"""
    url = f"http://127.0.0.1:{port or service_port()}/healthz"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return 200 <= r.status < 300
    except (urllib.error.URLError, OSError, ValueError):
        return False


def cmd_webui(argv: list[str] | None = None) -> int:
    """`nvllm webui [--open] [--port P]` — print (and open) the WebUI URL."""
    argv = list(argv or [])
    if argv and argv[0] in ("-h", "--help", "help"):
        print(WEBUI_HELP)
        return 0
    port: int | None = None
    open_browser = False
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--open":
            open_browser = True
        elif a == "--port" and i + 1 < len(argv):
            try:
                port = int(argv[i + 1])
            except ValueError:
                print(f"nvllm: --port needs a number (got '{argv[i + 1]}')", file=sys.stderr)
                return 2
            del argv[i:i + 2]
            continue
        elif a.startswith("--port="):
            try:
                port = int(a.split("=", 1)[1])
            except ValueError:
                print(f"nvllm: --port needs a number (got '{a}')", file=sys.stderr)
                return 2
        else:
            print(f"nvllm: unknown webui option '{a}'", file=sys.stderr)
            print(WEBUI_HELP, file=sys.stderr)
            return 2
        i += 1

    url = webui_url(port)
    print(f"nvllm WebUI: {url}")
    if is_up(port):
        print("  服务已就绪 — 浏览器打开上面的地址即可。")
    else:
        print("  服务未运行 — 先启动:  nvllm start")
        if not open_browser:
            print("  （终端界面:  nvllm tui）")
            return 1
    if open_browser:
        import webbrowser

        try:
            webbrowser.open(url)
            print("  已在默认浏览器中打开。")
        except Exception as e:  # pragma: no cover - depends on the desktop
            print(f"  无法自动打开浏览器: {e}", file=sys.stderr)
            return 1
    return 0
