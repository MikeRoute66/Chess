from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
import time
import webbrowser
from typing import Any
from urllib.parse import urlparse

from .chess_civ import serve_chess_civ_ui
from .webui import serve_web_ui


STATIC_DIR = Path(__file__).resolve().parent / "static"
LAUNCHER_DEFAULT_PORT = 7999


@dataclass
class LauncherTarget:
    key: str
    label: str
    description: str


TARGETS = {
    "chatgpt": LauncherTarget("chatgpt", "ChatGPT", "Open the board and apply copied ChatGPT moves from the clipboard."),
    "stockgpt": LauncherTarget("stockgpt", "StockGPT", "Choose a model and watch it play against Stockfish."),
    "ai-mania": LauncherTarget("ai-mania", "AI mania", "Watch ChatGPT play both sides from copied clipboard moves."),
    "chess-civ": LauncherTarget("chess-civ", "Alexandria", "Infinite-plane Alexandria with web controls and HydroChess/local engine support."),
}


class LauncherController:
    def __init__(self, launcher_host: str, launcher_port: int) -> None:
        self.launcher_host = launcher_host
        self.launcher_port = launcher_port
        self._lock = threading.Lock()
        self._active_launches: list[threading.Thread] = []

    def launch(self, mode: str, stockgpt_node_limit: int | None = None) -> dict[str, Any]:
        if mode not in TARGETS:
            raise ValueError(f"Unknown mode: {mode}")

        if mode == "chatgpt":
            host = "127.0.0.1"
            port = 8001
            url = f"http://{host}:{port}?opponent=chatgpt"

            def run() -> None:
                serve_web_ui(
                    host=host,
                    port=port,
                    color="white",
                    search_top_k=12,
                    search_ply=3,
                    engine_mode="depth",
                    engine_think_time=1.0,
                    parallel_root_workers=0,
                    open_browser=False,
                    enable_chatgpt_bridge=True,
                    initial_opponent_kind="chatgpt",
                )

        elif mode == "stockgpt":
            host = "127.0.0.1"
            port = 8002
            url = f"http://{host}:{port}?opponent=stockgpt"

            def run() -> None:
                serve_web_ui(
                    host=host,
                    port=port,
                    color="white",
                    search_top_k=12,
                    search_ply=3,
                    engine_mode="depth",
                    engine_think_time=1.0,
                    parallel_root_workers=0,
                    open_browser=False,
                    enable_chatgpt_bridge=True,
                    initial_opponent_kind="stockgpt",
                    initial_engine_node_limit=max(1, int(stockgpt_node_limit or 1000)),
                )

        elif mode == "ai-mania":
            host = "127.0.0.1"
            port = 8004
            url = f"http://{host}:{port}?opponent=ai-mania"

            def run() -> None:
                serve_web_ui(
                    host=host,
                    port=port,
                    color="white",
                    search_top_k=12,
                    search_ply=3,
                    engine_mode="depth",
                    engine_think_time=1.0,
                    parallel_root_workers=0,
                    open_browser=False,
                    enable_chatgpt_bridge=True,
                    initial_opponent_kind="ai-mania",
                )

        else:
            host = "127.0.0.1"
            port = 8003
            url = f"http://{host}:{port}"

            def run() -> None:
                serve_chess_civ_ui(host=host, port=port, open_browser=False)

        thread = threading.Thread(target=run, daemon=True)
        with self._lock:
            self._active_launches.append(thread)
        thread.start()
        self._wait_for_port(host, port)
        return {"url": url, "label": TARGETS[mode].label, "description": TARGETS[mode].description}

    def _wait_for_port(self, host: str, port: int, timeout_seconds: float = 10.0) -> None:
        deadline = time.monotonic() + timeout_seconds
        while time.monotonic() < deadline:
            try:
                with socket.create_connection((host, port), timeout=0.25):
                    return
            except OSError:
                time.sleep(0.05)
        raise TimeoutError(f"Timed out waiting for {host}:{port}")


class LauncherHandler(BaseHTTPRequestHandler):
    controller: LauncherController

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in {"/", "/launcher.html"}:
            self._serve_static("launcher.html", "text/html; charset=utf-8")
            return
        if parsed.path == "/launcher.css":
            self._serve_static("launcher.css", "text/css; charset=utf-8")
            return
        if parsed.path == "/launcher.js":
            self._serve_static("launcher.js", "application/javascript; charset=utf-8")
            return
        if parsed.path == "/mcp-setup.html":
            self._serve_static("mcp-setup.html", "text/html; charset=utf-8")
            return
        if parsed.path == "/mcp-setup.js":
            self._serve_static("mcp-setup.js", "application/javascript; charset=utf-8")
            return
        if parsed.path == "/api/options":
            self._send_json(
                {
                    "targets": [
                        {"key": item.key, "label": item.label, "description": item.description}
                        for item in TARGETS.values()
                    ]
                }
            )
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/start":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = self._read_json()
        try:
            mode = str(body.get("mode") or "chatgpt")
            stockgpt_node_limit = body.get("stockgpt_node_limit")
            if stockgpt_node_limit in ("", None):
                stockgpt_node_limit = None
            else:
                stockgpt_node_limit = int(stockgpt_node_limit)
            payload = self.controller.launch(mode, stockgpt_node_limit=stockgpt_node_limit)
            self._send_json(payload)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length else b"{}"
        return json.loads(raw.decode("utf-8"))

    def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _serve_static(self, filename: str, content_type: str) -> None:
        path = STATIC_DIR / filename
        if not path.exists():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def serve_launcher(host: str, port: int = LAUNCHER_DEFAULT_PORT, *, open_browser: bool = True) -> None:
    controller = LauncherController(host, port)
    handler = type("BoundLauncherHandler", (LauncherHandler,), {"controller": controller})
    server = ThreadingHTTPServer((host, port), handler)
    launcher_url = f"http://{host}:{port}"

    if open_browser:
        def open_page() -> None:
            try:
                webbrowser.open(launcher_url, new=1)
            except Exception:
                return

        threading.Thread(target=open_page, daemon=True).start()

    print(f"Launcher running at {launcher_url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
