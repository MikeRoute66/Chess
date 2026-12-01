from __future__ import annotations

import atexit
import json
from pathlib import Path
import socket
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

import chess


LLAMA_DIRECTORY = Path("C:/llama")
DEFAULT_MODEL = "SmolLM2-360M-Instruct-Q4_K_M.gguf"


class LocalLlamaPlayer:
    def __init__(self, directory: Path = LLAMA_DIRECTORY, *, model_name: str = DEFAULT_MODEL) -> None:
        self.directory = directory
        self.executable = directory / "llama-server.exe"
        self.model = directory / model_name
        self._http = build_opener(ProxyHandler({}))
        self._lock = threading.Lock()
        self._process: subprocess.Popen | None = None
        self._url = ""
        self._closed = False

    def available_models(self) -> list[str]:
        if not self.executable.is_file():
            return []
        models = [path.name for path in self.directory.glob("*.gguf") if path.is_file()]
        return sorted(models, key=lambda name: (name != DEFAULT_MODEL, name.casefold()))

    def available(self) -> bool:
        return self.executable.is_file() and self.model.is_file()

    def propose_move(self, board: chess.Board, *, retry: bool = False) -> str:
        color = "White" if board.turn == chess.WHITE else "Black"
        if retry:
            prompt = f"Play chess as {color}. Position: {board.fen()}\nGive a single SAN move, such as Nf6."
        else:
            prompt = f"Choose one chess move as {color}. Write only the move in SAN.\nPosition (FEN): {board.fen()}\n{color}'s move:"
        body = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 24,
            "temperature": 0.2 if retry else 0,
        }
        url = self._ready_url()
        request = Request(
            f"{url}/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with self._http.open(request, timeout=120) as response:
                result = json.load(response)
            move = result["choices"][0]["message"]["content"].strip()
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise RuntimeError(f"Local AI could not return a move: {exc}") from exc
        return move

    def _ready_url(self) -> str:
        with self._lock:
            if self._closed:
                raise RuntimeError("Local AI has been shut down.")
            if self._process is None or self._process.poll() is not None:
                if not self.available():
                    raise RuntimeError(
                        f"Local AI requires {self.executable.name} and {self.model.name} in {self.directory}."
                    )
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    port = listener.getsockname()[1]
                self._url = f"http://127.0.0.1:{port}"
                try:
                    self._process = subprocess.Popen(
                        [
                            str(self.executable), "--model", str(self.model),
                            "--host", "127.0.0.1", "--port", str(port),
                            "--ctx-size", "4096", "--parallel", "1",
                            "--offline", "--no-webui", "--no-slots",
                        ],
                        cwd=self.directory,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except OSError as exc:
                    raise RuntimeError(f"Could not start Local AI: {exc}") from exc
                atexit.unregister(self.close)
                atexit.register(self.close)
            process, url = self._process, self._url

        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if (code := process.poll()) is not None:
                raise RuntimeError(f"Local AI server exited while loading the model (code {code}).")
            try:
                with self._http.open(f"{url}/health", timeout=2) as response:
                    if response.status == 200:
                        return url
            except (URLError, TimeoutError):
                time.sleep(0.25)
        raise RuntimeError("Local AI timed out while loading the model.")

    def close(self) -> None:
        with self._lock:
            self._closed = True
            process, self._process = self._process, None
        atexit.unregister(self.close)
        if process is not None and process.poll() is None:
            process.terminate()
            process.wait(timeout=5)
