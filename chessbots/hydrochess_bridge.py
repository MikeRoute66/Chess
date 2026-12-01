from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import subprocess
from typing import TYPE_CHECKING, Callable, Iterable


if TYPE_CHECKING:
    from .chess_civ import CivGameState, CivSessionConfig


PROJECT_ROOT = Path(__file__).resolve().parent.parent
HYDRO_ROOT = PROJECT_ROOT / "vendor" / "hydrochess"
HYDRO_EXECUTABLE = "chess_civ_cli.exe" if os.name == "nt" else "chess_civ_cli"
HYDRO_BINARY = HYDRO_ROOT / "target" / "release" / HYDRO_EXECUTABLE
WORLD_LIMIT = 1_000_000_000_000_000


class HydroChessError(RuntimeError):
    pass


@dataclass(frozen=True)
class HydroChessResult:
    move_text: str
    eval_cp: int | None = None


class HydroChessBridge:
    def __init__(
        self, search_icn: Callable[[str, int, int | None], HydroChessResult] | None = None
    ) -> None:
        self._binary = HYDRO_BINARY
        self._search_icn = search_icn

    def best_move(
        self,
        state: CivGameState,
        config: CivSessionConfig,
        *,
        forbidden_root_moves: Iterable[str] | None = None,
    ) -> HydroChessResult:
        return self.analyze_state(state, config, forbidden_root_moves=forbidden_root_moves)

    def analyze_state(
        self,
        state: CivGameState,
        config: CivSessionConfig,
        *,
        depth_override: int | None = None,
        time_ms_override: int | None = None,
        forbidden_root_moves: Iterable[str] | None = None,
    ) -> HydroChessResult:
        forbidden = tuple(forbidden_root_moves or ())
        depth = None
        time_ms = 0
        if time_ms_override is not None:
            time_ms = max(1, time_ms_override)
        elif config.search_mode == "depth":
            depth = max(1, depth_override or config.search_depth)
        else:
            time_ms = max(1, int(config.engine_time_limit * 1000))
        icn = self.serialize_state(state)
        if self._search_icn is not None:
            if forbidden:
                raise HydroChessError("Browser HydroChess does not support forbidden root moves.")
            return self._search_icn(icn, time_ms, depth)

        binary = self._ensure_binary()
        command = [str(binary)]
        for move_text in forbidden:
            command.extend(["--forbid-root", move_text])
        if depth is None:
            command.extend(["--time-ms", str(time_ms)])
        else:
            command.extend(["--depth", str(depth)])

        try:
            completed = subprocess.run(
                command,
                input=icn,
                text=True,
                capture_output=True,
                cwd=HYDRO_ROOT,
                check=False,
            )
        except OSError as exc:
            raise HydroChessError(f"Could not start HydroChess at {binary}: {exc}") from exc
        if completed.returncode != 0:
            stderr = completed.stderr.strip() or completed.stdout.strip() or "HydroChess search failed."
            raise HydroChessError(stderr)

        move_text: str | None = None
        eval_cp: int | None = None
        for raw_line in completed.stdout.splitlines():
            line = raw_line.strip()
            if line.startswith("bestmove "):
                move_text = line.split(" ", 1)[1].strip()
            elif line.startswith("info "):
                parts = line.split()
                for index, token in enumerate(parts[:-1]):
                    if token == "eval":
                        try:
                            eval_cp = int(parts[index + 1])
                        except ValueError:
                            pass
                        break
        if not move_text:
            raise HydroChessError("HydroChess did not return a best move.")
        return HydroChessResult(move_text=move_text, eval_cp=eval_cp)

    def _ensure_binary(self) -> Path:
        if self._binary.is_file():
            return self._binary

        cargo = self._find_cargo()
        if cargo is None:
            raise HydroChessError(
                "HydroChess binary is missing and Cargo is not installed. Install Rust or build vendor/hydrochess manually."
            )

        try:
            completed = subprocess.run(
                [cargo, "build", "--release", "--bin", "chess_civ_cli"],
                cwd=HYDRO_ROOT,
                text=True,
                capture_output=True,
                check=False,
            )
        except OSError as exc:
            raise HydroChessError(f"Could not start Cargo at {cargo}: {exc}") from exc
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip() or "HydroChess build failed."
            raise HydroChessError(message)
        if not self._binary.is_file():
            raise HydroChessError(f"HydroChess build finished without producing {self._binary.name}.")
        return self._binary

    def _find_cargo(self) -> str | None:
        env_path = os.environ.get("CARGO")
        if env_path and Path(env_path).exists():
            return env_path
        for candidate in (
            shutil.which("cargo"),
            str(Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")),
        ):
            if candidate and Path(candidate).exists():
                return candidate
        return None

    def serialize_state(self, state: CivGameState) -> str:
        turn = "w" if state.turn == "white" else "b"
        fullmove = max(1, len(state.move_history) // 2 + 1)
        pieces: list[str] = []
        for (x, y), piece in sorted(state.pieces.items(), key=lambda item: (item[0][1], item[0][0], item[1])):
            suffix = "+"
            if piece.upper() != "P" or (x, y) in state.moved_pawns:
                suffix = ""
            pieces.append(f"{piece}{x},{y}{suffix}")
        piece_text = "|".join(pieces)
        if state.discovered_boards:
            board_xs = [board[0] for board in state.discovered_boards]
            board_ys = [board[1] for board in state.discovered_boards]
            left = min(board_xs) * 8
            right = max(board_xs) * 8 + 7
            bottom = min(board_ys) * 8
            top = max(board_ys) * 8 + 7
        else:
            left, right, bottom, top = -WORLD_LIMIT, WORLD_LIMIT, -WORLD_LIMIT, WORLD_LIMIT
        return (
            f'[Variant "ChessCiv"] {turn} 0/100 {fullmove} '
            f"{left},{right},{bottom},{top} "
            f"{piece_text}"
        )
