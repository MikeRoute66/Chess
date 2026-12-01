from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import chess

from .chatgpt_mcp import ChatGPTChessController
from .local_llama import LocalLlamaPlayer
from .uci import DEFAULT_ENGINE_PATH, UciPlayer, engine_exists


STATIC_DIR = Path(__file__).resolve().parent / "static"
PIECE_GLYPHS = {
    "P": "♙",
    "N": "♘",
    "B": "♗",
    "R": "♖",
    "Q": "♕",
    "K": "♔",
    "p": "♟",
    "n": "♞",
    "b": "♝",
    "r": "♜",
    "q": "♛",
    "k": "♚",
}
PROMOTION_NAMES = {
    None: "",
    chess.QUEEN: "q",
    chess.ROOK: "r",
    chess.BISHOP: "b",
    chess.KNIGHT: "n",
}
TIME_CONTROL_PRESETS = {
    "short": {"initial_seconds": 90.0, "increment_seconds": 1.0, "label": "Short 1+30"},
    "blitz": {"initial_seconds": 180.0, "increment_seconds": 2.0, "label": "Blitz 3+2"},
    "rapid": {"initial_seconds": 600.0, "increment_seconds": 5.0, "label": "Rapid 10+5"},
}
ENGINE_DIFFICULTY_PRESETS = {
    "beginner": {"skill_level": 0, "time_limit": 0.03, "label": "Beginner"},
    "club": {"skill_level": 6, "time_limit": 0.06, "label": "Club"},
    "strong": {"skill_level": 12, "time_limit": 0.12, "label": "Strong"},
    "expert": {"skill_level": 18, "time_limit": 0.25, "label": "Expert"},
}
UCI_CLIPBOARD_PATTERN = re.compile(r"\b([a-h][1-8][a-h][1-8][qrbn]?)\b", re.IGNORECASE)
SAN_CLIPBOARD_PATTERN = re.compile(
    r"\b(O-O-O|O-O|[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=[QRBN])?[+#]?)\b"
)


@dataclass
class GameSession:
    board: chess.Board
    opponent: UciPlayer | LocalLlamaPlayer | None
    opponent_kind: str
    human_color: bool
    chatgpt_color: bool | None
    engine_path: str | None
    engine_node_limit: int | None
    difficulty_preset: str
    time_control_preset: str
    engine_mode: str
    engine_think_time: float
    search_ply: int
    clocks_enabled: bool
    white_time_remaining: float
    black_time_remaining: float
    increment_seconds: float
    turn_started_at: float
    stockgpt_model: str | None = None
    status: str = "in_progress"
    last_opponent_move: str | None = None
    last_opponent_move_text: str | None = None
    last_error: str | None = None
    timeout_winner: int | None = None
    opponent_thinking: bool = False
    last_chatgpt_clipboard_move: str | None = None
    last_chatgpt_move_ply: int = -1
    move_history_override: list[str] | None = None
    forced_result_winner: str | None = None
    forced_result_termination: str | None = None
    history_fens: list[str] = field(default_factory=list)
    review_scores: dict[str, dict[str, Any]] = field(default_factory=dict)


class WebGameController:
    def __init__(
        self,
        search_top_k: int,
        search_ply: int,
        engine_mode: str,
        engine_think_time: float,
        parallel_root_workers: int,
        default_engine_path: str = DEFAULT_ENGINE_PATH,
        chatgpt_controller: ChatGPTChessController | None = None,
        stockgpt_controller: ChatGPTChessController | None = None,
    ):
        self.default_engine_path = default_engine_path
        self.search_top_k = search_top_k
        self.search_ply = search_ply
        self.engine_mode = engine_mode
        self.engine_think_time = engine_think_time
        self.parallel_root_workers = parallel_root_workers
        self.chatgpt_controller = chatgpt_controller
        self.stockgpt_controller = stockgpt_controller
        self.local_llama = LocalLlamaPlayer()
        self.local_llama_game = ChatGPTChessController()
        self._stockgpt_llama: LocalLlamaPlayer | None = None
        self.session: GameSession | None = None
        self.lock = threading.RLock()
        self.session_token = 0
        self._review_lock = threading.Lock()
        self._review_engine = UciPlayer(default_engine_path, time_limit=0.2)

    def new_game(
        self,
        color: str,
        opponent_kind: str = "engine",
        time_control: str = "short",
        difficulty: str = "club",
        engine_path: str | None = None,
        engine_node_limit: int | None = None,
        search_ply: int | None = None,
        engine_mode: str | None = None,
        engine_think_time: float | None = None,
        stockgpt_model: str | None = None,
    ) -> GameSession:
        with self.lock:
            if opponent_kind == "local-llama" and not self.local_llama.available():
                raise ValueError("Local AI requires llama-server.exe and the SmolLM2-360M model in C:/llama.")
            if opponent_kind == "stockgpt":
                if stockgpt_model not in (None, "clipboard") and stockgpt_model not in self.local_llama.available_models():
                    raise ValueError("Select an installed StockGPT model.")
            else:
                stockgpt_model = None
            self._close_current_opponent()
            self.session_token += 1
            token = self.session_token
            human_color = chess.WHITE if color == "white" else chess.BLACK
            time_settings = TIME_CONTROL_PRESETS.get(time_control, TIME_CONTROL_PRESETS["short"])
            if opponent_kind not in {"chatgpt", "stockgpt", "ai-mania", "local-llama"}:
                opponent_kind = "engine"
            resolved_search_ply = max(1, search_ply if search_ply is not None else self.search_ply)
            resolved_engine_mode = engine_mode if engine_mode in {"depth", "time"} else self.engine_mode
            resolved_engine_think_time = max(
                0.01,
                float(engine_think_time if engine_think_time is not None else self.engine_think_time),
            )
            clocks_enabled = opponent_kind == "engine"

            if opponent_kind == "engine":
                difficulty_settings = ENGINE_DIFFICULTY_PRESETS.get(difficulty, ENGINE_DIFFICULTY_PRESETS["club"])
                resolved_engine_path = engine_path or self.default_engine_path
                if not engine_exists(resolved_engine_path):
                    raise ValueError(f"Engine not found: {resolved_engine_path}")
                resolved_node_limit = max(1, int(engine_node_limit)) if engine_node_limit is not None else None
                opponent: UciPlayer | LocalLlamaPlayer | None = UciPlayer(
                    resolved_engine_path,
                    time_limit=difficulty_settings["time_limit"],
                    node_limit=resolved_node_limit,
                    options={"Skill Level": difficulty_settings["skill_level"]},
                )
                resolved_chatgpt_color = None
            elif opponent_kind == "local-llama":
                payload = self.local_llama_game.new_game(user_color=color)
                opponent = self.local_llama
                resolved_engine_path = None
                resolved_chatgpt_color = not human_color
                difficulty = "local-llama"
            elif opponent_kind == "chatgpt":
                if self.chatgpt_controller is None:
                    raise ValueError("ChatGPT bridge is not enabled for this web session.")
                payload = self.chatgpt_controller.new_game(user_color=color)
                opponent = None
                resolved_engine_path = None
                difficulty = "chatgpt"
                resolved_chatgpt_color = chess.WHITE if color == "black" else chess.BLACK
            elif opponent_kind == "stockgpt":
                if self.stockgpt_controller is None:
                    raise ValueError("StockGPT bridge is not enabled for this web session.")
                resolved_engine_path = engine_path or self.default_engine_path
                if not engine_exists(resolved_engine_path):
                    raise ValueError(f"Engine not found: {resolved_engine_path}")
                resolved_node_limit = max(1, int(engine_node_limit)) if engine_node_limit is not None else 1000
                opponent = UciPlayer(
                    resolved_engine_path,
                    node_limit=resolved_node_limit,
                    time_limit=0.05,
                )
                chatgpt_color = "black" if color == "black" else "white"
                stockfish_color = "white" if chatgpt_color == "black" else "black"
                payload = self.stockgpt_controller.new_game(user_color=stockfish_color)
                if stockgpt_model not in (None, "clipboard"):
                    self._stockgpt_llama = LocalLlamaPlayer(self.local_llama.directory, model_name=stockgpt_model)
                difficulty = "stockgpt"
                resolved_chatgpt_color = chess.BLACK if chatgpt_color == "black" else chess.WHITE
            elif opponent_kind == "ai-mania":
                if self.chatgpt_controller is None:
                    raise ValueError("AI mania bridge is not enabled for this web session.")
                payload = self.chatgpt_controller.new_game(user_color="black")
                opponent = None
                resolved_engine_path = None
                difficulty = "ai-mania"
                resolved_chatgpt_color = None
            session = GameSession(
                board=chess.Board(),
                opponent=opponent,
                opponent_kind=opponent_kind,
                human_color=human_color,
                chatgpt_color=resolved_chatgpt_color,
                engine_path=resolved_engine_path,
                engine_node_limit=resolved_node_limit if opponent_kind in {"engine", "stockgpt"} else None,
                difficulty_preset=difficulty,
                time_control_preset=time_control,
                engine_mode=resolved_engine_mode,
                engine_think_time=resolved_engine_think_time,
                search_ply=resolved_search_ply,
                clocks_enabled=clocks_enabled,
                white_time_remaining=time_settings["initial_seconds"],
                black_time_remaining=time_settings["initial_seconds"],
                increment_seconds=time_settings["increment_seconds"],
                turn_started_at=time.monotonic(),
                stockgpt_model=stockgpt_model,
            )
            if opponent_kind in {"chatgpt", "stockgpt", "ai-mania", "local-llama"}:
                self._sync_chatgpt_session_locked(session, payload)
            self.session = session
            self._record_position_locked(session)
            should_start = session.board.turn != session.human_color
        if opponent_kind == "stockgpt":
            if stockgpt_model is None:
                return session
            if self._is_chatgpt_turn(session):
                self._start_chatgpt_turn(token)
            else:
                self._start_opponent_turn(token)
        elif opponent_kind == "ai-mania":
            session.opponent_thinking = True
            self._start_chatgpt_turn(token)
        elif should_start and opponent_kind in {"chatgpt"}:
            self._start_chatgpt_turn(token)
        elif should_start and opponent_kind not in {"chatgpt", "stockgpt"}:
            self._start_opponent_turn(token)
        return session

    def play_move(self, uci: str) -> GameSession:
        copied_move_for_chatgpt: str | None = None
        with self.lock:
            session = self._require_session()
            token = self.session_token
            if session.opponent_kind == "stockgpt":
                raise ValueError("StockGPT mode plays both sides automatically.")
            if session.opponent_kind == "ai-mania":
                raise ValueError("AI mania mode is automatic. Copy ChatGPT moves for both sides.")
            if session.opponent_kind in {"chatgpt", "local-llama"}:
                bridge = self._chatgpt_bridge_for_session(session)
                if bridge is None:
                    raise ValueError("ChatGPT bridge is not enabled for this web session.")
                payload = bridge.record_user_move(uci)
                session.last_error = None
                self._sync_chatgpt_session_locked(session, payload)
                copied_move = payload.get("applied_move", {}).get("san") or uci
                copied_move_for_chatgpt = str(copied_move)
                should_start = not self._is_finished(session) and session.board.turn != session.human_color
                session.opponent_thinking = should_start and session.opponent_kind == "chatgpt"
            else:
                self._refresh_timeout_state()
                session.last_error = None
                if self._is_finished(session):
                    session.status = self._result_text(session)
                    return session
                if session.board.turn != session.human_color:
                    raise ValueError("It is not the human player's turn.")

                try:
                    move = chess.Move.from_uci(uci)
                except ValueError as exc:
                    raise ValueError("Invalid move format.") from exc
                if move not in session.board.legal_moves:
                    raise ValueError("Illegal move.")

                self._charge_active_clock()
                if self._is_finished(session):
                    session.status = self._result_text(session)
                    return session

                moved_color = session.board.turn
                session.board.push(move)
                self._apply_increment(moved_color)
                session.last_opponent_move = None
                session.last_opponent_move_text = None
                session.turn_started_at = time.monotonic()
                session.status = "in_progress"
                session.opponent_thinking = False
                self._record_position_locked(session)
                should_start = not self._is_finished(session)
        if self.session is not None and self.session.opponent_kind in {"chatgpt"}:
            if should_start:
                self._copy_user_move_then_start_chatgpt_turn(token, copied_move_for_chatgpt or uci)
            return self._require_session()
        if should_start:
            self._start_opponent_turn(token)
        return self._require_session()

    def _copy_user_move_then_start_chatgpt_turn(self, token: int, move_text: str) -> None:
        def run() -> None:
            try:
                self._copy_text_to_clipboard(move_text)
            except Exception as exc:
                with self.lock:
                    if self.session is not None and token == self.session_token:
                        self.session.last_error = f"Could not copy your move to clipboard: {exc}"
            self._start_chatgpt_turn(token)

        threading.Thread(target=run, daemon=True).start()

    def state(self) -> dict[str, Any]:
        with self.lock:
            session = self._require_session()
            if session.opponent_kind in {"chatgpt", "stockgpt", "ai-mania"}:
                self._sync_chatgpt_session_locked(session)
            self._refresh_timeout_state()
            return {
                "board": self._board_payload(session),
                "game_id": self.session_token,
                "human_color": "white" if session.human_color == chess.WHITE else "black",
                "engine_path": session.engine_path,
                "engine_node_limit": session.engine_node_limit,
                "opponent_kind": session.opponent_kind,
                "stockgpt_model": session.stockgpt_model,
                "stockgpt_models": [
                    {"key": name, "label": Path(name).stem}
                    for name in self.local_llama.available_models()
                ],
                "difficulty_preset": session.difficulty_preset,
                "time_control_preset": session.time_control_preset,
                "engine_mode": session.engine_mode,
                "engine_think_time": session.engine_think_time,
                "search_ply": session.search_ply,
                "clocks_enabled": session.clocks_enabled,
                "status": self._state_status(session),
                "result": self._result_text(session) if self._is_finished(session) else None,
                "last_opponent_move": session.last_opponent_move,
                "last_opponent_move_text": session.last_opponent_move_text or session.last_opponent_move,
                "last_error": session.last_error,
                "legal_moves": self._legal_moves_payload(session.board, session),
                "engines": self.available_engines(),
                "time_controls": self.available_time_controls(),
                "difficulty_presets": self.available_difficulty_presets(),
                "clocks": self._clock_payload(session),
                "bridge_modes": self._bridge_modes_payload(),
            }

    def available_engines(self) -> list[str]:
        cwd = Path.cwd()
        candidates = []
        pattern = "vendor/**/stockfish*.exe" if os.name == "nt" else "vendor/**/stockfish*"
        for path in sorted(cwd.glob(pattern)):
            if not path.is_file():
                continue
            if os.name != "nt" and (path.suffix in {".exe", ".tar", ".zip"} or not os.access(path, os.X_OK)):
                continue
            candidates.append(path.relative_to(cwd).as_posix())
        return candidates

    def available_time_controls(self) -> list[dict[str, Any]]:
        return [
            {"key": key, **value}
            for key, value in TIME_CONTROL_PRESETS.items()
        ]

    def available_difficulty_presets(self) -> list[dict[str, Any]]:
        return [
            {"key": key, **value}
            for key, value in ENGINE_DIFFICULTY_PRESETS.items()
        ]

    def _bridge_modes_payload(self) -> dict[str, Any]:
        return {
            "enabled": self.chatgpt_controller is not None,
            "stock_enabled": self.stockgpt_controller is not None,
            "mania_enabled": self.chatgpt_controller is not None,
            "local_llama_enabled": self.local_llama.available(),
        }

    def review_evaluation(self, game_id: int, index: int) -> dict[str, Any]:
        with self.lock:
            session = self._require_session()
            if game_id != self.session_token or not self._is_finished(session):
                raise ValueError("Evaluation is available for the current completed game.")
            if not 0 <= index < len(session.history_fens):
                raise ValueError("Review position is out of range.")
            fen = session.history_fens[index]
            if index == len(session.history_fens) - 1:
                winner = session.forced_result_winner
                if winner is not None:
                    return {"result": "1-0" if winner == "white" else "0-1"}
                if session.timeout_winner is not None:
                    return {"result": "1-0" if session.timeout_winner == chess.WHITE else "0-1"}
                outcome = session.board.outcome(claim_draw=True)
                if outcome:
                    return {"result": outcome.result()}

        board = chess.Board(fen)
        if not board.is_valid():
            return {"unavailable": "Stockfish cannot evaluate this nonstandard position."}
        if outcome := board.outcome():
            return {"result": outcome.result()}

        with self._review_lock:
            with self.lock:
                if self.session is not session:
                    raise ValueError("The reviewed game has changed.")
            if fen not in session.review_scores:
                if not engine_exists(self._review_engine.engine_path):
                    raise RuntimeError("Local Stockfish executable was not found.")
                try:
                    score = self._review_engine.evaluate(board).white()
                except (chess.engine.EngineError, OSError, TimeoutError, KeyError) as exc:
                    self._review_engine.close()
                    raise RuntimeError("Stockfish could not evaluate this position.") from exc
                session.review_scores[fen] = {"centipawns": score.score(), "mate": score.mate()}
            return session.review_scores[fen]

    def close(self) -> None:
        with self.lock:
            self._close_current_opponent()
        with self._review_lock:
            self._review_engine.close()
        self.local_llama.close()

    def _require_session(self) -> GameSession:
        if self.session is None:
            raise RuntimeError("No active session.")
        return self.session

    def _is_chatgpt_turn(self, session: GameSession) -> bool:
        if session.opponent_kind == "ai-mania":
            return True
        return session.chatgpt_color is not None and session.board.turn == session.chatgpt_color

    def _record_position_locked(self, session: GameSession) -> None:
        fen = session.board.fen()
        if not session.history_fens or session.history_fens[-1] != fen:
            session.history_fens.append(fen)

    def _close_current_opponent(self) -> None:
        if self._stockgpt_llama is not None:
            self._stockgpt_llama.close()
            self._stockgpt_llama = None
        if self.session is None:
            return
        opponent = self.session.opponent
        if isinstance(opponent, UciPlayer):
            opponent.close()
        self.session = None

    def _sync_chatgpt_session_locked(
        self,
        session: GameSession,
        payload: dict[str, Any] | None = None,
    ) -> None:
        bridge = self._chatgpt_bridge_for_session(session)
        if bridge is None:
            return
        snapshot = payload or bridge.state()
        session.board = chess.Board(snapshot["fen"])
        session.move_history_override = list(snapshot.get("moves_san", []))
        session.forced_result_winner = snapshot.get("forced_winner")
        session.forced_result_termination = snapshot.get("forced_termination")
        session.status = "in_progress" if snapshot.get("result") is None else str(snapshot.get("status") or "finished")
        last_actor = snapshot.get("last_move_actor")
        last_move_uci = snapshot.get("last_move_uci")
        move_count = len(snapshot.get("moves_san", []))
        if last_actor == "chatgpt" and last_move_uci and move_count != session.last_chatgpt_move_ply:
            session.last_opponent_move = str(last_move_uci)
            session.last_opponent_move_text = str(snapshot.get("last_move_san") or last_move_uci)
            session.last_chatgpt_move_ply = move_count
        elif move_count == 0:
            session.last_opponent_move = None
            session.last_opponent_move_text = None
            session.last_chatgpt_move_ply = -1
        if session.opponent_kind != "local-llama":
            active = session.opponent_kind != "stockgpt" or session.stockgpt_model is not None
            session.opponent_thinking = active and self._is_chatgpt_turn(session) and not self._is_finished(session)
        pre_forced_fen = snapshot.get("pre_forced_result_fen")
        if pre_forced_fen and str(pre_forced_fen) not in session.history_fens:
            session.history_fens.append(str(pre_forced_fen))
        self._record_position_locked(session)

    def _chatgpt_bridge_for_session(self, session: GameSession) -> ChatGPTChessController | None:
        if session.opponent_kind == "local-llama":
            return self.local_llama_game
        if session.opponent_kind == "chatgpt":
            return self.chatgpt_controller
        if session.opponent_kind == "stockgpt":
            return self.stockgpt_controller
        if session.opponent_kind == "ai-mania":
            return self.chatgpt_controller
        return None

    def _start_opponent_turn(self, token: int) -> None:
        with self.lock:
            if self.session is None or token != self.session_token:
                return
            session = self.session
            if self._is_finished(session) or session.board.turn == session.human_color or session.opponent_thinking:
                return
            self._refresh_timeout_state()
            if self._is_finished(session):
                session.status = self._result_text(session)
                return
            session.opponent_thinking = True
            board_snapshot = session.board.copy(stack=True)
            opponent = session.opponent
            if opponent is None:
                session.opponent_thinking = False
                return
            mover = session.board.turn
            started_at = time.monotonic()

        def run() -> None:
            move: chess.Move | None = None
            proposal: str | None = None
            error: str | None = None
            try:
                if isinstance(opponent, LocalLlamaPlayer):
                    proposal = self._local_move_text(opponent, board_snapshot)
                else:
                    move = opponent.choose_move(board_snapshot)
            except Exception as exc:
                error = str(exc)
            elapsed = time.monotonic() - started_at
            with self.lock:
                session = self.session
                if session is None or token != self.session_token:
                    if isinstance(opponent, UciPlayer):
                        opponent.close()
                    return
                session.opponent_thinking = False
                if error is not None:
                    session.last_error = error
                    session.status = error
                    return
                if self._is_finished(session) or session.board.turn != mover or session.board.fen() != board_snapshot.fen():
                    return
                if proposal is not None:
                    try:
                        payload = self.local_llama_game.play_ai_move(proposal)
                    except ValueError:
                        session.last_error = f"Local AI returned an unrecognized move: {proposal!r}"
                        return
                    self._sync_chatgpt_session_locked(session, payload)
                    return
                self._deduct_time(mover, elapsed)
                if self._clock_remaining_for_color(mover) <= 0:
                    session.timeout_winner = chess.WHITE if mover == chess.BLACK else chess.BLACK
                    session.status = self._result_text(session)
                    return
                move_text = session.board.san(move)
                session.last_opponent_move = move.uci()
                session.last_opponent_move_text = move_text
                session.board.push(move)
                self._apply_increment(mover)
                session.turn_started_at = time.monotonic()
                self._record_position_locked(session)
                if session.opponent_kind == "stockgpt":
                    bridge = self._chatgpt_bridge_for_session(session)
                    if bridge is not None:
                        payload_after = bridge.record_user_move(move.uci())
                        self._sync_chatgpt_session_locked(session, payload_after)
                    if session.stockgpt_model == "clipboard":
                        try:
                            self._copy_text_to_clipboard(move_text)
                        except Exception as exc:
                            session.last_error = f"Could not copy Stockfish move to clipboard: {exc}"
                if self._is_finished(session):
                    session.status = self._result_text(session)
                elif session.opponent_kind == "stockgpt":
                    session.opponent_thinking = True
                    self._start_chatgpt_turn(token)

        threading.Thread(target=run, daemon=True).start()

    def _local_move_text(self, player: LocalLlamaPlayer, board: chess.Board) -> str:
        for retry in (False, True):
            reply = player.propose_move(board, retry=retry)
            proposal = self._extract_move_text(reply, board=board)
            if proposal is not None:
                return proposal
        raise ValueError(f"Local AI returned no recognizable move: {reply!r}")

    def _start_chatgpt_turn(self, token: int) -> None:
        with self.lock:
            if self.session is None or token != self.session_token:
                return
            session = self.session
            local_player = self._stockgpt_llama if session.opponent_kind == "stockgpt" else None
            board_snapshot = session.board.copy() if local_player is not None else None
            if (
                self._is_finished(session)
                or session.opponent_kind not in {"chatgpt", "stockgpt", "ai-mania"}
                or not self._is_chatgpt_turn(session)
                or not session.opponent_thinking
            ):
                return
            bridge = self._chatgpt_bridge_for_session(session)
            if bridge is None:
                session.opponent_thinking = False
                session.last_error = "ChatGPT bridge is not enabled for this web session."
                return

        def run() -> None:
            reply_text: str | None = None
            error: str | None = None
            try:
                if local_player is not None:
                    reply_text = self._local_move_text(local_player, board_snapshot)
                else:
                    reply_text = self._wait_for_chatgpt_clipboard_move(token)
            except Exception as exc:
                error = str(exc)
            with self.lock:
                session = self.session
                if session is None or token != self.session_token:
                    return
                if session.opponent_kind not in {"chatgpt", "stockgpt", "ai-mania"}:
                    session.opponent_thinking = False
                    return
                bridge = self._chatgpt_bridge_for_session(session)
                if bridge is None:
                    session.opponent_thinking = False
                    session.last_error = "ChatGPT bridge is not enabled for this web session."
                    return
                if error is not None:
                    session.opponent_thinking = False
                    session.last_error = error
                    session.status = error
                    return
                try:
                    if session.opponent_kind == "ai-mania":
                        payload_after = bridge.play_ai_move(reply_text or "")
                    else:
                        payload_after = bridge.play_chatgpt_move(reply_text or "")
                except Exception as exc:
                    session.opponent_thinking = False
                    session.last_error = str(exc)
                    session.status = str(exc)
                    self._sync_chatgpt_session_locked(session)
                    return
                session.last_error = None
                session.opponent_thinking = False
                applied_move = payload_after.get("applied_move", {}).get("uci")
                if local_player is None:
                    session.last_chatgpt_clipboard_move = (
                        str(applied_move or reply_text or "").strip().lower() or None
                    )
                self._sync_chatgpt_session_locked(session, payload_after)
                if session.opponent_kind == "stockgpt" and not self._is_finished(session):
                    self._start_opponent_turn(token)
                elif session.opponent_kind == "ai-mania" and not self._is_finished(session):
                    copied_move = payload_after.get("applied_move", {}).get("san") or reply_text or ""
                    try:
                        self._copy_text_to_clipboard(str(copied_move))
                    except Exception as exc:
                        session.last_error = f"Could not copy ChatGPT move to clipboard: {exc}"
                    session.opponent_thinking = True
                    self._start_chatgpt_turn(token)

        threading.Thread(target=run, daemon=True).start()

    def _wait_for_chatgpt_clipboard_move(self, token: int) -> str:
        import tkinter

        root = tkinter.Tk()
        root.withdraw()
        baseline = self._clipboard_text(root)
        try:
            while True:
                with self.lock:
                    session = self.session
                    if session is None or token != self.session_token:
                        raise RuntimeError("Clipboard move watch was cancelled.")
                    if self._is_finished(session):
                        raise RuntimeError("The game is already over.")
                    if session.opponent_kind not in {"chatgpt", "stockgpt", "ai-mania"}:
                        raise RuntimeError("Clipboard move watch is only available for ChatGPT games.")
                    if not self._is_chatgpt_turn(session):
                        raise RuntimeError("It is not ChatGPT's turn.")
                    board = session.board.copy(stack=True)
                    consumed = session.last_chatgpt_clipboard_move
                current = self._clipboard_text(root)
                candidate = self._extract_move_text(current, board=board)
                if candidate is not None and current and current != baseline and candidate != consumed:
                    return candidate
                time.sleep(0.35)
        finally:
            try:
                root.destroy()
            except Exception:
                pass

    def _clipboard_text(self, root: Any) -> str:
        try:
            root.update()
            return str(root.clipboard_get()).strip()
        except Exception:
            return ""

    def _copy_text_to_clipboard(self, text: str) -> None:
        desired = str(text)
        previous = self._read_clipboard_subprocess()
        self._write_clipboard_subprocess(desired)
        copied = self._read_clipboard_subprocess()
        if copied != desired:
            if previous:
                self._write_clipboard_subprocess(previous)
            raise RuntimeError(f"clipboard verification failed; got {copied!r}")

    def _read_clipboard_subprocess(self) -> str:
        script = (
            "import tkinter as tk\n"
            "root = tk.Tk(); root.withdraw()\n"
            "try:\n"
            "    print(root.clipboard_get(), end='')\n"
            "except Exception:\n"
            "    pass\n"
            "finally:\n"
            "    root.destroy()\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            text=True,
            capture_output=True,
            check=False,
            timeout=2,
        )
        return completed.stdout

    def _write_clipboard_subprocess(self, text: str) -> None:
        script = (
            "import sys, time, tkinter as tk\n"
            "text = sys.stdin.read()\n"
            "root = tk.Tk(); root.withdraw()\n"
            "root.clipboard_clear(); root.clipboard_append(text)\n"
            "root.update(); time.sleep(0.2); root.update()\n"
            "root.destroy()\n"
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            input=text,
            text=True,
            capture_output=True,
            check=False,
            timeout=3,
        )
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip() or "clipboard write failed"
            raise RuntimeError(message)

    def _extract_move_text(self, text: str, *, board: chess.Board) -> str | None:
        if not text:
            return None
        uci_match = UCI_CLIPBOARD_PATTERN.search(text)
        if uci_match:
            candidate = uci_match.group(1).lower()
            try:
                move = chess.Move.from_uci(candidate)
            except ValueError:
                move = None
            if move is not None:
                return move.uci()
        for match in SAN_CLIPBOARD_PATTERN.finditer(text):
            candidate = match.group(1).strip()
            try:
                move = board.parse_san(candidate)
                return move.uci()
            except ValueError:
                inferred = self._infer_forced_san_move(candidate, board=board)
                if inferred is not None:
                    return inferred
                return candidate
        return None

    def _infer_forced_san_move(self, candidate: str, *, board: chess.Board) -> str | None:
        normalized = candidate.strip()
        if normalized in {"O-O", "0-0"}:
            return "e1g1" if board.turn == chess.WHITE else "e8g8"
        if normalized in {"O-O-O", "0-0-0"}:
            return "e1c1" if board.turn == chess.WHITE else "e8c8"

        match = re.fullmatch(
            r"(?P<piece>[KQRBN])?"
            r"(?P<from_file>[a-h])?"
            r"(?P<from_rank>[1-8])?"
            r"x?"
            r"(?P<to>[a-h][1-8])"
            r"(?:=(?P<promotion>[QRBN]))?"
            r"[+#]?",
            normalized,
        )
        if match is None:
            return None

        piece_letter = match.group("piece") or ""
        piece_type = {
            "": chess.PAWN,
            "K": chess.KING,
            "Q": chess.QUEEN,
            "R": chess.ROOK,
            "B": chess.BISHOP,
            "N": chess.KNIGHT,
        }[piece_letter]
        from_file = match.group("from_file")
        from_rank = match.group("from_rank")
        to_square = chess.parse_square(match.group("to"))
        promotion_letter = match.group("promotion")
        promotion = {
            None: None,
            "Q": chess.QUEEN,
            "R": chess.ROOK,
            "B": chess.BISHOP,
            "N": chess.KNIGHT,
        }[promotion_letter]

        candidates: list[chess.Move] = []
        for square, piece in board.piece_map().items():
            if piece.color != board.turn or piece.piece_type != piece_type:
                continue
            if from_file is not None and chess.square_file(square) != ord(from_file) - ord("a"):
                continue
            if from_rank is not None and chess.square_rank(square) != int(from_rank) - 1:
                continue
            move = chess.Move(square, to_square, promotion=promotion)
            board_copy = board.copy(stack=True)
            if board_copy.piece_at(to_square) is not None:
                board_copy.remove_piece_at(to_square)
            if move not in board_copy.pseudo_legal_moves:
                continue
            candidates.append(move)
        if len(candidates) == 1:
            return candidates[0].uci()
        return None

    def _charge_active_clock(self) -> None:
        session = self._require_session()
        elapsed = time.monotonic() - session.turn_started_at
        active_color = session.board.turn
        self._deduct_time(active_color, elapsed)
        session.turn_started_at = time.monotonic()
        if self._clock_remaining_for_color(active_color) <= 0:
            session.timeout_winner = chess.WHITE if active_color == chess.BLACK else chess.BLACK

    def _refresh_timeout_state(self) -> None:
        session = self._require_session()
        if not session.clocks_enabled:
            return
        if self._is_finished(session):
            return
        elapsed = time.monotonic() - session.turn_started_at
        active_color = session.board.turn
        remaining = self._clock_remaining_for_color(active_color) - elapsed
        if remaining <= 0:
            session.timeout_winner = chess.WHITE if active_color == chess.BLACK else chess.BLACK

    def _apply_increment(self, color: bool) -> None:
        if not self.session.clocks_enabled:
            return
        if color == chess.WHITE:
            self.session.white_time_remaining += self.session.increment_seconds
        else:
            self.session.black_time_remaining += self.session.increment_seconds

    def _deduct_time(self, color: bool, elapsed: float) -> None:
        if not self.session.clocks_enabled:
            return
        if color == chess.WHITE:
            self.session.white_time_remaining = max(0.0, self.session.white_time_remaining - elapsed)
        else:
            self.session.black_time_remaining = max(0.0, self.session.black_time_remaining - elapsed)

    def _clock_payload(self, session: GameSession) -> dict[str, Any]:
        if not session.clocks_enabled:
            return {
                "enabled": False,
                "white_seconds": None,
                "black_seconds": None,
                "increment_seconds": 0.0,
            }
        white = session.white_time_remaining
        black = session.black_time_remaining
        if not self._is_finished(session):
            elapsed = time.monotonic() - session.turn_started_at
            if session.board.turn == chess.WHITE:
                white = max(0.0, white - elapsed)
            else:
                black = max(0.0, black - elapsed)
        return {
            "enabled": True,
            "white_seconds": round(white, 2),
            "black_seconds": round(black, 2),
            "increment_seconds": session.increment_seconds,
        }

    def _clock_remaining_for_color(self, color: bool) -> float:
        session = self._require_session()
        return session.white_time_remaining if color == chess.WHITE else session.black_time_remaining

    def _is_finished(self, session: GameSession) -> bool:
        return (
            (session.timeout_winner is not None and session.opponent_kind not in {"chatgpt", "stockgpt"})
            or session.forced_result_winner is not None
            or session.board.is_game_over(claim_draw=True)
        )

    def _board_payload(self, session: GameSession) -> dict[str, Any]:
        board = session.board
        squares = []
        for rank in range(7, -1, -1):
            for file in range(8):
                square = chess.square(file, rank)
                piece = board.piece_at(square)
                name = chess.square_name(square)
                squares.append(
                    {
                        "name": name,
                        "piece": piece.symbol() if piece else None,
                        "glyph": PIECE_GLYPHS[piece.symbol()] if piece else "",
                    }
                )
        return {
            "fen": board.fen(),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "is_check": board.is_check(),
            "fullmove_number": board.fullmove_number,
            "squares": squares,
            "moves": list(session.move_history_override) if session.move_history_override is not None else self._san_moves(board),
            "history_fens": list(session.history_fens),
        }

    def _legal_moves_payload(self, board: chess.Board, session: GameSession) -> dict[str, list[dict[str, Any]]]:
        if self._is_finished(session) or board.turn != session.human_color or session.opponent_kind in {"stockgpt", "ai-mania"}:
            return {}
        grouped: dict[str, list[dict[str, Any]]] = {}
        for move in board.legal_moves:
            from_name = chess.square_name(move.from_square)
            grouped.setdefault(from_name, []).append(
                {
                    "uci": move.uci(),
                    "to": chess.square_name(move.to_square),
                    "promotion": PROMOTION_NAMES.get(move.promotion, ""),
                }
            )
        return grouped

    def _state_status(self, session: GameSession) -> str:
        if self._is_finished(session):
            return self._result_text(session)
        if session.opponent_kind == "chatgpt":
            actor = (
                "Your turn"
                if session.board.turn == session.human_color
                else "ChatGPT to move - copy its move to the clipboard"
            )
            check = " - check" if session.board.is_check() else ""
            return f"{actor}{check}"
        if session.opponent_kind == "stockgpt":
            if session.stockgpt_model is None:
                return "Choose a model and start the game."
            if session.last_error:
                return session.last_error
            actor = "Stockfish thinking"
            if self._is_chatgpt_turn(session):
                actor = (
                    "ChatGPT to move - copy its move to the clipboard"
                    if session.stockgpt_model == "clipboard"
                    else f"{Path(session.stockgpt_model).stem} thinking"
                )
            check = " - check" if session.board.is_check() else ""
            return f"{actor}{check}"
        if session.opponent_kind == "ai-mania":
            turn = "White" if session.board.turn == chess.WHITE else "Black"
            check = " - check" if session.board.is_check() else ""
            return f"AI mania: ChatGPT playing {turn} - copy its move to the clipboard{check}"
        if session.opponent_kind == "local-llama" and session.board.turn != session.human_color:
            return session.last_error or "Local AI (SmolLM2) is thinking"
        actor = "Your turn" if session.board.turn == session.human_color else "Opponent thinking"
        check = " - check" if session.board.is_check() else ""
        return f"{actor}{check}"

    def _result_text(self, session: GameSession) -> str:
        if session.opponent_kind == "stockgpt":
            model = Path(session.stockgpt_model).stem if session.stockgpt_model not in (None, "clipboard") else "ChatGPT"
            if session.forced_result_winner is not None:
                winner_label = model if session.forced_result_winner == session.chatgpt_color else "Stockfish"
                termination = session.forced_result_termination or "forced result"
                return f"{winner_label} wins by {termination}"
            outcome = session.board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                return "Draw"
            winner_label = model if outcome.winner == session.chatgpt_color else "Stockfish"
            return f"{winner_label} wins by {outcome.termination.name.lower()}"
        if session.opponent_kind == "ai-mania":
            if session.forced_result_winner is not None:
                winner_label = "White ChatGPT" if session.forced_result_winner == "white" else "Black ChatGPT"
                termination = session.forced_result_termination or "forced result"
                return f"{winner_label} wins by {termination}"
            outcome = session.board.outcome(claim_draw=True)
            if outcome is None or outcome.winner is None:
                return "Draw"
            winner_label = "White ChatGPT" if outcome.winner == chess.WHITE else "Black ChatGPT"
            return f"{winner_label} wins by {outcome.termination.name.lower()}"
        if session.timeout_winner is not None and session.opponent_kind not in {"chatgpt", "stockgpt"}:
            if session.timeout_winner == session.human_color:
                return "You win on time"
            return "Opponent wins on time"
        if session.forced_result_winner is not None:
            human_won = session.forced_result_winner == ("white" if session.human_color == chess.WHITE else "black")
            termination = session.forced_result_termination or "forced result"
            if human_won:
                return f"You win by {termination}"
            return f"Opponent wins by {termination}"
        outcome = session.board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            return "Draw"
        if outcome.winner == session.human_color:
            return f"You win by {outcome.termination.name.lower()}"
        return f"Opponent wins by {outcome.termination.name.lower()}"

    def _san_moves(self, board: chess.Board) -> list[str]:
        replay = chess.Board()
        moves: list[str] = []
        for move in board.move_stack:
            moves.append(replay.san(move))
            replay.push(move)
        return moves


class WebUIHandler(BaseHTTPRequestHandler):
    controller: WebGameController

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            self._send_json(self.controller.state())
            return
        if parsed.path == "/api/review-eval":
            params = parse_qs(parsed.query)
            try:
                game_id = int(params.get("game_id", [""])[0])
                index = int(params.get("index", [""])[0])
                evaluation = self.controller.review_evaluation(game_id, index)
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
            except RuntimeError as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.SERVICE_UNAVAILABLE)
            else:
                self._send_json(evaluation)
            return
        if parsed.path == "/" or parsed.path == "/index.html":
            self._serve_static("index.html", "text/html; charset=utf-8")
            return
        if parsed.path == "/app.js":
            self._serve_static("app.js", "application/javascript; charset=utf-8")
            return
        if parsed.path == "/styles.css":
            self._serve_static("styles.css", "text/css; charset=utf-8")
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        body = self._read_json()
        try:
            if parsed.path == "/api/new-game":
                color = body.get("color") or "white"
                opponent_kind = body.get("opponent_kind") or "engine"
                time_control = body.get("time_control") or "short"
                difficulty = body.get("difficulty") or "club"
                engine_path = body.get("engine_path") or self.controller.default_engine_path
                engine_node_limit = body.get("engine_node_limit")
                if engine_node_limit in ("", None):
                    engine_node_limit = None
                else:
                    engine_node_limit = int(engine_node_limit)
                search_ply = int(body.get("search_ply") or self.controller.search_ply)
                engine_mode = body.get("engine_mode") or self.controller.engine_mode
                engine_think_time = float(body.get("engine_think_time") or self.controller.engine_think_time)
                self.controller.new_game(
                    color=color,
                    opponent_kind=opponent_kind,
                    stockgpt_model=body.get("stockgpt_model") or None,
                    time_control=time_control,
                    difficulty=difficulty,
                    engine_path=engine_path,
                    engine_node_limit=engine_node_limit,
                    search_ply=search_ply,
                    engine_mode=engine_mode,
                    engine_think_time=engine_think_time,
                )
                self._send_json(self.controller.state())
                return
            if parsed.path == "/api/move":
                uci = body.get("uci")
                if not isinstance(uci, str):
                    raise ValueError("Missing move.")
                self.controller.play_move(uci)
                self._send_json(self.controller.state())
                return
            self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json(
                {
                    "error": str(exc),
                    "state": self.controller.state() if self.controller.session is not None else None,
                },
                status=HTTPStatus.BAD_REQUEST,
            )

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


def _auto_parallel_root_workers(search_ply: int) -> int:
    if search_ply <= 1:
        return 1
    cpu_count = os.cpu_count() or 2
    return max(2, min(8, cpu_count // 2))


def serve_web_ui(
    host: str,
    port: int,
    color: str,
    search_top_k: int,
    search_ply: int,
    engine_mode: str,
    engine_think_time: float,
    parallel_root_workers: int = 0,
    open_browser: bool = True,
    enable_chatgpt_bridge: bool = False,
    initial_opponent_kind: str = "engine",
    initial_engine_node_limit: int | None = None,
) -> None:
    chatgpt_controller: ChatGPTChessController | None = None
    stockgpt_controller: ChatGPTChessController | None = None
    if enable_chatgpt_bridge:
        chatgpt_controller = ChatGPTChessController()
        stockgpt_controller = ChatGPTChessController()

    controller = WebGameController(
        search_top_k=search_top_k,
        search_ply=search_ply,
        engine_mode=engine_mode,
        engine_think_time=engine_think_time,
        parallel_root_workers=parallel_root_workers or _auto_parallel_root_workers(search_ply),
        chatgpt_controller=chatgpt_controller,
        stockgpt_controller=stockgpt_controller,
    )
    controller.new_game(
        color=color,
        opponent_kind=initial_opponent_kind,
        engine_node_limit=initial_engine_node_limit,
        search_ply=search_ply,
        engine_mode=engine_mode,
        engine_think_time=engine_think_time,
    )
    handler = type("BoundWebUIHandler", (WebUIHandler,), {"controller": controller})
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Web UI running at http://{host}:{port}")
    print(f"opponent={initial_opponent_kind}")
    print(f"human_color={color}")
    try:
        if open_browser:
            import webbrowser

            def open_page() -> None:
                try:
                    webbrowser.open(f"http://{host}:{port}", new=1)
                except Exception:
                    return

            threading.Thread(target=open_page, daemon=True).start()
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        controller.close()
        server.server_close()
