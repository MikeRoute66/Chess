from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import random
import re
import time
from typing import Any
from urllib.parse import urlparse

from .hydrochess_bridge import HydroChessBridge, HydroChessError


STATIC_DIR = Path(__file__).resolve().parent / "static"
BOARD_SIZE = 8
MAX_RANGED_STEPS = 7
PASSIVE_HYDRO_CANDIDATE_LIMIT = 12
MATE_SCORE = 1_000_000
MOVE_PATTERN = re.compile(r"^(-?\d+),(-?\d+)>(-?\d+),(-?\d+)$")
DROP_PATTERN = re.compile(r"^drop:([PNBRQ])>(-?\d+),(-?\d+)$")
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
PIECE_NAMES = {
    "P": "pawn",
    "N": "knight",
    "B": "bishop",
    "R": "rook",
    "Q": "queen",
    "K": "king",
}
PIECE_VALUES = {
    "P": 100,
    "N": 320,
    "B": 330,
    "R": 500,
    "Q": 900,
    "K": 0,
}
ATTACKED_PIECE_PENALTY_NUMERATOR = 9
ATTACKED_PIECE_PENALTY_DENOMINATOR = 10
ENGINE_OPTIONS = ("human", "local", "hydro")
BLACK_SPAWN_PIECE_VALUES = {
    "p": 1,
    "n": 3,
    "b": 3,
    "r": 5,
    "q": 9,
}
ARCADE_PIECE_VALUES = {
    "P": 1,
    "N": 3,
    "B": 3,
    "R": 5,
    "Q": 9,
    "K": 0,
}
BLACK_SPAWN_ACTUAL_VALUES = {
    piece: PIECE_VALUES[piece.upper()]
    for piece in BLACK_SPAWN_PIECE_VALUES
}


@dataclass(frozen=True)
class CivMove:
    from_square: tuple[int, int] | None
    to_square: tuple[int, int]
    drop_piece: str | None = None

    def uci(self) -> str:
        if self.drop_piece is not None:
            return f"drop:{self.drop_piece}>{square_name(*self.to_square)}"
        return f"{square_name(*self.from_square)}>{square_name(*self.to_square)}"


@dataclass
class CivGameState:
    pieces: dict[tuple[int, int], str] = field(default_factory=dict)
    active_boards: set[tuple[int, int]] = field(default_factory=set)
    discovered_boards: list[tuple[int, int]] = field(default_factory=list)
    spawned_black_boards: set[tuple[int, int]] = field(default_factory=set)
    board_spawn_budgets: dict[tuple[int, int], int] = field(default_factory=dict)
    reserve_budget: int = 0
    moved_pawns: set[tuple[int, int]] = field(default_factory=set)
    arcade_score: int = 0
    random_seed: int = 0
    turn: str = "white"
    move_history: list[str] = field(default_factory=list)
    position_history: list[str] = field(default_factory=list)
    status: str = "white to move"
    result: str | None = None
    last_conversions: int = 0


@dataclass
class CivSessionConfig:
    white_control: str = "human"
    black_control: str = "hydro"
    search_mode: str = "time"
    search_depth: int = 2
    engine_time_limit: float = 0.001

    @classmethod
    def from_payload(cls, payload: dict[str, Any] | None) -> "CivSessionConfig":
        payload = payload or {}
        white_control = normalize_control(payload.get("white_control"), "human")
        black_control = normalize_control(payload.get("black_control"), "hydro")
        search_mode = "depth" if str(payload.get("search_mode", "time")).strip().lower() == "depth" else "time"
        search_depth = clamp_int(payload.get("search_depth"), 2, low=1, high=4)
        engine_time_limit = clamp_float(payload.get("engine_time_limit"), 0.001, low=0.0, high=30.0)
        return cls(
            white_control=white_control,
            black_control=black_control,
            search_mode=search_mode,
            search_depth=search_depth,
            engine_time_limit=engine_time_limit,
        )

    def for_turn(self, turn: str) -> str:
        return self.white_control if turn == "white" else self.black_control


class SearchTimeout(Exception):
    pass


class ChessCivController:
    def __init__(self) -> None:
        self.hydro = HydroChessBridge()
        self.config = CivSessionConfig()
        self.state = self._initial_state()
        self._hydro_eval_cache: dict[tuple[str, int], int] = {}
        self.hydro_turn_timers: dict[str, float | None] = {"white": None, "black": None}
        self._undo_stack: list[CivGameState] = []

    def new_game(self, config_payload: dict[str, Any] | None = None) -> dict[str, Any]:
        self.config = CivSessionConfig.from_payload(config_payload)
        self.state = self._initial_state()
        self.hydro_turn_timers = {"white": None, "black": None}
        self._undo_stack = []
        return self.payload()

    def payload(self) -> dict[str, Any]:
        self._refresh_active_boards(self.state)
        legal = self._legal_moves(self.state)
        engine_control = self.config.for_turn(self.state.turn)
        return {
            "board": self._board_payload(),
            "turn": self.state.turn,
            "status": self.state.status,
            "result": self.state.result,
            "moves": list(self.state.move_history),
            "position_history": list(self.state.position_history),
            "reserve_budget": self.state.reserve_budget,
            "arcade_score": self.state.arcade_score,
            "hydro_turn_timers": dict(self.hydro_turn_timers),
            "can_undo": bool(self._undo_stack),
            "legal_moves": self._legal_moves_payload(legal),
            "config": {
                "white_control": self.config.white_control,
                "black_control": self.config.black_control,
                "search_mode": self.config.search_mode,
                "search_depth": self.config.search_depth,
                "engine_time_limit": self.config.engine_time_limit,
            },
            "engine_control": engine_control,
            "awaiting_human": engine_control == "human" and self.state.result is None,
            "engines": {
                "available": list(ENGINE_OPTIONS),
            },
        }

    def play_move(self, move_text: str) -> dict[str, Any]:
        if self.state.result is not None:
            raise ValueError("The game is over. Start a new game.")
        if self.config.for_turn(self.state.turn) != "human":
            raise ValueError("It is not the human side's turn.")
        legal = self._legal_moves(self.state)
        move = self._parse_move(move_text)
        if move is None:
            raise ValueError("Invalid move format.")
        chosen = next((candidate for candidate in legal if candidate.uci() == move.uci()), None)
        if chosen is None:
            raise ValueError("Illegal move.")
        self._undo_stack.append(self._clone_state(self.state))
        self._apply_move(self.state, chosen)
        self._update_status(self.state)
        return self.payload()

    def undo(self) -> dict[str, Any]:
        if not self._undo_stack:
            raise ValueError("No moves to undo.")
        self.state = self._undo_stack.pop()
        if self._has_human_player():
            while self._undo_stack and self.config.for_turn(self.state.turn) != "human":
                self.state = self._undo_stack.pop()
        return self.payload()

    def autoplay(self, max_moves: int = 256) -> dict[str, Any]:
        moves_played = 0
        while self.state.result is None and self.config.for_turn(self.state.turn) != "human":
            if moves_played >= max_moves:
                raise ValueError("Autoplay move limit reached.")
            self.play_engine_turn()
            moves_played += 1
        return self.payload()

    def play_engine_turn(self) -> dict[str, Any]:
        if self.state.result is not None:
            return self.payload()
        controller = self.config.for_turn(self.state.turn)
        if controller == "human":
            raise ValueError("The current side is controlled by a human.")

        timer_color = self.state.turn if controller == "hydro" else None
        started = time.perf_counter() if timer_color is not None else 0.0
        legal = self._legal_moves(self.state)
        if not legal:
            self._update_status(self.state)
            if timer_color is not None:
                self.hydro_turn_timers[timer_color] = time.perf_counter() - started
            return self.payload()

        if controller == "local":
            move = self._choose_local_move(self.state, legal)
        elif controller == "hydro":
            undo_state = self._clone_state(self.state)
            move = self._choose_hydro_move(self.state, legal)
        else:
            raise ValueError(f"Unsupported controller: {controller}")

        if controller != "hydro":
            undo_state = self._clone_state(self.state)
        self._undo_stack.append(undo_state)
        self._apply_move(self.state, move)
        self._update_status(self.state)
        if timer_color is not None:
            self.hydro_turn_timers[timer_color] = time.perf_counter() - started
        return self.payload()

    def _choose_hydro_move(self, state: CivGameState, legal: list[CivMove]) -> CivMove:
        if len(legal) == 1:
            return legal[0]
        direct_move = self._resolve_direct_hydro_move(state, legal)
        if direct_move is not None:
            return direct_move
        self._record_hydro_illegal_move(state)

        self._hydro_eval_cache = {}
        deadline = None
        if self.config.search_mode == "time":
            deadline = time.perf_counter() + self.config.engine_time_limit
        try:
            scored: list[tuple[int, float, CivMove]] = []
            root_candidates = self._hydro_candidates(state, legal, depth_hint=self.config.search_depth)
            for index, move in enumerate(root_candidates):
                if deadline is not None and time.perf_counter() >= deadline:
                    raise SearchTimeout()
                preview = self._clone_state(state)
                self._apply_move(preview, move, record=False, spawn_black=False)
                preview_legal: list[CivMove] | None = None
                if deadline is None:
                    score = -self._search_with_hydro(
                        preview,
                        depth=max(0, self.config.search_depth - 1),
                        alpha=-MATE_SCORE,
                        beta=MATE_SCORE,
                        deadline=deadline,
                    )
                else:
                    remaining_candidates = max(1, len(root_candidates) - index)
                    remaining_time = max(0.001, deadline - time.perf_counter())
                    root_deadline = time.perf_counter() + max(0.001, remaining_time / remaining_candidates)
                    preview_legal = self._legal_moves(preview, engine_search=True)
                    score = -self._evaluate_with_hydro(preview, preview_legal, root_deadline)
                scored.append((score, random.random(), move))
        except (HydroChessError, SearchTimeout):
            if scored:
                scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
                return scored[0][2]
            return self._order_moves(state, legal)[0]
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return scored[0][2]

    def _resolve_direct_hydro_move(self, state: CivGameState, legal: list[CivMove]) -> CivMove | None:
        repetition_loss_moves = self._root_repetition_loss_moves(state, legal)
        try:
            result = self.hydro.best_move(
                state,
                self.config,
                forbidden_root_moves=(move.uci() for move in repetition_loss_moves),
            )
        except HydroChessError:
            return None
        move = next((candidate for candidate in legal if candidate.uci() == result.move_text), None)
        if move is not None and move.uci() in {candidate.uci() for candidate in repetition_loss_moves}:
            return None
        return move

    def _root_repetition_loss_moves(self, state: CivGameState, legal: list[CivMove]) -> list[CivMove]:
        if state.turn != "white":
            return []
        losing_moves: list[CivMove] = []
        for move in legal:
            if move.drop_piece is not None:
                continue
            preview = self._clone_state(state)
            self._apply_move(preview, move, record=False, spawn_black=False)
            self._resolve_post_move_state(preview)
            preview.position_history.append(self._serialize_position(preview))
            if self._is_white_repetition_loss(preview):
                losing_moves.append(move)
        if len(losing_moves) == len(legal):
            return []
        return losing_moves

    def _record_hydro_illegal_move(self, state: CivGameState) -> None:
        if state.move_history and state.move_history[-1] == "Hydro returned illegal move":
            return
        state.move_history.append("Hydro returned illegal move")

    def _has_human_player(self) -> bool:
        return self.config.white_control == "human" or self.config.black_control == "human"

    def _hydro_candidates(self, state: CivGameState, legal: list[CivMove], depth_hint: int) -> list[CivMove]:
        limit = 8 if depth_hint <= 1 else 6
        if self.config.search_mode == "time":
            active = [move for move in legal if self._is_active_move(state, move)]
            passive = [move for move in legal if move not in active]
            ordered_active = self._order_moves(state, active)
            ordered_passive = self._order_moves(state, passive)
            if active:
                return ordered_active + ordered_passive[:PASSIVE_HYDRO_CANDIDATE_LIMIT]
            return ordered_passive[: min(len(ordered_passive), PASSIVE_HYDRO_CANDIDATE_LIMIT)]
        if state.turn != "white":
            ordered = self._order_moves(state, legal)
            return ordered[: min(len(ordered), limit)]

        scored: list[tuple[int, float, CivMove]] = []
        for move in legal:
            preview = self._clone_state(state)
            self._apply_move(preview, move, record=False, spawn_black=False)
            self._resolve_post_move_state(preview)
            attack_bonus = 18 * self._king_ring_pressure(preview, "white")
            score = self._move_order_score(state, move)
            score += attack_bonus
            scored.append((score, random.random(), move))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [move for _, _, move in scored[: min(len(scored), limit)]]

    def _black_perspective_score(self, state: CivGameState, side_to_move_score: int) -> int:
        return side_to_move_score if state.turn == "black" else -side_to_move_score

    def _trace_terminal_result(self, state: CivGameState, legal: list[CivMove]) -> str | None:
        if self._is_white_repetition_loss(state):
            return "White loses by repetition."
        if legal:
            return None
        side = "White" if state.turn == "white" else "Black"
        if self._in_check(state, state.turn):
            return f"{side} is checkmated."
        return f"{side} has no legal moves."

    def _choose_local_move(self, state: CivGameState, legal: list[CivMove]) -> CivMove:
        scored: list[tuple[int, float, CivMove]] = []
        deadline = None
        if self.config.search_mode == "time":
            deadline = time.perf_counter() + self.config.engine_time_limit
        try:
            for move in legal:
                preview = self._clone_state(state)
                self._apply_move(preview, move, record=False, spawn_black=False)
                self._resolve_post_move_state(preview)
                score = -self._search(
                    preview,
                    depth=max(0, self.config.search_depth - 1),
                    alpha=-MATE_SCORE,
                    beta=MATE_SCORE,
                    deadline=deadline,
                )
                scored.append((score, random.random(), move))
        except SearchTimeout:
            return random.choice(legal)
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        if deadline is None:
            return scored[0][2]

        best_move = scored[0][2]
        best_score = scored[0][0]
        depth = self.config.search_depth + 1
        while time.perf_counter() < deadline:
            improved: list[tuple[int, float, CivMove]] = []
            try:
                for _, _, move in scored:
                    preview = self._clone_state(state)
                    self._apply_move(preview, move, record=False, spawn_black=False)
                    self._resolve_post_move_state(preview)
                    score = -self._search(
                        preview,
                        depth=max(0, depth - 1),
                        alpha=-MATE_SCORE,
                        beta=MATE_SCORE,
                        deadline=deadline,
                    )
                    improved.append((score, random.random(), move))
            except SearchTimeout:
                break
            improved.sort(key=lambda item: (item[0], item[1]), reverse=True)
            best_score, _, best_move = improved[0]
            scored = improved
            depth += 1
        return best_move

    def _search(
        self,
        state: CivGameState,
        depth: int,
        alpha: int,
        beta: int,
        deadline: float | None,
    ) -> int:
        if deadline is not None and time.perf_counter() >= deadline:
            raise SearchTimeout()

        legal = self._legal_moves(state, engine_search=True)
        if depth <= 0 or not legal:
            return self._evaluate(state, legal)

        best = -MATE_SCORE
        ordered = self._order_moves(state, legal)
        for move in ordered:
            preview = self._clone_state(state)
            self._apply_move(preview, move, record=False, spawn_black=False)
            self._resolve_post_move_state(preview)
            score = -self._search(preview, depth - 1, -beta, -alpha, deadline)
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        return best

    def _search_with_hydro(
        self,
        state: CivGameState,
        depth: int,
        alpha: int,
        beta: int,
        deadline: float | None,
    ) -> int:
        if deadline is not None and time.perf_counter() >= deadline:
            raise SearchTimeout()

        legal = self._legal_moves(state, engine_search=True)
        if depth <= 0 or not legal:
            return self._evaluate_with_hydro(state, legal, deadline)

        best = -MATE_SCORE
        ordered = self._hydro_candidates(state, legal, depth)
        for move in ordered:
            preview = self._clone_state(state)
            self._apply_move(preview, move, record=False, spawn_black=False)
            self._resolve_post_move_state(preview)
            score = -self._search_with_hydro(preview, depth - 1, -beta, -alpha, deadline)
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break
        return best

    def _order_moves(self, state: CivGameState, legal: list[CivMove]) -> list[CivMove]:
        return sorted(legal, key=lambda move: self._move_order_score(state, move), reverse=True)

    def _is_active_move(self, state: CivGameState, move: CivMove) -> bool:
        captured = state.pieces.get(move.to_square)
        if captured is not None and piece_color(captured) != state.turn:
            return True
        if move.drop_piece is not None:
            return self._drop_attacks_black_piece(state, move.to_square, move.drop_piece)
        mover = move.drop_piece if move.drop_piece is not None else state.pieces[move.from_square]
        preview = self._clone_state(state)
        self._apply_move(preview, move, record=False, spawn_black=False)
        enemy = "black" if state.turn == "white" else "white"
        if self._in_check(preview, enemy):
            return True
        return self._best_attacked_enemy_piece_value(preview, move.to_square, mover) > 0

    def _move_order_score(self, state: CivGameState, move: CivMove) -> int:
        captured = state.pieces.get(move.to_square)
        capture_score = PIECE_VALUES.get(captured.upper(), 0) if captured else 0
        if move.drop_piece is not None:
            mover_score = PIECE_VALUES.get(move.drop_piece.upper(), 0)
            return capture_score * 10 + mover_score * 2
        mover = state.pieces[move.from_square]
        mover_score = PIECE_VALUES.get(mover.upper(), 0)
        score = capture_score * 12 - mover_score
        mover_color = piece_color(mover)
        enemy = "black" if mover_color == "white" else "white"
        if self._is_attacked(state, move.from_square, enemy):
            preview = self._clone_state(state)
            self._apply_move(preview, move, record=False, spawn_black=False)
            if not self._is_attacked(preview, move.to_square, enemy):
                score += mover_score * 8
        if captured is None:
            if mover.upper() == "P":
                score -= 250
            preview = self._clone_state(state)
            self._apply_move(preview, move, record=False, spawn_black=False)
            attack_value = self._best_attacked_enemy_piece_value(preview, move.to_square, mover)
            score += attack_value * 3
            if self._is_attacked(preview, move.to_square, enemy):
                score -= mover_score * 20
        return score

    def _best_attacked_enemy_piece_value(self, state: CivGameState, source: tuple[int, int], piece: str) -> int:
        best = self._best_attacked_enemy_piece(state, source, piece)
        return PIECE_VALUES.get(best[1].upper(), 0) if best is not None else 0

    def _best_attacked_enemy_piece(
        self,
        state: CivGameState,
        source: tuple[int, int],
        piece: str,
    ) -> tuple[tuple[int, int], str] | None:
        best: tuple[int, tuple[int, int], str] | None = None
        for target, occupant in state.pieces.items():
            if (
                piece_color(occupant) == piece_color(piece)
                or occupant.upper() == "K"
                or not self._attacks_square(state, source, piece, target)
            ):
                continue
            value = PIECE_VALUES.get(occupant.upper(), 0)
            if best is None or value > best[0]:
                best = (value, target, occupant)
        if best is None:
            return None
        return best[1], best[2]

    def _move_sentence(self, state: CivGameState, move: CivMove) -> str:
        mover = move.drop_piece if move.drop_piece is not None else state.pieces.get(move.from_square)
        if mover is None:
            return f"Unknown move to {square_name(*move.to_square)}."
        actor = self._piece_phrase(mover)
        captured = state.pieces.get(move.to_square)
        target_name = square_name(*move.to_square)
        if captured is not None and piece_color(captured) != piece_color(mover):
            verb = "placed on" if move.drop_piece is not None else "capture"
            if move.drop_piece is not None:
                return f"{actor.capitalize()} can be {verb} {target_name}, capturing {self._piece_phrase(captured)}."
            return f"{actor.capitalize()} can {verb} {self._piece_phrase(captured)}."

        preview = self._clone_state(state)
        self._apply_move(preview, move, record=False, spawn_black=False)
        enemy = "black" if piece_color(mover) == "white" else "white"
        if self._in_check(preview, enemy):
            if move.drop_piece is not None:
                return f"{actor.capitalize()} can be placed on {target_name} to give check."
            return f"{actor.capitalize()} can move to {target_name} to give check."

        threat = self._best_attacked_enemy_piece(preview, move.to_square, mover)
        if threat is not None:
            threat_phrase = self._piece_phrase(threat[1], newly_spawned=threat[0] not in state.pieces)
            if move.drop_piece is not None:
                return f"{actor.capitalize()} can be placed on {target_name} to attack {threat_phrase}."
            return f"{actor.capitalize()} can attack {threat_phrase}."

        if move.drop_piece is not None:
            return f"{actor.capitalize()} can be placed on {target_name}."
        return f"{actor.capitalize()} can move to {target_name}."

    def _piece_phrase(self, piece: str, *, newly_spawned: bool = False) -> str:
        name = PIECE_NAMES.get(piece.upper(), "piece")
        if newly_spawned:
            color = "white" if piece.isupper() else "black"
            return f"a newly spawned {color} {name}"
        if piece.islower():
            return f"my {name}"
        return f"White's {name}"

    def _evaluate(self, state: CivGameState, legal: list[CivMove] | None = None) -> int:
        if self._is_white_repetition_loss(state):
            return -MATE_SCORE if state.turn == "white" else MATE_SCORE
        legal = legal if legal is not None else self._legal_moves(state)
        if not legal:
            if self._in_check(state, state.turn):
                return -MATE_SCORE
            if state.turn == "black" and not self._has_color_pieces(state, "black"):
                score = self._static_evaluation_score(state)
                return -score
            return 0

        score = self._static_evaluation_score(state)
        return score if state.turn == "white" else -score

    def _static_evaluation_score(self, state: CivGameState) -> int:
        score = 0
        for piece in state.pieces.values():
            value = PIECE_VALUES.get(piece.upper(), 0)
            sign = 1 if piece.isupper() else -1
            score += sign * value
        score += self._attacked_piece_balance(state)
        score += 4 * (self._mobility_count(state, "white") - self._mobility_count(state, "black"))
        score += 18 * (self._king_ring_pressure(state, "white") - self._king_ring_pressure(state, "black"))
        score += 320 * max(0, self._king_count(state, "white") - 1)
        score -= 220 * self._king_count(state, "black")
        return score

    def _evaluate_with_hydro(
        self,
        state: CivGameState,
        legal: list[CivMove] | None = None,
        deadline: float | None = None,
    ) -> int:
        if self._is_white_repetition_loss(state):
            return -MATE_SCORE if state.turn == "white" else MATE_SCORE
        legal = legal if legal is not None else self._legal_moves(state)
        if not legal:
            if self._in_check(state, state.turn):
                return -MATE_SCORE
            if state.turn == "black" and not self._has_color_pieces(state, "black"):
                return self._evaluate(state, legal)
            return 0
        if deadline is not None and time.perf_counter() >= deadline:
            raise SearchTimeout()

        if not self._has_color_pieces(state, "black"):
            hydro_score = self._evaluate(state, legal)
            if state.reserve_budget:
                hydro_score += (state.reserve_budget * 100) if state.turn == "white" else -(state.reserve_budget * 100)
            return hydro_score

        depth_hint = 1 if self.config.search_mode == "time" else min(2, max(1, self.config.search_depth))
        cache_key = (self.hydro.serialize_state(state), depth_hint)
        cached = self._hydro_eval_cache.get(cache_key)
        if cached is not None:
            return cached

        time_ms_override = None
        if self.config.search_mode == "time":
            if deadline is None:
                time_ms_override = max(1, int(self.config.engine_time_limit * 1000))
            else:
                remaining_ms = int((deadline - time.perf_counter()) * 1000)
                if remaining_ms <= 0:
                    raise SearchTimeout()
                time_ms_override = max(1, remaining_ms)
        result = self.hydro.analyze_state(
            state,
            self.config,
            depth_override=depth_hint,
            time_ms_override=time_ms_override,
        )
        hydro_score = result.eval_cp if result.eval_cp is not None else self._evaluate(state, legal)

        if state.reserve_budget:
            hydro_score += (state.reserve_budget * 100) if state.turn == "white" else -(state.reserve_budget * 100)

        self._hydro_eval_cache[cache_key] = hydro_score
        return hydro_score

    def _mobility_count(self, state: CivGameState, color: str) -> int:
        probe = self._clone_state(state)
        probe.turn = color
        return len(self._legal_moves(probe))

    def _attacked_piece_balance(self, state: CivGameState) -> int:
        score = 0
        for square, piece in state.pieces.items():
            if piece.upper() == "K":
                continue
            value = PIECE_VALUES.get(piece.upper(), 0)
            if value <= 0:
                continue
            color = piece_color(piece)
            enemy = "black" if color == "white" else "white"
            if self._is_attacked(state, square, enemy):
                penalty = value * ATTACKED_PIECE_PENALTY_NUMERATOR // ATTACKED_PIECE_PENALTY_DENOMINATOR
                score += -penalty if color == "white" else penalty
        return score

    def _king_ring_pressure(self, state: CivGameState, attacker: str) -> int:
        defender_kings = self._king_squares(state, "black" if attacker == "white" else "white")
        if not defender_kings:
            return 9
        pressure = 0
        for defender_king in defender_kings:
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    if self._is_attacked(state, (defender_king[0] + dx, defender_king[1] + dy), attacker):
                        pressure += 1
        return pressure

    def _black_material_total(self, state: CivGameState) -> int:
        return sum(
            PIECE_VALUES.get(piece.upper(), 0)
            for piece in state.pieces.values()
            if piece.islower()
        )

    def _expected_spawn_on_entry_material(self, state: CivGameState) -> int:
        pending = {
            board for board in state.discovered_boards
            if board not in state.spawned_black_boards
        }
        if not pending:
            return 0

        enterable: set[tuple[int, int]] = set()
        for square, piece in state.pieces.items():
            if not piece.isupper():
                continue
            for target in self._theoretical_targets(state, square, piece):
                board = board_key_for_square(*target)
                if board in pending:
                    enterable.add(board)

        return sum(
            expected_black_spawn_material(state.board_spawn_budgets.get(board, 0))
            for board in enterable
        )

    def _initial_state(self) -> CivGameState:
        pieces: dict[tuple[int, int], str] = {}
        back_rank = "RNBQKBNR"
        pawn_rank = "PPPPPPPP"
        for file_index, piece in enumerate(back_rank):
            pieces[(file_index, 0)] = piece
        for file_index, piece in enumerate(pawn_rank):
            pieces[(file_index, 1)] = piece
        state = CivGameState(
            pieces=pieces,
            active_boards={(0, 0)},
            discovered_boards=[(0, 0)],
            spawned_black_boards={(0, 0)},
            board_spawn_budgets={(0, 0): 0},
            reserve_budget=0,
            arcade_score=0,
            random_seed=random.getrandbits(64),
        )
        self._refresh_active_boards(state)
        state.position_history.append(self._serialize_position(state))
        self._update_status(state)
        return state

    def _board_payload(self) -> dict[str, Any]:
        boards = []
        for board_x, board_y in sorted(self.state.active_boards, key=lambda item: (item[1], item[0])):
            squares = []
            origin_x = board_x * BOARD_SIZE
            origin_y = board_y * BOARD_SIZE
            for local_rank in range(BOARD_SIZE - 1, -1, -1):
                for local_file in range(BOARD_SIZE):
                    x = origin_x + local_file
                    y = origin_y + local_rank
                    coord = (x, y)
                    piece = self.state.pieces.get(coord)
                    squares.append(
                        {
                            "name": square_name(x, y),
                            "piece": piece,
                            "glyph": PIECE_GLYPHS.get(piece, ""),
                            "x": x,
                            "y": y,
                            "local_file": local_file,
                            "local_rank": local_rank,
                            "board_x": board_x,
                            "board_y": board_y,
                            "dark": (local_file + local_rank) % 2 == 1,
                        }
                    )
            boards.append(
                {
                    "key": f"{board_x},{board_y}",
                    "origin": {"x": origin_x, "y": origin_y},
                    "squares": squares,
                }
            )
        return {"boards": boards, "position": self.state.position_history[-1]}

    def _refresh_active_boards(self, state: CivGameState) -> None:
        active = set(state.active_boards)
        for square in state.pieces:
            active.add(board_key_for_square(*square))
        discovered = set(state.discovered_boards)
        candidate_boards: set[tuple[int, int]] = set()
        for square, piece in state.pieces.items():
            if not piece.isupper():
                continue
            for target in self._theoretical_targets(state, square, piece):
                candidate_boards.add(board_key_for_square(*target))
        new_boards = sorted(
            candidate_boards - discovered,
            key=lambda board: (abs(board[0]) + abs(board[1]), board[1], board[0]),
        )
        for board in new_boards:
            state.discovered_boards.append(board)
            state.board_spawn_budgets[board] = len(state.discovered_boards) - 1
            discovered.add(board)
        active.update(discovered)
        state.active_boards = active

    def _spawn_black_board_if_needed(self, state: CivGameState, board: tuple[int, int], trigger_piece: str) -> None:
        if trigger_piece != "white" or board in state.spawned_black_boards:
            return
        material_budget = state.board_spawn_budgets.get(board, 0)
        self._populate_black_board(state, board, material_budget)
        state.spawned_black_boards.add(board)

    def _populate_black_board(
        self,
        state: CivGameState,
        board: tuple[int, int],
        material_budget: int,
    ) -> None:
        if board == (0, 0) or material_budget <= 0:
            return
        origin_x = board[0] * BOARD_SIZE
        origin_y = board[1] * BOARD_SIZE
        available = [
            (origin_x + file_index, origin_y + rank_index)
            for rank_index in range(BOARD_SIZE)
            for file_index in range(BOARD_SIZE)
            if (origin_x + file_index, origin_y + rank_index) not in state.pieces
        ]
        if not available:
            return
        seed = (
            state.random_seed
            ^ (board[0] * 1_000_003)
            ^ (board[1] * 9_176)
            ^ (material_budget * 97_531)
        )
        rng = random.Random(seed)
        rng.shuffle(available)
        discovery_index = state.board_spawn_budgets.get(board, 0) + 1
        if discovery_index % 10 == 0 and available:
            state.pieces[available.pop()] = "k"
        planned_pieces = self._random_black_material(material_budget, rng)
        for square, piece in zip(available, planned_pieces):
            state.pieces[square] = piece

    def _random_black_material(self, budget: int, rng: random.Random) -> list[str]:
        pieces: list[str] = []
        remaining = budget
        while remaining > 0:
            candidates = [
                piece
                for piece, value in BLACK_SPAWN_PIECE_VALUES.items()
                if value <= remaining
            ]
            if not candidates:
                break
            piece = rng.choice(candidates)
            pieces.append(piece)
            remaining -= BLACK_SPAWN_PIECE_VALUES[piece]
        rng.shuffle(pieces)
        return pieces

    def _legal_moves_payload(self, legal_moves: list[CivMove]) -> dict[str, list[dict[str, Any]]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for move in legal_moves:
            key = f"drop:{move.drop_piece}" if move.drop_piece is not None else square_name(*move.from_square)
            grouped.setdefault(key, []).append({"uci": move.uci(), "to": square_name(*move.to_square)})
        return grouped

    def _parse_move(self, move_text: str) -> CivMove | None:
        text = str(move_text or "").strip()
        drop_match = DROP_PATTERN.fullmatch(text)
        if drop_match:
            return CivMove(
                None,
                (int(drop_match.group(2)), int(drop_match.group(3))),
                drop_piece=drop_match.group(1),
            )
        match = MOVE_PATTERN.fullmatch(text)
        if not match:
            return None
        return CivMove(
            (int(match.group(1)), int(match.group(2))),
            (int(match.group(3)), int(match.group(4))),
        )

    def _legal_moves(self, state: CivGameState, *, engine_search: bool = False) -> list[CivMove]:
        color = state.turn
        enemy = "black" if color == "white" else "white"
        needs_self_check_filter = self._has_color_pieces(state, enemy)
        currently_in_check = self._in_check(state, color) if needs_self_check_filter else False
        legal: list[CivMove] = []
        for square, piece in state.pieces.items():
            if piece_color(piece) != color:
                continue
            for move in self._pseudo_moves_for_piece(state, square, piece):
                if not needs_self_check_filter:
                    legal.append(move)
                    continue
                preview = self._clone_state(state)
                self._apply_move(preview, move, record=False, spawn_black=False)
                if not self._in_check(preview, color):
                    legal.append(move)
        if color == "white":
            for move in self._drop_moves(state, tactical_only=engine_search and not currently_in_check):
                if not needs_self_check_filter:
                    legal.append(move)
                    continue
                if not currently_in_check:
                    legal.append(move)
                    continue
                preview = self._clone_state(state)
                self._apply_move(preview, move, record=False, spawn_black=False)
                if not self._in_check(preview, color):
                    legal.append(move)
        return legal

    def _drop_moves(self, state: CivGameState, *, tactical_only: bool = False) -> list[CivMove]:
        if tactical_only:
            return self._tactical_drop_moves(state)
        moves: list[CivMove] = []
        for piece in ("P", "N", "B", "R", "Q"):
            if state.reserve_budget < ARCADE_PIECE_VALUES[piece]:
                continue
            for board_x, board_y in state.discovered_boards:
                origin_x = board_x * BOARD_SIZE
                origin_y = board_y * BOARD_SIZE
                for rank_index in range(BOARD_SIZE):
                    for file_index in range(BOARD_SIZE):
                        target = (origin_x + file_index, origin_y + rank_index)
                        if target not in state.pieces and (
                            not tactical_only or self._drop_attacks_black_piece(state, target, piece)
                        ):
                            moves.append(CivMove(None, target, drop_piece=piece))
        return moves

    def _tactical_drop_moves(self, state: CivGameState) -> list[CivMove]:
        moves: dict[tuple[str, tuple[int, int]], CivMove] = {}
        discovered = set(state.discovered_boards)
        affordable = {
            piece
            for piece in ("P", "N", "B", "R", "Q")
            if state.reserve_budget >= ARCADE_PIECE_VALUES[piece]
        }
        if not affordable:
            return []
        for target, occupant in state.pieces.items():
            if not occupant.islower():
                continue
            for piece in affordable:
                for source in self._drop_attack_sources(state, target, piece):
                    if source in state.pieces or board_key_for_square(*source) not in discovered:
                        continue
                    key = (piece, source)
                    moves[key] = CivMove(None, source, drop_piece=piece)
        return list(moves.values())

    def _drop_attack_sources(self, state: CivGameState, target: tuple[int, int], piece: str) -> list[tuple[int, int]]:
        x, y = target
        kind = piece.upper()
        sources: list[tuple[int, int]] = []
        if kind == "P":
            return [(x + dx, y + dy) for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1))]
        if kind == "N":
            return [
                (x + dx, y + dy)
                for dx, dy in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
            ]
        directions: list[tuple[int, int]] = []
        if kind in {"B", "Q"}:
            directions.extend(((1, 1), (1, -1), (-1, 1), (-1, -1)))
        if kind in {"R", "Q"}:
            directions.extend(((1, 0), (-1, 0), (0, 1), (0, -1)))
        for dx, dy in directions:
            for step in range(1, MAX_RANGED_STEPS + 1):
                source = (x + dx * step, y + dy * step)
                if source in state.pieces:
                    break
                sources.append(source)
        return sources

    def _drop_attacks_black_piece(self, state: CivGameState, target: tuple[int, int], piece: str) -> bool:
        return any(
            occupant.islower() and self._attacks_square_from_drop(state, target, piece, square)
            for square, occupant in state.pieces.items()
        )

    def _attacks_square_from_drop(
        self,
        state: CivGameState,
        source: tuple[int, int],
        piece: str,
        target: tuple[int, int],
    ) -> bool:
        sx, sy = source
        tx, ty = target
        dx = tx - sx
        dy = ty - sy
        kind = piece.upper()
        if kind == "P":
            return abs(dx) == 1 and abs(dy) == 1
        if kind == "N":
            return (abs(dx), abs(dy)) in {(1, 2), (2, 1)}
        if kind == "B":
            return abs(dx) == abs(dy) and self._clear_path(state, source, target)
        if kind == "R":
            return (dx == 0 or dy == 0) and self._clear_path(state, source, target)
        if kind == "Q":
            return ((dx == 0 or dy == 0) or abs(dx) == abs(dy)) and self._clear_path(state, source, target)
        return False

    def _pseudo_moves_for_piece(self, state: CivGameState, square: tuple[int, int], piece: str) -> list[CivMove]:
        x, y = square
        kind = piece.upper()
        moves: list[CivMove] = []
        if kind == "P":
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                one_step = (x + dx, y + dy)
                if self._is_spawned_board_square(state, one_step) and one_step not in state.pieces:
                    moves.append(CivMove(square, one_step))
                    two_step = (x + 2 * dx, y + 2 * dy)
                    if (
                        not self._pawn_has_moved(state, square)
                        and self._is_spawned_board_square(state, two_step)
                        and two_step not in state.pieces
                    ):
                        moves.append(CivMove(square, two_step))
            for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                target = (x + dx, y + dy)
                occupant = state.pieces.get(target)
                if (
                    occupant is not None
                    and self._is_spawned_board_square(state, target)
                    and piece_color(occupant) != piece_color(piece)
                    and occupant.upper() != "K"
                ):
                    moves.append(CivMove(square, target))
            return moves
        if kind == "N":
            for dx, dy in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)):
                target = (x + dx, y + dy)
                if self._can_land(state, target, piece):
                    moves.append(CivMove(square, target))
            return moves
        if kind == "K":
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx == 0 and dy == 0:
                        continue
                    target = (x + dx, y + dy)
                    if self._same_board(square, target) and self._can_land(state, target, piece):
                        moves.append(CivMove(square, target))
            return moves
        directions: list[tuple[int, int]] = []
        if kind in {"B", "Q"}:
            directions.extend(((1, 1), (1, -1), (-1, 1), (-1, -1)))
        if kind in {"R", "Q"}:
            directions.extend(((1, 0), (-1, 0), (0, 1), (0, -1)))
        for dx, dy in directions:
            cx, cy = x + dx, y + dy
            steps = 1
            while steps <= MAX_RANGED_STEPS:
                if not self._is_spawned_board_square(state, (cx, cy)):
                    break
                occupant = state.pieces.get((cx, cy))
                if occupant is None:
                    moves.append(CivMove(square, (cx, cy)))
                else:
                    if piece_color(occupant) != piece_color(piece):
                        moves.append(CivMove(square, (cx, cy)))
                    break
                cx += dx
                cy += dy
                steps += 1
        return moves

    def _theoretical_targets(self, state: CivGameState, square: tuple[int, int], piece: str) -> set[tuple[int, int]]:
        x, y = square
        kind = piece.upper()
        targets: set[tuple[int, int]] = set()
        if kind == "P":
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                targets.add((x + dx, y + dy))
                if not self._pawn_has_moved(state, square):
                    targets.add((x + 2 * dx, y + 2 * dy))
            for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                targets.add((x + dx, y + dy))
            return targets
        if kind == "N":
            for dx, dy in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)):
                targets.add((x + dx, y + dy))
            return targets
        if kind == "K":
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    if dx != 0 or dy != 0:
                        target = (x + dx, y + dy)
                        if self._same_board(square, target):
                            targets.add(target)
            return targets
        directions: list[tuple[int, int]] = []
        if kind in {"B", "Q"}:
            directions.extend(((1, 1), (1, -1), (-1, 1), (-1, -1)))
        if kind in {"R", "Q"}:
            directions.extend(((1, 0), (-1, 0), (0, 1), (0, -1)))
        for dx, dy in directions:
            for step in range(1, MAX_RANGED_STEPS + 1):
                targets.add((x + dx * step, y + dy * step))
        return targets

    def _can_land(self, state: CivGameState, target: tuple[int, int], piece: str) -> bool:
        if not self._is_spawned_board_square(state, target):
            return False
        occupant = state.pieces.get(target)
        return occupant is None or (piece_color(occupant) != piece_color(piece) and occupant.upper() != "K")

    def _is_spawned_board_square(self, state: CivGameState, square: tuple[int, int]) -> bool:
        board = board_key_for_square(*square)
        return board in state.active_boards or board in state.discovered_boards

    def _apply_move(
        self,
        state: CivGameState,
        move: CivMove,
        *,
        record: bool = True,
        spawn_black: bool = True,
    ) -> None:
        notation = self._notation(state, move) if record else ""
        if move.drop_piece is not None:
            piece = move.drop_piece
            drop_cost = ARCADE_PIECE_VALUES[piece]
            if state.reserve_budget < drop_cost:
                raise ValueError(f"Not enough reserve budget for {piece}.")
            if move.to_square in state.pieces:
                raise ValueError("Drop target square is occupied.")
            state.reserve_budget -= drop_cost
            state.pieces[move.to_square] = piece
            if piece == "P":
                state.moved_pawns.add(move.to_square)
            moved_piece_color = "white"
        else:
            piece = state.pieces.pop(move.from_square)
            captured = state.pieces.pop(move.to_square, None)
            state.moved_pawns.discard(move.from_square)
            if captured is not None and captured.upper() == "P":
                state.moved_pawns.discard(move.to_square)
            if captured is not None and captured.islower():
                state.reserve_budget += ARCADE_PIECE_VALUES.get(captured.upper(), 0) + self._white_budget_bonus(state)
            if captured is not None:
                self._update_arcade_score(state, piece, captured)
            state.pieces[move.to_square] = piece
            if piece.upper() == "P":
                state.moved_pawns.add(move.to_square)
            moved_piece_color = piece_color(piece)
        if spawn_black:
            self._spawn_black_board_if_needed(state, board_key_for_square(*move.to_square), moved_piece_color)
        state.turn = "black" if state.turn == "white" else "white"
        if record:
            self._refresh_active_boards(state)
            state.position_history.append(self._serialize_position(state))
            state.move_history.append(notation)

    def _notation(self, state: CivGameState, move: CivMove) -> str:
        piece = move.drop_piece if move.drop_piece is not None else state.pieces.get(move.from_square)
        if piece is None:
            return move.uci()
        color = "W" if piece.isupper() else "B"
        piece_name = piece.upper()
        captured = state.pieces.get(move.to_square)
        target_name = self._square_label(move.to_square)
        suffix = self._notation_check_suffix(state, move, piece)
        if move.drop_piece is not None:
            return f"{color}{piece_name} @ {target_name}{suffix}"
        source_name = self._square_label(move.from_square)
        if captured is not None and piece_color(captured) != piece_color(piece):
            captured_color = "W" if captured.isupper() else "B"
            captured_name = captured.upper()
            return f"{color}{piece_name} {source_name} x {captured_color}{captured_name} {target_name}{suffix}"
        return f"{color}{piece_name} {source_name} -> {target_name}{suffix}"

    def _notation_check_suffix(self, state: CivGameState, move: CivMove, piece: str) -> str:
        preview = self._clone_state(state)
        self._apply_move(preview, move, record=False, spawn_black=False)
        enemy = "black" if piece_color(piece) == "white" else "white"
        legal = self._legal_moves(preview, engine_search=True)
        if not legal and self._in_check(preview, enemy):
            return "#"
        if self._in_check(preview, enemy):
            return "+"
        return ""

    def _square_label(self, square: tuple[int, int] | None) -> str:
        if square is None:
            return "unknown square"
        x, y = square
        return f"({x}, {y})"

    def _in_check(self, state: CivGameState, color: str) -> bool:
        enemy = "black" if color == "white" else "white"
        return any(self._is_attacked(state, king_square, enemy) for king_square in self._king_squares(state, color))

    def _king_squares(self, state: CivGameState, color: str) -> list[tuple[int, int]]:
        king_piece = "K" if color == "white" else "k"
        return [square for square, piece in state.pieces.items() if piece == king_piece]

    def _is_attacked(self, state: CivGameState, square: tuple[int, int], by_color: str) -> bool:
        x, y = square
        for dx, dy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            piece = state.pieces.get((x + dx, y + dy))
            if piece and piece.upper() == "P" and piece_color(piece) == by_color:
                return True

        for dx, dy in ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)):
            piece = state.pieces.get((x + dx, y + dy))
            if piece and piece.upper() == "N" and piece_color(piece) == by_color:
                return True

        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                source = (x + dx, y + dy)
                piece = state.pieces.get(source)
                if piece and piece.upper() == "K" and piece_color(piece) == by_color and self._same_board(source, square):
                    return True

        for dx, dy, attackers in (
            (1, 0, {"R", "Q"}),
            (-1, 0, {"R", "Q"}),
            (0, 1, {"R", "Q"}),
            (0, -1, {"R", "Q"}),
            (1, 1, {"B", "Q"}),
            (1, -1, {"B", "Q"}),
            (-1, 1, {"B", "Q"}),
            (-1, -1, {"B", "Q"}),
        ):
            for step in range(1, MAX_RANGED_STEPS + 1):
                piece = state.pieces.get((x + dx * step, y + dy * step))
                if piece is None:
                    continue
                if piece_color(piece) == by_color and piece.upper() in attackers:
                    return True
                break
        return False

    def _attacks_square(
        self,
        state: CivGameState,
        source: tuple[int, int],
        piece: str,
        target: tuple[int, int],
    ) -> bool:
        sx, sy = source
        tx, ty = target
        dx = tx - sx
        dy = ty - sy
        kind = piece.upper()
        if kind == "P":
            return abs(dx) == 1 and abs(dy) == 1
        if kind == "N":
            return (abs(dx), abs(dy)) in {(1, 2), (2, 1)}
        if kind == "K":
            return max(abs(dx), abs(dy)) == 1 and self._same_board(source, target)
        if kind == "B":
            return abs(dx) == abs(dy) and self._clear_path(state, source, target)
        if kind == "R":
            return (dx == 0 or dy == 0) and self._clear_path(state, source, target)
        if kind == "Q":
            return ((dx == 0 or dy == 0) or abs(dx) == abs(dy)) and self._clear_path(state, source, target)
        return False

    def _clear_path(self, state: CivGameState, source: tuple[int, int], target: tuple[int, int]) -> bool:
        sx, sy = source
        tx, ty = target
        step_x = 0 if tx == sx else (1 if tx > sx else -1)
        step_y = 0 if ty == sy else (1 if ty > sy else -1)
        if max(abs(tx - sx), abs(ty - sy)) > MAX_RANGED_STEPS:
            return False
        cx, cy = sx + step_x, sy + step_y
        while (cx, cy) != (tx, ty):
            if (cx, cy) in state.pieces:
                return False
            cx += step_x
            cy += step_y
        return True

    def _clone_state(self, state: CivGameState) -> CivGameState:
        return CivGameState(
            pieces=dict(state.pieces),
            active_boards=set(state.active_boards),
            discovered_boards=list(state.discovered_boards),
            spawned_black_boards=set(state.spawned_black_boards),
            board_spawn_budgets=dict(state.board_spawn_budgets),
            reserve_budget=state.reserve_budget,
            moved_pawns=set(state.moved_pawns),
            arcade_score=state.arcade_score,
            random_seed=state.random_seed,
            turn=state.turn,
            move_history=list(state.move_history),
            position_history=list(state.position_history),
            status=state.status,
            result=state.result,
            last_conversions=state.last_conversions,
        )

    def _same_board(self, source: tuple[int, int], target: tuple[int, int]) -> bool:
        return board_key_for_square(*source) == board_key_for_square(*target)

    def _update_arcade_score(self, state: CivGameState, mover: str, captured: str) -> None:
        value = ARCADE_PIECE_VALUES.get(captured.upper(), 0)
        if value <= 0:
            return
        mover_color = piece_color(mover)
        captured_color = piece_color(captured)
        if mover_color == "white" and captured_color == "black":
            state.arcade_score += 10 * value
        elif mover_color == "black" and captured_color == "white":
            state.arcade_score -= 20 * value

    def _pawn_has_moved(self, state: CivGameState, square: tuple[int, int]) -> bool:
        return square in state.moved_pawns

    def _has_color_pieces(self, state: CivGameState, color: str) -> bool:
        return any(piece_color(piece) == color for piece in state.pieces.values())

    def _king_count(self, state: CivGameState, color: str) -> int:
        return len(self._king_squares(state, color))

    def _white_budget_bonus(self, state: CivGameState) -> int:
        return max(0, self._king_count(state, "white") - 1)

    def _can_save_king(self, state: CivGameState, color: str, king_square: tuple[int, int]) -> bool:
        probe = self._clone_state(state)
        probe.turn = color
        enemy = "black" if color == "white" else "white"
        king_symbol = "K" if color == "white" else "k"
        for move in self._legal_moves(probe):
            preview = self._clone_state(probe)
            self._apply_move(preview, move, record=False, spawn_black=False)
            saved_square = move.to_square if move.from_square == king_square else king_square
            if preview.pieces.get(saved_square) == king_symbol and not self._is_attacked(preview, saved_square, enemy):
                return True
        return False

    def _is_specific_king_checkmated(self, state: CivGameState, color: str, king_square: tuple[int, int]) -> bool:
        enemy = "black" if color == "white" else "white"
        return self._is_attacked(state, king_square, enemy) and not self._can_save_king(state, color, king_square)

    def _resolve_post_move_state(self, state: CivGameState) -> int:
        total_conversions = 0
        while True:
            doomed = [
                square
                for square in self._king_squares(state, "black")
                if self._is_specific_king_checkmated(state, "black", square)
            ]
            if not doomed:
                break
            for square in doomed:
                if state.pieces.get(square) == "k":
                    state.pieces[square] = "K"
            total_conversions += len(doomed)

        if total_conversions:
            state.arcade_score += 1000 * total_conversions
            state.last_conversions += total_conversions
            self._refresh_active_boards(state)
            if state.position_history:
                state.position_history[-1] = self._serialize_position(state)
        return total_conversions

    def _is_white_repetition_loss(self, state: CivGameState) -> bool:
        current = self._serialize_repetition_position(state)
        count = state.position_history.count(current)
        if (
            (state.turn == "black" and not self._has_color_pieces(state, "black"))
            or not state.position_history
            or state.position_history[-1] != current
        ):
            count += 1
        return count >= 3

    def _serialize_repetition_position(self, state: CivGameState) -> str:
        if state.turn != "black" or self._has_color_pieces(state, "black"):
            return self._serialize_position(state)
        original_turn = state.turn
        state.turn = "white"
        try:
            return self._serialize_position(state)
        finally:
            state.turn = original_turn

    def _update_status(self, state: CivGameState) -> None:
        self._resolve_post_move_state(state)
        if state.turn == "black" and not self._has_color_pieces(state, "black"):
            state.turn = "white"
            if state.position_history:
                state.position_history[-1] = self._serialize_position(state)
        if self._is_white_repetition_loss(state):
            state.status = "repetition loss, black wins"
            state.result = "black wins by repetition"
            return
        if state.turn == "white" and not self._has_color_pieces(state, "black"):
            state.result = None
            if state.last_conversions:
                plural = "s" if state.last_conversions != 1 else ""
                state.status = f"{state.last_conversions} black king{plural} converted, white to move"
                state.last_conversions = 0
            else:
                state.status = "white to move"
            return
        for king_square in self._king_squares(state, "white"):
            if self._is_specific_king_checkmated(state, "white", king_square):
                state.status = "white king checkmated, black wins"
                state.result = "black wins by white king checkmate"
                return
        legal = self._legal_moves(state)
        in_check = self._in_check(state, state.turn)
        if not legal:
            if in_check:
                if state.turn == "white":
                    state.status = "checkmate, black wins"
                    state.result = "black wins by checkmate"
                else:
                    state.status = "black king converted"
                    state.result = None
            else:
                state.status = "stalemate"
                state.result = "Draw by stalemate"
            return
        state.result = None
        if state.last_conversions:
            plural = "s" if state.last_conversions != 1 else ""
            state.status = f"{state.last_conversions} black king{plural} converted, {state.turn} to move"
            state.last_conversions = 0
            return
        state.status = f"{state.turn} to move, in check" if in_check else f"{state.turn} to move"
        if in_check and all(move.drop_piece is not None for move in legal):
            if len(legal) == 1:
                drop = legal[0]
                piece = PIECE_NAMES[drop.drop_piece]
                state.status += f". Block with a reserve {piece} at {self._square_label(drop.to_square)}."
            else:
                state.status += ". Only reserve drops can block the check."

    def _serialize_position(self, state: CivGameState) -> str:
        board_text = ",".join(f"({bx},{by})" for bx, by in sorted(state.active_boards))
        discovered_text = ",".join(f"({bx},{by})" for bx, by in state.discovered_boards)
        spawned_text = ",".join(f"({bx},{by})" for bx, by in sorted(state.spawned_black_boards))
        piece_text = ",".join(
            f"{piece}@{x},{y}"
            for (x, y), piece in sorted(state.pieces.items(), key=lambda item: (item[0][1], item[0][0], item[1]))
        )
        moved_pawn_text = ",".join(square_name(x, y) for x, y in sorted(state.moved_pawns, key=lambda item: (item[1], item[0])))
        return (
            f"boards={board_text} discovered={discovered_text} spawned={spawned_text} "
            f"turn={state.turn} pieces={piece_text} moved_pawns={moved_pawn_text}"
        )


class ChessCivHandler(BaseHTTPRequestHandler):
    controller: ChessCivController

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            self._send_json(self.controller.payload())
            return
        if parsed.path in {"/", "/index.html"}:
            self._serve_static("chess_civ.html", "text/html; charset=utf-8")
            return
        if parsed.path == "/chess_civ.js":
            self._serve_static("chess_civ.js", "application/javascript; charset=utf-8")
            return
        if parsed.path == "/chess_civ.css":
            self._serve_static("chess_civ.css", "text/css; charset=utf-8")
            return
        if parsed.path == "/local-pieces.js":
            self._serve_static("local-pieces.js", "application/javascript; charset=utf-8")
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        body = self._read_json()
        try:
            if parsed.path == "/api/new-game":
                self._send_json(self.controller.new_game(body))
                return
            if parsed.path == "/api/undo":
                self._send_json(self.controller.undo())
                return
            if parsed.path == "/api/move":
                move = body.get("uci")
                if not isinstance(move, str):
                    raise ValueError("Missing move.")
                self._send_json(self.controller.play_move(move))
                return
            if parsed.path == "/api/autoplay":
                self._send_json(self.controller.autoplay(clamp_int(body.get("max_moves"), 256, low=1, high=2048)))
                return
            if parsed.path == "/api/engine-turn":
                self._send_json(self.controller.play_engine_turn())
                return
            self.send_error(HTTPStatus.NOT_FOUND)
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


def serve_chess_civ_ui(host: str, port: int, *, open_browser: bool = True) -> None:
    controller = ChessCivController()
    handler = type("BoundChessCivHandler", (ChessCivHandler,), {"controller": controller})
    server = ThreadingHTTPServer((host, port), handler)
    print(f"Alexandria running at http://{host}:{port}")
    try:
        if open_browser:
            import webbrowser

            webbrowser.open(f"http://{host}:{port}", new=1)
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def normalize_control(value: Any, default: str) -> str:
    text = str(value or default).strip().lower()
    return text if text in ENGINE_OPTIONS else default


def clamp_int(value: Any, default: int, *, low: int, high: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = default
    return max(low, min(high, parsed))


def clamp_float(value: Any, default: float, *, low: float, high: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        parsed = default
    return max(low, min(high, parsed))


@lru_cache(maxsize=None)
def expected_black_spawn_material(budget: int) -> int:
    if budget <= 0:
        return 0
    candidates = [
        piece
        for piece, cost in BLACK_SPAWN_PIECE_VALUES.items()
        if cost <= budget
    ]
    if not candidates:
        return 0
    total = 0.0
    for piece in candidates:
        total += BLACK_SPAWN_ACTUAL_VALUES[piece] + expected_black_spawn_material(
            budget - BLACK_SPAWN_PIECE_VALUES[piece]
        )
    return round(total / len(candidates))


def piece_color(piece: str) -> str:
    return "white" if piece.isupper() else "black"


def board_key_for_square(x: int, y: int) -> tuple[int, int]:
    return x // BOARD_SIZE, y // BOARD_SIZE


def square_name(x: int, y: int) -> str:
    return f"{x},{y}"
