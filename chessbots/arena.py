from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol
import numpy as np
import chess

from .player import BotPlayer


class MoveChooser(Protocol):
    def choose_move(self, board: chess.Board, rng: np.random.Generator | None = None) -> chess.Move:
        ...


@dataclass
class GameResult:
    winner: int
    plies: int
    outcome: str
    pgn: list[str]
    final_material: float
    repetition_count: int


def play_game(
    white: MoveChooser,
    black: MoveChooser,
    rng: np.random.Generator | None = None,
    max_plies: int = 200,
) -> GameResult:
    board = chess.Board()
    pgn: list[str] = []
    repetition_count = 0

    for ply in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break
        actor = white if board.turn == chess.WHITE else black
        move = actor.choose_move(board, rng=rng)
        pgn.append(board.san(move))
        board.push(move)
        if board.is_repetition(2):
            repetition_count += 1

    if not board.is_game_over(claim_draw=True):
        return build_game_result_from_board(
            board,
            pgn=pgn,
            repetition_count=repetition_count,
            forced_winner=0,
            forced_outcome="max-plies",
        )

    return build_game_result_from_board(board, pgn=pgn, repetition_count=repetition_count)


def _material_balance(board: chess.Board) -> float:
    score = 0.0
    piece_values = {
        chess.PAWN: 1.0,
        chess.KNIGHT: 3.0,
        chess.BISHOP: 3.25,
        chess.ROOK: 5.0,
        chess.QUEEN: 9.0,
        chess.KING: 0.0,
    }
    for piece in board.piece_map().values():
        value = piece_values[piece.piece_type]
        score += value if piece.color == chess.WHITE else -value
    return score / 39.0


def build_game_result_from_board(
    board: chess.Board,
    pgn: list[str] | None = None,
    repetition_count: int | None = None,
    forced_winner: int | None = None,
    forced_outcome: str | None = None,
) -> GameResult:
    replay = chess.Board()
    if pgn is None:
        pgn = []
        for move in board.move_stack:
            pgn.append(replay.san(move))
            replay.push(move)
    if repetition_count is None:
        repetition_count = 0
        replay = chess.Board()
        for move in board.move_stack:
            replay.push(move)
            if replay.is_repetition(2):
                repetition_count += 1

    if forced_winner is not None:
        winner = forced_winner
        outcome = forced_outcome or "max-plies"
    else:
        board_outcome = board.outcome(claim_draw=True)
        if board_outcome is None:
            winner = 0
            outcome = forced_outcome or "draw"
        elif board_outcome.winner is None:
            winner = 0
            outcome = forced_outcome or board_outcome.termination.name.lower()
        else:
            winner = 1 if board_outcome.winner == chess.WHITE else -1
            outcome = forced_outcome or board_outcome.termination.name.lower()

    return GameResult(
        winner=winner,
        plies=len(board.move_stack),
        outcome=outcome,
        pgn=pgn,
        final_material=_material_balance(board),
        repetition_count=repetition_count,
    )
