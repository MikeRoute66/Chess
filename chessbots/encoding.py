from __future__ import annotations

import numpy as np
import chess


PIECE_PLANES = {
    (chess.WHITE, chess.PAWN): 0,
    (chess.WHITE, chess.KNIGHT): 1,
    (chess.WHITE, chess.BISHOP): 2,
    (chess.WHITE, chess.ROOK): 3,
    (chess.WHITE, chess.QUEEN): 4,
    (chess.WHITE, chess.KING): 5,
    (chess.BLACK, chess.PAWN): 6,
    (chess.BLACK, chess.KNIGHT): 7,
    (chess.BLACK, chess.BISHOP): 8,
    (chess.BLACK, chess.ROOK): 9,
    (chess.BLACK, chess.QUEEN): 10,
    (chess.BLACK, chess.KING): 11,
}


def encode_board(board: chess.Board) -> np.ndarray:
    planes = np.zeros((12, 64), dtype=np.float32)
    for square, piece in board.piece_map().items():
        plane = PIECE_PLANES[(piece.color, piece.piece_type)]
        planes[plane, square] = 1.0

    turn = np.full(1, 1.0 if board.turn == chess.WHITE else -1.0, dtype=np.float32)
    castling = np.array(
        [
            float(board.has_kingside_castling_rights(chess.WHITE)),
            float(board.has_queenside_castling_rights(chess.WHITE)),
            float(board.has_kingside_castling_rights(chess.BLACK)),
            float(board.has_queenside_castling_rights(chess.BLACK)),
        ],
        dtype=np.float32,
    )
    halfmove = np.full(1, min(board.halfmove_clock, 100) / 100.0, dtype=np.float32)
    fullmove = np.full(1, min(board.fullmove_number, 200) / 200.0, dtype=np.float32)
    repetition_flags = np.array(
        [
            float(board.can_claim_draw()),
            float(board.is_repetition(2)),
            float(board.is_repetition(3)),
        ],
        dtype=np.float32,
    )

    return np.concatenate([planes.reshape(-1), turn, castling, halfmove, fullmove, repetition_flags])
