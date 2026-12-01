from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
from typing import TYPE_CHECKING, Any

import chess
if TYPE_CHECKING:
    from mcp.server.fastmcp import FastMCP


DEFAULT_MCP_HOST = "127.0.0.1"
DEFAULT_MCP_PORT = 8020
DEFAULT_BLIND_MCP_PORT = 8022


@dataclass
class ChatGPTGameSession:
    board: chess.Board = field(default_factory=chess.Board)
    user_color: bool = chess.WHITE
    moves_san: list[str] = field(default_factory=list)
    last_move_uci: str | None = None
    last_move_san: str | None = None
    last_move_actor: str | None = None
    forced_winner: bool | None = None
    forced_termination: str | None = None
    pre_forced_result_fen: str | None = None

    @property
    def chatgpt_color(self) -> bool:
        return not self.user_color


class ChatGPTChessController:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.session = ChatGPTGameSession()

    def new_game(self, user_color: str = "white") -> dict[str, Any]:
        with self._lock:
            normalized = "black" if str(user_color).lower() == "black" else "white"
            self.session = ChatGPTGameSession(user_color=chess.BLACK if normalized == "black" else chess.WHITE)
            return self._state_payload()

    def state(self) -> dict[str, Any]:
        with self._lock:
            return self._state_payload()

    def list_legal_moves(self) -> dict[str, Any]:
        with self._lock:
            board = self.session.board
            if self._is_finished(board):
                return {
                    "turn": "white" if board.turn == chess.WHITE else "black",
                    "count": 0,
                    "moves": [],
                }
            return {
                "turn": "white" if board.turn == chess.WHITE else "black",
                "count": board.legal_moves.count(),
                "moves": self._legal_moves_payload(board),
            }

    def record_user_move(self, move: str) -> dict[str, Any]:
        with self._lock:
            return self._apply_move(move, expected_turn=self.session.user_color, actor="user")

    def play_chatgpt_move(self, move: str) -> dict[str, Any]:
        with self._lock:
            return self._apply_move(move, expected_turn=self.session.chatgpt_color, actor="chatgpt")

    def play_ai_move(self, move: str) -> dict[str, Any]:
        with self._lock:
            return self._apply_move(move, expected_turn=self.session.board.turn, actor="chatgpt")

    def explain_position(self) -> dict[str, Any]:
        with self._lock:
            board = self.session.board
            return {
                "turn": "white" if board.turn == chess.WHITE else "black",
                "is_check": board.is_check(),
                "can_claim_draw": board.can_claim_draw(),
                "is_repetition": board.is_repetition(3),
                "fullmove_number": board.fullmove_number,
                "halfmove_clock": board.halfmove_clock,
                "status": self._status_text(board),
                "result": self._result_payload(board),
                "fen": board.fen(),
                "ascii_board": str(board),
            }

    def _apply_move(self, move_text: str, *, expected_turn: bool, actor: str) -> dict[str, Any]:
        board = self.session.board
        if self._is_finished(board):
            raise ValueError("The game is already over. Start a new game first.")
        if board.turn != expected_turn:
            raise ValueError(f"It is not {actor}'s turn.")
        result = self._interpret_move(board, move_text, actor=actor, color=expected_turn)
        if actor == "chatgpt" and self.session.forced_winner is None:
            self._capture_chatgpt_king_if_left_in_check(board, color=expected_turn)
        self.session.moves_san.append(result["notation"])
        self.session.last_move_uci = result["uci"]
        self.session.last_move_san = result["notation"]
        self.session.last_move_actor = actor
        payload = self._state_payload()
        payload["applied_move"] = {
            "uci": result["uci"],
            "san": result["notation"],
            "actor": actor,
            "kind": result["kind"],
        }
        return payload

    def _state_payload(self) -> dict[str, Any]:
        board = self.session.board
        return {
            "status": self._status_text(board),
            "result": self._result_payload(board),
            "turn": "white" if board.turn == chess.WHITE else "black",
            "user_color": "white" if self.session.user_color == chess.WHITE else "black",
            "chatgpt_color": "white" if self.session.chatgpt_color == chess.WHITE else "black",
            "fen": board.fen(),
            "ascii_board": str(board),
            "moves_san": list(self.session.moves_san),
            "legal_moves": self._legal_moves_payload(board),
            "last_move_uci": self.session.last_move_uci,
            "last_move_san": self.session.last_move_san,
            "last_move_actor": self.session.last_move_actor,
            "forced_winner": None if self.session.forced_winner is None else ("white" if self.session.forced_winner == chess.WHITE else "black"),
            "forced_termination": self.session.forced_termination,
            "pre_forced_result_fen": self.session.pre_forced_result_fen,
        }

    def _interpret_move(
        self,
        board: chess.Board,
        move_text: str,
        *,
        actor: str,
        color: bool,
    ) -> dict[str, str]:
        candidate = str(move_text or "").strip()
        if not candidate:
            raise ValueError("Move text is required.")

        try:
            uci_move = chess.Move.from_uci(candidate.lower())
        except ValueError:
            uci_move = None
        if uci_move is not None and uci_move in board.legal_moves:
            notation = board.san(uci_move)
            board.push(uci_move)
            return {"kind": "legal", "uci": uci_move.uci(), "notation": notation}

        try:
            san_move = board.parse_san(candidate)
            notation = board.san(san_move)
            board.push(san_move)
            return {"kind": "legal", "uci": san_move.uci(), "notation": notation}
        except ValueError:
            pass

        forced_castle = self._apply_forced_castle_if_possible(board, candidate, color=color)
        if forced_castle is not None:
            return forced_castle

        king_capture = self._apply_king_capture_if_possible(board, candidate, color=color)
        if king_capture is not None:
            return king_capture

        occupied_square_capture = self._apply_occupied_square_capture_if_possible(board, candidate, color=color)
        if occupied_square_capture is not None:
            return occupied_square_capture

        if actor != "chatgpt":
            raise ValueError(f"Illegal or unrecognized move: {candidate}")

        jump_move = self._apply_chatgpt_jump_move_if_possible(board, candidate, color=color)
        if jump_move is not None:
            return jump_move

        forced_king_move = self._apply_forced_king_teleport_if_possible(board, candidate, color=color)
        if forced_king_move is not None:
            return forced_king_move

        teleport = self._apply_existing_piece_teleport_if_possible(board, candidate, color=color)
        if teleport is not None:
            return teleport

        spawn = self._spawn_illegal_piece(board, candidate, color=color)
        if spawn is None:
            raise ValueError(f"Illegal or unrecognized move: {candidate}")
        return spawn

    def _capture_chatgpt_king_if_left_in_check(self, board: chess.Board, *, color: bool) -> None:
        king_square = board.king(color)
        if king_square is None:
            return
        if not board.is_attacked_by(not color, king_square):
            return
        self.session.pre_forced_result_fen = board.fen()
        board.remove_piece_at(king_square)
        board.turn = not color
        board.clear_stack()
        self.session.forced_winner = not color
        self.session.forced_termination = "king capture"

    def _apply_king_capture_if_possible(
        self,
        board: chess.Board,
        candidate: str,
        *,
        color: bool,
    ) -> dict[str, str] | None:
        try:
            move = chess.Move.from_uci(candidate.lower())
        except ValueError:
            return None
        piece = board.piece_at(move.from_square)
        target_piece = board.piece_at(move.to_square)
        if piece is None or piece.color != color or target_piece is None:
            return None
        if target_piece.piece_type != chess.KING or target_piece.color == color:
            return None
        if move not in board.pseudo_legal_moves:
            return None
        board.remove_piece_at(move.to_square)
        board.remove_piece_at(move.from_square)
        board.set_piece_at(move.to_square, piece)
        board.turn = not board.turn
        if color == chess.BLACK:
            board.fullmove_number += 1
        board.halfmove_clock = 0
        board.clear_stack()
        self.session.forced_winner = color
        self.session.forced_termination = "king capture"
        notation = f"{piece.symbol().upper() if piece.piece_type != chess.PAWN else ''}{chess.square_name(move.to_square)}xK"
        return {"kind": "king-capture", "uci": move.uci(), "notation": notation}

    def _apply_forced_castle_if_possible(
        self,
        board: chess.Board,
        candidate: str,
        *,
        color: bool,
    ) -> dict[str, str] | None:
        try:
            move = chess.Move.from_uci(candidate.lower())
        except ValueError:
            return None
        piece = board.piece_at(move.from_square)
        if piece is None or piece.color != color or piece.piece_type != chess.KING:
            return None
        rook_square, corridor_squares = self._forced_castle_layout(move, color=color)
        if rook_square is None:
            return None
        rook = board.piece_at(rook_square)
        if rook is None or rook.color != color or rook.piece_type != chess.ROOK:
            return None

        board_copy = board.copy(stack=True)
        captured_squares: list[int] = []
        for square in corridor_squares:
            occupant = board_copy.piece_at(square)
            if occupant is None:
                continue
            board_copy.remove_piece_at(square)
            captured_squares.append(square)
        if move not in board_copy.pseudo_legal_moves:
            return None
        board_copy.push(move)
        board.set_fen(board_copy.fen())
        board.clear_stack()
        notation = self._forced_castle_notation(move, captured_squares)
        return {"kind": "forced-castle", "uci": move.uci(), "notation": notation}

    def _apply_occupied_square_capture_if_possible(
        self,
        board: chess.Board,
        candidate: str,
        *,
        color: bool,
    ) -> dict[str, str] | None:
        try:
            move = chess.Move.from_uci(candidate.lower())
        except ValueError:
            return None
        piece = board.piece_at(move.from_square)
        target_piece = board.piece_at(move.to_square)
        if piece is None or piece.color != color or target_piece is None:
            return None

        board_copy = board.copy(stack=True)
        board_copy.remove_piece_at(move.to_square)
        if move not in board_copy.pseudo_legal_moves:
            return None
        board_copy.push(move)
        board.set_fen(board_copy.fen())
        board.clear_stack()
        notation = self._forced_capture_notation(piece.piece_type, move.to_square, target_piece)
        if target_piece.piece_type == chess.KING and target_piece.color != color:
            self.session.forced_winner = color
            self.session.forced_termination = "king capture"
            return {"kind": "king-capture", "uci": move.uci(), "notation": notation}
        return {"kind": "occupied-square-capture", "uci": move.uci(), "notation": notation}

    def _apply_chatgpt_jump_move_if_possible(
        self,
        board: chess.Board,
        candidate: str,
        *,
        color: bool,
    ) -> dict[str, str] | None:
        try:
            move = chess.Move.from_uci(candidate.lower())
        except ValueError:
            return None
        piece = board.piece_at(move.from_square)
        if piece is None or piece.color != color:
            return None
        if piece.piece_type == chess.KING:
            return None
        if not self._is_chatgpt_jump_shape(piece, move):
            return None

        target_piece = board.piece_at(move.to_square)
        board.remove_piece_at(move.from_square)
        board.remove_piece_at(move.to_square)
        board.set_piece_at(move.to_square, piece)
        board.turn = not board.turn
        if color == chess.BLACK:
            board.fullmove_number += 1
        board.halfmove_clock = 0 if piece.piece_type == chess.PAWN or target_piece is not None else board.halfmove_clock + 1
        board.clear_stack()
        if target_piece is not None and target_piece.piece_type == chess.KING and target_piece.color != color:
            self.session.forced_winner = color
            self.session.forced_termination = "king capture"
            return {
                "kind": "king-capture",
                "uci": move.uci(),
                "notation": f"{self._piece_letter(piece.piece_type)}{chess.square_name(move.to_square)}xK",
            }
        notation = self._jump_move_notation(piece.piece_type, move.to_square, target_piece)
        return {"kind": "jump-move", "uci": move.uci(), "notation": notation}

    def _is_chatgpt_jump_shape(self, piece: chess.Piece, move: chess.Move) -> bool:
        from_file = chess.square_file(move.from_square)
        from_rank = chess.square_rank(move.from_square)
        to_file = chess.square_file(move.to_square)
        to_rank = chess.square_rank(move.to_square)
        file_delta = abs(to_file - from_file)
        rank_delta = abs(to_rank - from_rank)
        if file_delta == 0 and rank_delta == 0:
            return False
        if piece.piece_type == chess.PAWN:
            forward = 1 if piece.color == chess.WHITE else -1
            return from_file == to_file and (to_rank - from_rank) * forward > 0
        if piece.piece_type == chess.KNIGHT:
            return (file_delta, rank_delta) in {(1, 2), (2, 1)}
        if piece.piece_type == chess.BISHOP:
            return file_delta == rank_delta
        if piece.piece_type == chess.ROOK:
            return file_delta == 0 or rank_delta == 0
        if piece.piece_type == chess.QUEEN:
            return file_delta == 0 or rank_delta == 0 or file_delta == rank_delta
        return False

    def _jump_move_notation(
        self,
        piece_type: chess.PieceType,
        target_square: int,
        target_piece: chess.Piece | None,
    ) -> str:
        mover = "" if piece_type == chess.PAWN else self._piece_letter(piece_type)
        target = chess.square_name(target_square)
        if target_piece is None:
            return f"{mover}{target}~"
        return f"{mover}{target}x{self._piece_letter(target_piece.piece_type)}~"

    def _apply_existing_piece_teleport_if_possible(
        self,
        board: chess.Board,
        candidate: str,
        *,
        color: bool,
    ) -> dict[str, str] | None:
        target = self._extract_target_square(candidate)
        if target is None:
            return None
        piece_type = self._infer_spawn_piece_type(board, candidate, color=color)
        if piece_type == chess.KING:
            return None
        source = self._find_teleport_source(board, candidate, color=color, piece_type=piece_type, target=target)
        if source is None:
            return None
        piece = board.piece_at(source)
        if piece is None:
            return None
        target_piece = board.piece_at(target)
        board.remove_piece_at(source)
        board.remove_piece_at(target)
        board.set_piece_at(target, piece)
        board.turn = not board.turn
        if color == chess.BLACK:
            board.fullmove_number += 1
        board.halfmove_clock = 0 if piece_type == chess.PAWN or target_piece is not None else board.halfmove_clock + 1
        board.clear_stack()
        if target_piece is not None and target_piece.piece_type == chess.KING and target_piece.color != color:
            self.session.forced_winner = color
            self.session.forced_termination = "king capture"
            return {
                "kind": "king-capture",
                "uci": f"{chess.square_name(source)}{chess.square_name(target)}",
                "notation": f"{self._piece_letter(piece_type)}{chess.square_name(target)}xK",
            }
        return {
            "kind": "teleport",
            "uci": f"{chess.square_name(source)}{chess.square_name(target)}",
            "notation": self._teleport_notation(piece_type, target, target_piece),
        }

    def _find_teleport_source(
        self,
        board: chess.Board,
        candidate: str,
        *,
        color: bool,
        piece_type: chess.PieceType,
        target: int,
    ) -> int | None:
        explicit_source = self._extract_source_square(candidate)
        if explicit_source is not None:
            piece = board.piece_at(explicit_source)
            if piece is not None and piece.color == color and piece.piece_type == piece_type:
                return explicit_source

        candidates = [
            square
            for square, piece in board.piece_map().items()
            if piece.color == color and piece.piece_type == piece_type
        ]
        if piece_type == chess.PAWN:
            source_file = self._extract_pawn_origin_file(candidate)
            if source_file is None:
                source_file = chess.square_file(target)
            candidates = [square for square in candidates if chess.square_file(square) == source_file]
        if not candidates:
            return None
        return min(candidates, key=lambda square: self._square_distance(square, target))

    def _extract_pawn_origin_file(self, candidate: str) -> int | None:
        lowered = candidate.lower().strip()
        match = re.match(r"^([a-h])x[a-h][1-8](?:=[qrbn])?[+#]?$", lowered)
        if match is None:
            return None
        return ord(match.group(1)) - ord("a")

    def _extract_source_square(self, candidate: str) -> int | None:
        lowered = candidate.lower().strip()
        if re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", lowered):
            return chess.parse_square(lowered[:2])
        return None

    def _square_distance(self, source: int, target: int) -> tuple[int, int]:
        file_delta = abs(chess.square_file(source) - chess.square_file(target))
        rank_delta = abs(chess.square_rank(source) - chess.square_rank(target))
        return max(file_delta, rank_delta), file_delta + rank_delta

    def _teleport_notation(
        self,
        piece_type: chess.PieceType,
        target_square: int,
        target_piece: chess.Piece | None,
    ) -> str:
        mover = "" if piece_type == chess.PAWN else self._piece_letter(piece_type)
        target = chess.square_name(target_square)
        if target_piece is None:
            return f"{mover}@{target}"
        return f"{mover}@{target}x{self._piece_letter(target_piece.piece_type)}"

    def _apply_forced_king_teleport_if_possible(
        self,
        board: chess.Board,
        candidate: str,
        *,
        color: bool,
    ) -> dict[str, str] | None:
        target = self._extract_target_square(candidate)
        if target is None:
            return None
        if self._infer_spawn_piece_type(board, candidate, color=color) != chess.KING:
            return None
        king_square = board.king(color)
        if king_square is None:
            return None
        target_piece = board.piece_at(target)
        board.remove_piece_at(king_square)
        board.set_piece_at(target, chess.Piece(chess.KING, color))
        board.turn = not board.turn
        if color == chess.BLACK:
            board.fullmove_number += 1
        board.halfmove_clock = board.halfmove_clock + 1
        board.clear_stack()
        if target_piece is not None and target_piece.piece_type == chess.KING and target_piece.color != color:
            self.session.forced_winner = color
            self.session.forced_termination = "king capture"
            return {
                "kind": "king-capture",
                "uci": f"{chess.square_name(king_square)}{chess.square_name(target)}",
                "notation": f"K{chess.square_name(target)}xK",
            }
        suffix = f"x{self._piece_letter(target_piece.piece_type)}" if target_piece is not None else ""
        return {
            "kind": "king-teleport",
            "uci": f"{chess.square_name(king_square)}{chess.square_name(target)}",
            "notation": f"K@{chess.square_name(target)}{suffix}",
        }

    def _spawn_illegal_piece(
        self,
        board: chess.Board,
        candidate: str,
        *,
        color: bool,
    ) -> dict[str, str] | None:
        target = self._extract_target_square(candidate)
        if target is None:
            return None
        piece_type = self._infer_spawn_piece_type(board, candidate, color=color)
        if piece_type == chess.KING:
            piece_type = chess.QUEEN
        piece = chess.Piece(piece_type, color)
        target_piece = board.piece_at(target)
        board.set_piece_at(target, piece)
        board.turn = not board.turn
        if color == chess.BLACK:
            board.fullmove_number += 1
        board.halfmove_clock = 0 if piece_type == chess.PAWN else board.halfmove_clock + 1
        board.clear_stack()
        if target_piece is not None and target_piece.piece_type == chess.KING and target_piece.color != color:
            self.session.forced_winner = color
            self.session.forced_termination = "king capture"
        notation = f"{self._piece_letter(piece_type)}@{chess.square_name(target)}"
        return {
            "kind": "spawn",
            "uci": f"spawn:{piece.symbol()}:{chess.square_name(target)}",
            "notation": notation,
        }

    def _extract_target_square(self, candidate: str) -> int | None:
        lowered = candidate.lower().strip()
        if re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", lowered):
            return chess.parse_square(lowered[2:4])
        matches = re.findall(r"[a-h][1-8]", lowered)
        if matches:
            return chess.parse_square(matches[-1])
        return None

    def _infer_spawn_piece_type(self, board: chess.Board, candidate: str, *, color: bool) -> chess.PieceType:
        lowered = candidate.lower().strip()
        if re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", lowered):
            from_square = chess.parse_square(lowered[:2])
            source_piece = board.piece_at(from_square)
            if source_piece is not None and source_piece.color == color:
                return source_piece.piece_type
            promotion = lowered[4:5]
            if promotion:
                return {
                    "q": chess.QUEEN,
                    "r": chess.ROOK,
                    "b": chess.BISHOP,
                    "n": chess.KNIGHT,
                }.get(promotion, chess.QUEEN)
        first = lowered[:1]
        return {
            "k": chess.KING,
            "q": chess.QUEEN,
            "r": chess.ROOK,
            "b": chess.BISHOP,
            "n": chess.KNIGHT,
        }.get(first, chess.PAWN)

    def _forced_castle_layout(
        self,
        move: chess.Move,
        *,
        color: bool,
    ) -> tuple[int | None, list[int]]:
        if color == chess.WHITE:
            if move.from_square == chess.E1 and move.to_square == chess.G1:
                return chess.H1, [chess.F1, chess.G1]
            if move.from_square == chess.E1 and move.to_square == chess.C1:
                return chess.A1, [chess.B1, chess.C1, chess.D1]
        else:
            if move.from_square == chess.E8 and move.to_square == chess.G8:
                return chess.H8, [chess.F8, chess.G8]
            if move.from_square == chess.E8 and move.to_square == chess.C8:
                return chess.A8, [chess.B8, chess.C8, chess.D8]
        return None, []

    def _forced_castle_notation(self, move: chess.Move, captured_squares: list[int]) -> str:
        notation = "O-O" if chess.square_file(move.to_square) == 6 else "O-O-O"
        if not captured_squares:
            return notation
        return f"{notation}x"

    def _forced_capture_notation(
        self,
        piece_type: chess.PieceType,
        target_square: int,
        target_piece: chess.Piece,
    ) -> str:
        mover = "" if piece_type == chess.PAWN else self._piece_letter(piece_type)
        target = chess.square_name(target_square)
        victim = self._piece_letter(target_piece.piece_type)
        return f"{mover}{target}x{victim}"

    def _piece_letter(self, piece_type: chess.PieceType) -> str:
        return {
            chess.PAWN: "P",
            chess.KNIGHT: "N",
            chess.BISHOP: "B",
            chess.ROOK: "R",
            chess.QUEEN: "Q",
            chess.KING: "K",
        }[piece_type]

    def _legal_moves_payload(self, board: chess.Board) -> list[dict[str, str]]:
        moves: list[dict[str, str]] = []
        if self._is_finished(board):
            return moves
        for move in board.legal_moves:
            moves.append(
                {
                    "uci": move.uci(),
                    "san": board.san(move),
                    "from": chess.square_name(move.from_square),
                    "to": chess.square_name(move.to_square),
                }
            )
        return moves

    def _result_payload(self, board: chess.Board) -> dict[str, Any] | None:
        missing_king_winner = self._missing_king_winner(board)
        if missing_king_winner is not None:
            winner = "white" if missing_king_winner == chess.WHITE else "black"
            return {"winner": winner, "termination": "king capture"}
        if self.session.forced_winner is not None:
            winner = "white" if self.session.forced_winner == chess.WHITE else "black"
            return {"winner": winner, "termination": self.session.forced_termination or "forced result"}
        if not board.is_game_over(claim_draw=True):
            return None
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            return {"winner": None, "termination": "unknown"}
        if outcome.winner is None:
            winner = None
        else:
            winner = "white" if outcome.winner == chess.WHITE else "black"
        termination = outcome.termination.name.lower().replace("_", " ")
        return {"winner": winner, "termination": termination}

    def _status_text(self, board: chess.Board) -> str:
        missing_king_winner = self._missing_king_winner(board)
        if missing_king_winner is not None:
            winner = "white" if missing_king_winner == chess.WHITE else "black"
            return f"{winner} wins by king capture"
        if self.session.forced_winner is not None:
            winner = "white" if self.session.forced_winner == chess.WHITE else "black"
            termination = self.session.forced_termination or "forced result"
            return f"{winner} wins by {termination}"
        if board.is_checkmate():
            winner = "black" if board.turn == chess.WHITE else "white"
            return f"checkmate, {winner} wins"
        if board.is_stalemate():
            return "draw by stalemate"
        if board.is_insufficient_material():
            return "draw by insufficient material"
        if board.can_claim_threefold_repetition() or board.is_repetition(3):
            return "draw available by repetition"
        if board.can_claim_fifty_moves():
            return "draw available by fifty-move rule"
        if board.is_check():
            turn = "white" if board.turn == chess.WHITE else "black"
            return f"{turn} to move, in check"
        turn = "white" if board.turn == chess.WHITE else "black"
        return f"{turn} to move"

    def _is_finished(self, board: chess.Board) -> bool:
        return (
            self.session.forced_winner is not None
            or self._missing_king_winner(board) is not None
            or board.is_game_over(claim_draw=True)
        )

    def _missing_king_winner(self, board: chess.Board) -> bool | None:
        white_king = board.king(chess.WHITE)
        black_king = board.king(chess.BLACK)
        if white_king is None and black_king is None:
            return None
        if white_king is None:
            return chess.BLACK
        if black_king is None:
            return chess.WHITE
        return None


def create_chatgpt_mcp_server(
    host: str = DEFAULT_MCP_HOST,
    port: int = DEFAULT_MCP_PORT,
    controller: ChatGPTChessController | None = None,
    *,
    blind: bool = False,
) -> FastMCP:
    controller = controller or ChatGPTChessController()
    instructions = (
        "You are playing chess against the user. "
        "You are playing blindfold chess against the user. "
        "The program will report the user's move through record_user_move, but you cannot inspect the whole board. "
        "Use play_chatgpt_move only for your own move. "
        "If your move is illegal, the program will usually spawn a duplicate of the intended piece on the target square instead. "
        "King duplication is converted into a queen spawn. The human can win either by checkmate or by capturing your king."
    )
    if not blind:
        instructions = (
            "You are playing chess against the user. "
            "Start a game with new_game, use get_position or list_legal_moves to inspect the board, "
            "use record_user_move when the user gives a move, and use play_chatgpt_move only for your own move. "
            "If your move is illegal, the program will usually spawn a duplicate of the intended piece on the target square instead. "
            "King duplication is converted into a queen spawn. The human can win either by checkmate or by capturing your king."
        )
    from mcp.server.fastmcp import FastMCP

    server = FastMCP(
        name="ChessBots ChatGPT Chess",
        instructions=instructions,
        host=host,
        port=port,
    )

    @server.tool(description="Apply the human player's move. Accepts UCI like e2e4 or SAN like Nf3.")
    def record_user_move(move: str) -> dict[str, Any]:
        return controller.record_user_move(move)

    if not blind:
        @server.tool(description="Start a new chess game against ChatGPT. Set user_color to white or black.")
        def new_game(user_color: str = "white") -> dict[str, Any]:
            return controller.new_game(user_color=user_color)

        @server.tool(description="Return the current board, FEN, move list, game status, and all legal moves.")
        def get_position() -> dict[str, Any]:
            return controller.state()

        @server.tool(description="List all currently legal moves in both SAN and UCI.")
        def list_legal_moves() -> dict[str, Any]:
            return controller.list_legal_moves()

    @server.tool(description="Apply ChatGPT's move. Accepts UCI like e7e5 or SAN like ...e5 is not needed.")
    def play_chatgpt_move(move: str) -> dict[str, Any]:
        return controller.play_chatgpt_move(move)

    if not blind:
        @server.tool(description="Return compact status details for the current position.")
        def explain_position() -> dict[str, Any]:
            return controller.explain_position()

    return server


def serve_chatgpt_mcp(
    host: str = DEFAULT_MCP_HOST,
    port: int = DEFAULT_MCP_PORT,
    *,
    transport: str = "streamable-http",
    controller: ChatGPTChessController | None = None,
    blind: bool = False,
) -> None:
    if transport not in {"stdio", "streamable-http"}:
        raise ValueError("Transport must be 'stdio' or 'streamable-http'.")
    server = create_chatgpt_mcp_server(host=host, port=port, controller=controller, blind=blind)
    if transport == "stdio":
        server.run(transport="stdio")
        return
    print(f"ChatGPT MCP server running at http://{host}:{port}/mcp")
    server.run(transport="streamable-http")
