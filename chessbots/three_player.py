"""Rules for three linked two-player boards."""

import chess

PAIRS = ((0, 1), (1, 2), (2, 0))


def rotate_square(square: int) -> int:
    return chess.square_mirror(square) ^ 7


def player_view(board: chess.Board, white: bool) -> chess.Board:
    # Each player sees their own pieces at the bottom, with the king on e1.
    return board.copy(stack=False) if white else board.mirror().transform(chess.flip_horizontal)


class ThreePlayerGame:
    def __init__(self) -> None:
        self.boards = [
            chess.Board("rnbkqbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", chess960=True)
            for _ in PAIRS
        ]
        self.active = [0, 1, 2]
        self.turn = 0
        self.revision = 0
        self._legal = self.legal_moves()

    def legal_moves(self) -> dict[str, list[dict]]:
        if len(self.active) < 2:
            return {}
        views = {}
        for index, pair in enumerate(PAIRS):
            if self.turn in pair and all(player in self.active for player in pair):
                white = pair[0] == self.turn
                view = player_view(self.boards[index], white)
                view.turn = chess.WHITE
                views[index] = (view, white)

        available = {}
        for index, (view, white) in views.items():
            for move in view.legal_moves:
                piece = view.piece_at(move.from_square)
                if view.piece_type_at(move.to_square) == chess.KING and not view.is_castling(move):
                    continue
                paired = [index]
                for other_index, (other, _) in views.items():
                    if other_index == index:
                        continue
                    if other.piece_at(move.from_square) == piece:
                        if not other.is_legal(move) or other.is_castling(move) != view.is_castling(move):
                            break
                        if other.piece_type_at(move.to_square) == chess.KING and not other.is_castling(move):
                            break
                        paired.append(other_index)
                    elif other.is_check():
                        break
                else:
                    origin = move.from_square
                    target = move.to_square
                    if view.is_castling(move):
                        target = chess.G1 if view.is_kingside_castling(move) else chess.C1
                    if not white:
                        origin, target = rotate_square(origin), rotate_square(target)
                    available.setdefault(str(index), []).append({
                        "move": move.uci(),
                        "from": chess.square_name(origin),
                        "to": chess.square_name(target),
                        "promotion": chess.piece_name(move.promotion) if move.promotion else None,
                        "boards": paired,
                    })
        return available

    def play(self, seat: int, index: int, uci: str, revision: int) -> dict:
        if seat != self.turn or revision != self.revision or len(self.active) < 2:
            raise ValueError("That turn has already changed.")
        selected = next((move for move in self._legal.get(str(index), ()) if move["move"] == uci), None)
        if selected is None:
            raise ValueError("That move is not legal across both boards.")

        checkmated = set()
        for board_index, pair in enumerate(PAIRS):
            if seat not in pair or any(player not in self.active for player in pair):
                continue
            white = pair[0] == seat
            view = player_view(self.boards[board_index], white)
            view.turn = chess.WHITE
            if board_index in selected["boards"]:
                view.push(chess.Move.from_uci(uci))
                if view.is_checkmate():
                    checkmated.add(pair[1] if white else pair[0])
            else:
                view.push(chess.Move.null())
            self.boards[board_index] = player_view(view, white)

        self.active = [player for player in self.active if player not in checkmated]
        self.revision += 1
        self.turn = self._next_player(seat)
        self._legal = self.legal_moves()
        while len(self.active) > 1 and not self._legal:
            eliminated = self.turn
            self.active.remove(eliminated)
            self.turn = self._next_player(eliminated)
            self._legal = self.legal_moves()
        return self.snapshot()

    def _next_player(self, seat: int) -> int:
        return next((seat + offset) % 3 for offset in (1, 2, 3) if (seat + offset) % 3 in self.active)

    def snapshot(self) -> dict:
        return {
            "boards": [board.fen() for board in self.boards],
            "active": self.active.copy(),
            "turn": self.turn,
            "revision": self.revision,
            "moves": self._legal,
            "winner": self.active[0] if len(self.active) == 1 else None,
        }
