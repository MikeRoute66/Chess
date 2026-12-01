from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import time

import chess
import numpy as np

from .encoding import encode_board
from .modern_model import PolicyValueModel
from .network import NeuralGenome


EMPTY_SQUARE_VALUE = 1.0
PAWN_SQUARE_VALUE = 2.0
KNIGHT_SQUARE_VALUE = 4.0
BISHOP_SQUARE_VALUE = 4.0
ROOK_SQUARE_VALUE = 6.0
QUEEN_SQUARE_VALUE = 8.0
KING_SQUARE_VALUE = 0.0
KING_RING_BONUS = 8.0
CENTER_BONUS = 1.0
CHECK_BONUS = 15.0
PAWN_VALUE = 5.0
KNIGHT_VALUE = 15.0
BISHOP_VALUE = 15.0
ROOK_VALUE = 25.0
QUEEN_VALUE = 45.0
NORMALIZATION_SCALE = 120.0
MATE_SCORE = 1_000_000.0
PAWN_SHIELD_BONUS = 2.5
KING_ZONE_ATTACK_PENALTY = 2.0
DOUBLED_PAWN_PENALTY = 1.5
ISOLATED_PAWN_PENALTY = 1.0
PASSED_PAWN_BONUS_BASE = 1.0
PASSED_PAWN_BONUS_STEP = 0.6
CASTLING_RIGHT_BONUS = 4.0
NULL_MOVE_REDUCTION = 2
LMR_MIN_DEPTH = 3
LMR_MIN_MOVE_INDEX = 4
KILLER_BONUS_1 = 90.0
KILLER_BONUS_2 = 70.0
HISTORY_BONUS_SCALE = 0.02
ASPIRATION_WINDOW = 25.0
FUTILITY_MARGIN_DEPTH_1 = 12.0
FUTILITY_MARGIN_DEPTH_2 = 26.0
CENTRAL_SQUARES = {
    chess.D4,
    chess.E4,
    chess.D5,
    chess.E5,
}
MATERIAL_VALUES = {
    chess.PAWN: PAWN_VALUE,
    chess.KNIGHT: KNIGHT_VALUE,
    chess.BISHOP: BISHOP_VALUE,
    chess.ROOK: ROOK_VALUE,
    chess.QUEEN: QUEEN_VALUE,
}
SQUARE_OCCUPANCY_VALUES = {
    chess.PAWN: PAWN_SQUARE_VALUE,
    chess.KNIGHT: KNIGHT_SQUARE_VALUE,
    chess.BISHOP: BISHOP_SQUARE_VALUE,
    chess.ROOK: ROOK_SQUARE_VALUE,
    chess.QUEEN: QUEEN_SQUARE_VALUE,
    chess.KING: KING_SQUARE_VALUE,
}
TT_EXACT = "exact"
TT_LOWER = "lower"
TT_UPPER = "upper"


def square_control_eval(board: chess.Board) -> float:
    white_score = 0.0
    black_score = 0.0
    black_king_zone = _opponent_king_zone(board, chess.WHITE)
    white_king_zone = _opponent_king_zone(board, chess.BLACK)

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        square_value = EMPTY_SQUARE_VALUE if piece is None else SQUARE_OCCUPANCY_VALUES.get(piece.piece_type, 0.0)
        if square in CENTRAL_SQUARES:
            square_value += CENTER_BONUS

        white_attackers = len(board.attackers(chess.WHITE, square))
        black_attackers = len(board.attackers(chess.BLACK, square))
        if white_attackers > black_attackers:
            white_score += square_value + (KING_RING_BONUS if square in black_king_zone else 0.0)
        elif black_attackers > white_attackers:
            black_score += square_value + (KING_RING_BONUS if square in white_king_zone else 0.0)

    if board.is_check():
        if board.turn == chess.WHITE:
            black_score += CHECK_BONUS
        else:
            white_score += CHECK_BONUS

    for piece_type, value in MATERIAL_VALUES.items():
        white_score += len(board.pieces(piece_type, chess.WHITE)) * value
        black_score += len(board.pieces(piece_type, chess.BLACK)) * value

    white_score += _castling_rights_score(board, chess.WHITE)
    black_score += _castling_rights_score(board, chess.BLACK)
    white_score += _king_safety_score(board, chess.WHITE) + _pawn_structure_score(board, chess.WHITE)
    black_score += _king_safety_score(board, chess.BLACK) + _pawn_structure_score(board, chess.BLACK)

    return white_score - black_score


def normalized_square_control_eval(board: chess.Board) -> float:
    return float(np.tanh(square_control_eval(board) / NORMALIZATION_SCALE))


def _opponent_king_zone(board: chess.Board, attacker: bool) -> set[chess.Square]:
    defender = not attacker
    king_square = board.king(defender)
    if king_square is None:
        return set()
    zone = set(chess.SquareSet(chess.BB_KING_ATTACKS[king_square]))
    zone.add(king_square)
    return zone


def _king_safety_score(board: chess.Board, color: bool) -> float:
    king_square = board.king(color)
    if king_square is None:
        return 0.0

    score = 0.0
    king_file = chess.square_file(king_square)
    king_rank = chess.square_rank(king_square)
    direction = 1 if color == chess.WHITE else -1
    shield_rank = king_rank + direction

    if 0 <= shield_rank <= 7:
        for file_index in range(max(0, king_file - 1), min(7, king_file + 1) + 1):
            shield_square = chess.square(file_index, shield_rank)
            piece = board.piece_at(shield_square)
            if piece is not None and piece.color == color and piece.piece_type == chess.PAWN:
                score += PAWN_SHIELD_BONUS

    king_zone = set(chess.SquareSet(chess.BB_KING_ATTACKS[king_square]))
    king_zone.add(king_square)
    opponent = not color
    for square in king_zone:
        score -= KING_ZONE_ATTACK_PENALTY * len(board.attackers(opponent, square))
    return score


def _castling_rights_score(board: chess.Board, color: bool) -> float:
    score = 0.0
    if board.has_kingside_castling_rights(color):
        score += CASTLING_RIGHT_BONUS
    if board.has_queenside_castling_rights(color):
        score += CASTLING_RIGHT_BONUS
    return score


def _pawn_structure_score(board: chess.Board, color: bool) -> float:
    pawns = list(board.pieces(chess.PAWN, color))
    if not pawns:
        return 0.0

    score = 0.0
    files = [0] * 8
    pawns_by_file: dict[int, list[int]] = {}
    enemy_pawns = list(board.pieces(chess.PAWN, not color))

    for square in pawns:
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)
        files[file_index] += 1
        pawns_by_file.setdefault(file_index, []).append(rank_index)

    for file_index, count in enumerate(files):
        if count > 1:
            score -= DOUBLED_PAWN_PENALTY * (count - 1)

    for square in pawns:
        file_index = chess.square_file(square)
        rank_index = chess.square_rank(square)

        left_has_pawn = file_index > 0 and files[file_index - 1] > 0
        right_has_pawn = file_index < 7 and files[file_index + 1] > 0
        if not left_has_pawn and not right_has_pawn:
            score -= ISOLATED_PAWN_PENALTY

        if _is_passed_pawn(file_index, rank_index, color, enemy_pawns):
            advance = rank_index if color == chess.WHITE else 7 - rank_index
            score += PASSED_PAWN_BONUS_BASE + PASSED_PAWN_BONUS_STEP * advance

    return score


def _is_passed_pawn(
    file_index: int,
    rank_index: int,
    color: bool,
    enemy_pawns: list[chess.Square],
) -> bool:
    for enemy_square in enemy_pawns:
        enemy_file = chess.square_file(enemy_square)
        enemy_rank = chess.square_rank(enemy_square)
        if abs(enemy_file - file_index) > 1:
            continue
        if color == chess.WHITE and enemy_rank > rank_index:
            return False
        if color == chess.BLACK and enemy_rank < rank_index:
            return False
    return True


class SearchTimeout(Exception):
    pass


@dataclass
class TTEntry:
    depth: int
    score: float
    flag: str
    best_move_uci: str | None


@dataclass
class SearchStats:
    positions_this_turn: int = 0
    total_positions: int = 0
    last_elapsed_seconds: float = 0.0
    last_completed_depth: int = 0


@dataclass
class BotPlayer:
    genome: NeuralGenome | PolicyValueModel | None = None
    search_top_k: int = 12
    search_ply: int = 1
    noise: float = 0.02
    policy_temperature: float = 0.0
    parallel_root_workers: int = 1
    think_time_limit: float | None = None

    def __post_init__(self) -> None:
        self._tt: dict[tuple, TTEntry] = {}
        self._deadline: float | None = None
        self._current_positions_examined = 0
        self._total_positions_examined = 0
        self._last_elapsed_seconds = 0.0
        self._last_completed_depth = 0
        self._killer_moves: dict[int, list[str]] = {}
        self._history_heuristic: dict[tuple[int, int], float] = {}

    def choose_move(
        self,
        board: chess.Board,
        rng: np.random.Generator | None = None,
    ) -> chess.Move:
        started_at = time.monotonic()
        self._current_positions_examined = 0
        self._last_completed_depth = 0
        legal_moves = list(board.legal_moves)
        if len(legal_moves) == 1:
            move = legal_moves[0]
            self._finish_search_stats(started_at, completed_depth=0)
            return move

        if self.think_time_limit is not None and self.think_time_limit > 0.0:
            move = self._choose_move_timed(board, legal_moves, rng)
            self._finish_search_stats(started_at, completed_depth=self._last_completed_depth)
            return move

        if (
            isinstance(self.genome, PolicyValueModel)
            and self.search_ply <= 1
            and rng is not None
            and self.policy_temperature > 0.0
        ):
            move = self._sample_policy_move(board, legal_moves, rng)
            self._finish_search_stats(started_at, completed_depth=1)
            return move

        best_candidates, completed_depth, root_moves = self._iterative_root_search(
            board,
            legal_moves,
            max_depth=max(1, self.search_ply),
        )
        candidates = best_candidates if best_candidates is not None else [(0.0, root_moves[0])]
        move = self._select_candidate(candidates, board.turn == chess.WHITE, rng)
        self._finish_search_stats(started_at, completed_depth=completed_depth)
        return move

    def _choose_move_timed(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: np.random.Generator | None,
    ) -> chess.Move:
        if (
            isinstance(self.genome, PolicyValueModel)
            and rng is not None
            and self.policy_temperature > 0.0
            and self.search_ply <= 1
        ):
            return self._sample_policy_move(board, legal_moves, rng)

        self._deadline = time.monotonic() + max(float(self.think_time_limit or 0.0), 0.001)
        try:
            best_candidates, best_depth, root_moves = self._iterative_root_search(board, legal_moves, max_depth=64)
        except SearchTimeout:
            best_candidates, best_depth, root_moves = None, 0, self._root_moves(board, legal_moves)
        finally:
            self._deadline = None

        if best_candidates:
            self._last_completed_depth = best_depth
            return self._select_candidate(best_candidates, board.turn == chess.WHITE, rng)
        if best_depth == 0:
            return root_moves[0]
        self._last_completed_depth = best_depth
        return root_moves[0]

    def _iterative_root_search(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        *,
        max_depth: int,
    ) -> tuple[list[tuple[float, chess.Move]] | None, int, list[chess.Move]]:
        best_candidates: list[tuple[float, chess.Move]] | None = None
        best_depth = 0
        root_moves = self._root_moves(board, legal_moves)
        previous_best_score: float | None = None
        for depth in range(1, max_depth + 1):
            self._check_deadline()
            candidates = self._score_root_moves_with_aspiration(
                board,
                root_moves,
                depth=depth,
                expected_score=previous_best_score,
            )
            best_candidates = candidates
            best_depth = depth
            ordered = sorted(candidates, key=lambda item: item[0], reverse=board.turn == chess.WHITE)
            root_moves = [move for _, move in ordered]
            if ordered:
                previous_best_score = ordered[0][0]
        return best_candidates, best_depth, root_moves

    def _score_root_moves_with_aspiration(
        self,
        board: chess.Board,
        root_moves: list[chess.Move],
        *,
        depth: int,
        expected_score: float | None,
    ) -> list[tuple[float, chess.Move]]:
        if expected_score is None or depth <= 1:
            return self._score_root_moves(board, root_moves, depth=depth)

        window = ASPIRATION_WINDOW
        for _attempt in range(4):
            alpha = max(-MATE_SCORE, expected_score - window)
            beta = min(MATE_SCORE, expected_score + window)
            candidates = self._score_root_moves(board, root_moves, depth=depth, alpha=alpha, beta=beta)
            if not candidates:
                return candidates
            scores = [score for score, _move in candidates]
            if min(scores) <= alpha or max(scores) >= beta:
                window *= 2.0
                continue
            return candidates
        return self._score_root_moves(board, root_moves, depth=depth)

    def _root_moves(self, board: chess.Board, legal_moves: list[chess.Move]) -> list[chess.Move]:
        if isinstance(self.genome, PolicyValueModel):
            return self._ordered_moves(board, reverse=board.turn == chess.WHITE)
        return legal_moves

    def _select_candidate(
        self,
        candidates: list[tuple[float, chess.Move]],
        reverse: bool,
        rng: np.random.Generator | None,
    ) -> chess.Move:
        candidates.sort(key=lambda item: item[0], reverse=reverse)
        shortlist = candidates[: max(1, min(self.search_top_k, len(candidates)))]
        if rng is None or self.noise <= 0.0:
            return shortlist[0][1]

        scored = []
        for score, move in shortlist:
            scored.append((score + float(rng.normal(0.0, self.noise)), move))
        scored.sort(key=lambda item: item[0], reverse=reverse)
        return scored[0][1]

    def _score_root_moves(
        self,
        board: chess.Board,
        root_moves: list[chess.Move],
        depth: int | None = None,
        alpha: float = -MATE_SCORE,
        beta: float = MATE_SCORE,
    ) -> list[tuple[float, chess.Move]]:
        search_depth = max(0, (self.search_ply if depth is None else depth) - 1)
        if (
            self.parallel_root_workers <= 1
            or search_depth <= 0
            or len(root_moves) <= 1
            or self._deadline is not None
        ):
            return [self._score_single_root_move(board, move, search_depth, alpha=alpha, beta=beta) for move in root_moves]

        worker_count = max(1, min(self.parallel_root_workers, len(root_moves)))
        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            return list(
                executor.map(
                    lambda move: self._score_single_root_move(board, move, search_depth, alpha=alpha, beta=beta),
                    root_moves,
                )
            )

    def _score_single_root_move(
        self,
        board: chess.Board,
        move: chess.Move,
        search_depth: int,
        alpha: float,
        beta: float,
    ) -> tuple[float, chess.Move]:
        branch = board.copy(stack=True)
        branch.push(move)
        score = self._search(
            branch,
            depth=search_depth,
            alpha=alpha,
            beta=beta,
        )
        return score, move

    def _search(
        self,
        board: chess.Board,
        depth: int,
        alpha: float,
        beta: float,
        ply: int = 0,
        allow_null: bool = True,
    ) -> float:
        self._current_positions_examined += 1
        self._check_deadline()
        if board.is_game_over(claim_draw=True):
            return self._evaluate_board(board)
        if depth <= 0:
            return self._quiescence(board, alpha, beta)

        key = self._tt_key(board)
        entry = self._tt.get(key)
        if entry is not None and entry.depth >= depth:
            if entry.flag == TT_EXACT:
                return entry.score
            if entry.flag == TT_LOWER:
                alpha = max(alpha, entry.score)
            elif entry.flag == TT_UPPER:
                beta = min(beta, entry.score)
            if alpha >= beta:
                return entry.score

        original_alpha = alpha
        original_beta = beta
        reverse = board.turn == chess.WHITE
        ordered_moves = self._ordered_moves(board, reverse=reverse, ply=ply, tt_entry=entry)
        best_move_uci: str | None = None
        found_any = False
        parent_in_check = board.is_check()

        if (
            allow_null
            and depth >= 3
            and not parent_in_check
            and self._has_major_or_minor_material(board, board.turn)
        ):
            board.push(chess.Move.null())
            null_score = self._search(
                board,
                depth=max(0, depth - 1 - NULL_MOVE_REDUCTION),
                alpha=alpha,
                beta=beta,
                ply=ply + 1,
                allow_null=False,
            )
            board.pop()
            if reverse and null_score >= beta:
                return null_score
            if not reverse and null_score <= alpha:
                return null_score

        if depth <= 2 and not parent_in_check:
            stand_pat = self._evaluate_board(board)
            futility_margin = FUTILITY_MARGIN_DEPTH_1 if depth == 1 else FUTILITY_MARGIN_DEPTH_2
            if reverse and stand_pat + futility_margin <= alpha:
                return stand_pat
            if not reverse and stand_pat - futility_margin >= beta:
                return stand_pat

        if reverse:
            value = -MATE_SCORE
            for move_index, move in enumerate(ordered_moves, start=1):
                self._check_deadline()
                move_is_tactical = self._is_tactical_move(board, move)
                board.push(move)
                if not found_any:
                    child_value = self._search(board, depth - 1, alpha, beta, ply + 1)
                    found_any = True
                else:
                    reduced_depth = depth - 1
                    if (
                        depth >= LMR_MIN_DEPTH
                        and move_index >= LMR_MIN_MOVE_INDEX
                        and not parent_in_check
                        and not move_is_tactical
                    ):
                        reduced_depth = max(0, reduced_depth - 1)
                    child_value = self._search(
                        board,
                        reduced_depth,
                        alpha,
                        alpha + 1,
                        ply + 1,
                    )
                    if child_value > alpha and reduced_depth != depth - 1:
                        child_value = self._search(board, depth - 1, alpha, alpha + 1, ply + 1)
                    if child_value > alpha:
                        child_value = self._search(board, depth - 1, alpha, beta, ply + 1)
                board.pop()
                if child_value > value:
                    value = child_value
                    best_move_uci = move.uci()
                alpha = max(alpha, value)
                if alpha >= beta:
                    self._record_beta_cutoff(move, depth, ply, move_is_tactical)
                    break
        else:
            value = MATE_SCORE
            for move_index, move in enumerate(ordered_moves, start=1):
                self._check_deadline()
                move_is_tactical = self._is_tactical_move(board, move)
                board.push(move)
                if not found_any:
                    child_value = self._search(board, depth - 1, alpha, beta, ply + 1)
                    found_any = True
                else:
                    reduced_depth = depth - 1
                    if (
                        depth >= LMR_MIN_DEPTH
                        and move_index >= LMR_MIN_MOVE_INDEX
                        and not parent_in_check
                        and not move_is_tactical
                    ):
                        reduced_depth = max(0, reduced_depth - 1)
                    child_value = self._search(
                        board,
                        reduced_depth,
                        beta - 1,
                        beta,
                        ply + 1,
                    )
                    if child_value < beta and reduced_depth != depth - 1:
                        child_value = self._search(board, depth - 1, beta - 1, beta, ply + 1)
                    if child_value < beta:
                        child_value = self._search(board, depth - 1, alpha, beta, ply + 1)
                board.pop()
                if child_value < value:
                    value = child_value
                    best_move_uci = move.uci()
                beta = min(beta, value)
                if alpha >= beta:
                    self._record_beta_cutoff(move, depth, ply, move_is_tactical)
                    break

        flag = TT_EXACT
        if value <= original_alpha:
            flag = TT_UPPER
        elif value >= original_beta:
            flag = TT_LOWER
        self._tt[key] = TTEntry(depth=depth, score=value, flag=flag, best_move_uci=best_move_uci)
        return value

    def _quiescence(
        self,
        board: chess.Board,
        alpha: float,
        beta: float,
    ) -> float:
        self._current_positions_examined += 1
        self._check_deadline()
        if board.is_game_over(claim_draw=True):
            return self._evaluate_board(board)

        stand_pat = self._evaluate_board(board)
        reverse = board.turn == chess.WHITE

        if reverse:
            if stand_pat >= beta:
                return stand_pat
            alpha = max(alpha, stand_pat)
            best_value = stand_pat
            for move in self._quiescence_moves(board):
                board.push(move)
                child_value = self._quiescence(board, alpha, beta)
                board.pop()
                if child_value > best_value:
                    best_value = child_value
                alpha = max(alpha, best_value)
                if alpha >= beta:
                    break
            return best_value

        if stand_pat <= alpha:
            return stand_pat
        beta = min(beta, stand_pat)
        best_value = stand_pat
        for move in self._quiescence_moves(board):
            board.push(move)
            child_value = self._quiescence(board, alpha, beta)
            board.pop()
            if child_value < best_value:
                best_value = child_value
            beta = min(beta, best_value)
            if alpha >= beta:
                break
        return best_value

    def _quiescence_moves(self, board: chess.Board) -> list[chess.Move]:
        if board.is_check():
            return sorted(list(board.legal_moves), key=lambda move: self._move_order_key(board, move), reverse=True)

        tactical_moves = [
            move
            for move in board.legal_moves
            if board.is_capture(move) or move.promotion is not None
        ]
        tactical_moves.sort(key=lambda move: self._move_order_key(board, move), reverse=True)
        return tactical_moves

    def _ordered_moves(
        self,
        board: chess.Board,
        reverse: bool,
        ply: int = 0,
        tt_entry: TTEntry | None = None,
    ) -> list[chess.Move]:
        tt_move = None
        if tt_entry is not None and tt_entry.best_move_uci:
            try:
                tt_candidate = chess.Move.from_uci(tt_entry.best_move_uci)
                if tt_candidate in board.legal_moves:
                    tt_move = tt_candidate
            except ValueError:
                tt_move = None

        if isinstance(self.genome, PolicyValueModel):
            legal_moves = list(board.legal_moves)
            logits = self.genome.policy_logits(board, legal_moves)
            order = np.argsort(-logits)
            limit = max(1, min(self.search_top_k, len(legal_moves)))
            ordered = [legal_moves[int(index)] for index in order[:limit]]
        else:
            ordered = sorted(
                list(board.legal_moves),
                key=lambda move: self._move_order_key(board, move, ply),
                reverse=True,
            )

        if tt_move is not None:
            ordered = [tt_move] + [move for move in ordered if move != tt_move]
        return ordered

    def _move_order_key(self, board: chess.Board, move: chess.Move, ply: int = 0) -> tuple[float, float, float, float]:
        capture_score = 0.0
        if board.is_capture(move):
            victim = board.piece_at(move.to_square)
            if board.is_en_passant(move):
                victim_value = PAWN_VALUE
            else:
                victim_value = MATERIAL_VALUES.get(victim.piece_type, 0.0) if victim is not None else 0.0
            attacker = board.piece_at(move.from_square)
            attacker_value = MATERIAL_VALUES.get(attacker.piece_type, 0.0) if attacker is not None else 0.0
            capture_score = 100.0 + victim_value - (0.1 * attacker_value)

        check_score = 50.0 if board.gives_check(move) else 0.0
        promotion_score = 20.0 if move.promotion is not None else 0.0
        central_score = 5.0 if move.to_square in CENTRAL_SQUARES else 0.0
        killer_score = self._killer_move_score(move, ply)
        history_score = self._history_score(move)
        return (
            check_score + capture_score + promotion_score + central_score + killer_score + history_score,
            capture_score,
            killer_score + history_score,
            central_score,
        )

    def _killer_move_score(self, move: chess.Move, ply: int) -> float:
        killers = self._killer_moves.get(ply, [])
        move_uci = move.uci()
        if killers and killers[0] == move_uci:
            return KILLER_BONUS_1
        if len(killers) > 1 and killers[1] == move_uci:
            return KILLER_BONUS_2
        return 0.0

    def _history_score(self, move: chess.Move) -> float:
        piece_key = (move.from_square, move.to_square)
        return self._history_heuristic.get(piece_key, 0.0) * HISTORY_BONUS_SCALE

    def _record_beta_cutoff(self, move: chess.Move, depth: int, ply: int, is_tactical: bool) -> None:
        if is_tactical:
            return
        move_uci = move.uci()
        killers = self._killer_moves.setdefault(ply, [])
        if move_uci in killers:
            killers.remove(move_uci)
        killers.insert(0, move_uci)
        del killers[2:]
        history_key = (move.from_square, move.to_square)
        self._history_heuristic[history_key] = self._history_heuristic.get(history_key, 0.0) + float(depth * depth)

    def _is_tactical_move(
        self,
        board: chess.Board,
        move: chess.Move,
    ) -> bool:
        if move.promotion is not None:
            return True
        return board.is_capture(move) or board.gives_check(move)

    def _has_major_or_minor_material(self, board: chess.Board, color: bool) -> bool:
        for piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
            if board.pieces(piece_type, color):
                return True
        return False

    def _sample_policy_move(
        self,
        board: chess.Board,
        legal_moves: list[chess.Move],
        rng: np.random.Generator,
    ) -> chess.Move:
        assert isinstance(self.genome, PolicyValueModel)
        distribution = self.genome.policy_distribution(
            board,
            legal_moves,
            temperature=self.policy_temperature,
        )
        if distribution.size == 0:
            return legal_moves[0]
        index = int(rng.choice(len(legal_moves), p=distribution))
        return legal_moves[index]

    def _evaluate_board(self, board: chess.Board) -> float:
        if board.is_checkmate():
            return -MATE_SCORE if board.turn == chess.WHITE else MATE_SCORE
        if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
            return 0.0
        if isinstance(self.genome, PolicyValueModel):
            return float(np.clip(self.genome.value(board), -1.0, 1.0))
        if self.genome is None:
            return square_control_eval(board)
        net_value = self.genome.evaluate(encode_board(board))
        score = net_value + normalized_square_control_eval(board)
        return float(np.clip(score, -1.0, 1.0))

    def _tt_key(self, board: chess.Board) -> tuple:
        if hasattr(board, "_transposition_key"):
            key = board._transposition_key()
            if isinstance(key, tuple):
                return key
            return (key,)
        return (
            board.board_fen(),
            board.turn,
            board.castling_rights,
            board.ep_square,
            board.halfmove_clock,
        )

    def _check_deadline(self) -> None:
        if self._deadline is not None and time.monotonic() >= self._deadline:
            raise SearchTimeout()

    def _finish_search_stats(self, started_at: float, completed_depth: int) -> None:
        self._last_elapsed_seconds = max(0.0, time.monotonic() - started_at)
        self._total_positions_examined += self._current_positions_examined
        self._last_completed_depth = completed_depth

    def search_stats(self) -> SearchStats:
        return SearchStats(
            positions_this_turn=self._current_positions_examined,
            total_positions=self._total_positions_examined,
            last_elapsed_seconds=self._last_elapsed_seconds,
            last_completed_depth=self._last_completed_depth,
        )

    def best_reply_after(
        self,
        board: chess.Board,
        move: chess.Move,
        *,
        search_ply: int | None = None,
        think_time_limit: float | None = None,
    ) -> chess.Move | None:
        if move not in board.legal_moves:
            return None
        branch = board.copy(stack=True)
        branch.push(move)
        if branch.is_game_over(claim_draw=True):
            return None

        original_search_ply = self.search_ply
        original_think_time_limit = self.think_time_limit
        saved_stats = (
            self._current_positions_examined,
            self._total_positions_examined,
            self._last_elapsed_seconds,
            self._last_completed_depth,
            self._deadline,
        )
        try:
            if search_ply is not None:
                self.search_ply = max(1, int(search_ply))
            if think_time_limit is not None:
                self.think_time_limit = max(0.001, float(think_time_limit))
            return self.choose_move(branch, rng=None)
        finally:
            self.search_ply = original_search_ply
            self.think_time_limit = original_think_time_limit
            (
                self._current_positions_examined,
                self._total_positions_examined,
                self._last_elapsed_seconds,
                self._last_completed_depth,
                self._deadline,
            ) = saved_stats


def choose_human_move(board: chess.Board) -> chess.Move:
    while True:
        raw = input("move> ").strip()
        try:
            move = board.parse_san(raw)
            return move
        except ValueError:
            try:
                move = chess.Move.from_uci(raw)
                if move in board.legal_moves:
                    return move
            except ValueError:
                pass
        print("Enter a legal move in SAN or UCI form.")
