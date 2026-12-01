from __future__ import annotations

from dataclasses import dataclass
import math

import chess
import numpy as np

from .encoding import encode_board


MOVE_FEATURE_SIZE = 64 + 64 + 5 + 6 + 6 + 4


PROMOTION_INDEX = {
    None: 0,
    chess.QUEEN: 1,
    chess.ROOK: 2,
    chess.BISHOP: 3,
    chess.KNIGHT: 4,
}


def _piece_plane_index(piece_type: int | None) -> int | None:
    if piece_type is None:
        return None
    return piece_type - 1


def encode_move(board: chess.Board, move: chess.Move) -> np.ndarray:
    features = np.zeros(MOVE_FEATURE_SIZE, dtype=np.float32)
    offset = 0

    features[offset + move.from_square] = 1.0
    offset += 64
    features[offset + move.to_square] = 1.0
    offset += 64
    features[offset + PROMOTION_INDEX.get(move.promotion, 0)] = 1.0
    offset += 5

    moving_piece = board.piece_at(move.from_square)
    moving_index = _piece_plane_index(moving_piece.piece_type if moving_piece else None)
    if moving_index is not None:
        features[offset + moving_index] = 1.0
    offset += 6

    captured_piece = board.piece_at(move.to_square)
    if board.is_en_passant(move):
        captured_piece = chess.Piece(chess.PAWN, not board.turn)
    captured_index = _piece_plane_index(captured_piece.piece_type if captured_piece else None)
    if captured_index is not None:
        features[offset + captured_index] = 1.0
    offset += 6

    features[offset + 0] = float(board.is_capture(move))
    features[offset + 1] = float(board.gives_check(move))
    features[offset + 2] = float(board.is_castling(move))
    features[offset + 3] = float(board.is_en_passant(move))
    return features


@dataclass
class TrainingExample:
    board_features: np.ndarray
    move_features: np.ndarray
    target_index: int
    value_target: float

    def to_payload(self) -> dict[str, np.ndarray | int | float]:
        return {
            "board_features": self.board_features.astype(np.float32, copy=False),
            "move_features": self.move_features.astype(np.float32, copy=False),
            "target_index": int(self.target_index),
            "value_target": float(self.value_target),
        }

    @classmethod
    def from_payload(cls, payload: dict[str, np.ndarray | int | float]) -> "TrainingExample":
        return cls(
            board_features=np.asarray(payload["board_features"], dtype=np.float32),
            move_features=np.asarray(payload["move_features"], dtype=np.float32),
            target_index=int(payload["target_index"]),
            value_target=float(payload["value_target"]),
        )


@dataclass
class TrainMetrics:
    total_loss: float
    policy_loss: float
    value_loss: float
    examples: int
    policy_accuracy: float
    value_mae: float


class PolicyValueModel:
    def __init__(
        self,
        board_input_size: int,
        trunk_hidden_sizes: tuple[int, int],
        policy_hidden_size: int,
        value_hidden_size: int,
        weights: dict[str, np.ndarray],
    ):
        self.board_input_size = board_input_size
        self.trunk_hidden_sizes = trunk_hidden_sizes
        self.policy_hidden_size = policy_hidden_size
        self.value_hidden_size = value_hidden_size
        self.weights = weights

    @classmethod
    def random(
        cls,
        rng: np.random.Generator,
        board_input_size: int = len(encode_board(chess.Board())),
        trunk_hidden_sizes: tuple[int, int] = (192, 96),
        policy_hidden_size: int = 96,
        value_hidden_size: int = 64,
    ) -> "PolicyValueModel":
        h1, h2 = trunk_hidden_sizes
        weights = {
            "w1": _randn(rng, (h1, board_input_size), board_input_size),
            "b1": np.zeros(h1, dtype=np.float32),
            "w2": _randn(rng, (h2, h1), h1),
            "b2": np.zeros(h2, dtype=np.float32),
            "wp1": _randn(rng, (policy_hidden_size, h2 + MOVE_FEATURE_SIZE), h2 + MOVE_FEATURE_SIZE),
            "bp1": np.zeros(policy_hidden_size, dtype=np.float32),
            "wp2": _randn(rng, (policy_hidden_size,), policy_hidden_size),
            "bp2": np.zeros(1, dtype=np.float32),
            "wv1": _randn(rng, (value_hidden_size, h2), h2),
            "bv1": np.zeros(value_hidden_size, dtype=np.float32),
            "wv2": _randn(rng, (value_hidden_size,), value_hidden_size),
            "bv2": np.zeros(1, dtype=np.float32),
        }
        return cls(
            board_input_size=board_input_size,
            trunk_hidden_sizes=trunk_hidden_sizes,
            policy_hidden_size=policy_hidden_size,
            value_hidden_size=value_hidden_size,
            weights=weights,
        )

    def value(self, board: chess.Board) -> float:
        board_features = encode_board(board)
        _, _, trunk = self._forward_trunk(board_features)
        return self._forward_value(trunk)[-1]

    def policy_logits(self, board: chess.Board, moves: list[chess.Move]) -> np.ndarray:
        if not moves:
            return np.zeros(0, dtype=np.float32)
        board_features = encode_board(board)
        _, _, trunk = self._forward_trunk(board_features)
        move_features = np.stack([encode_move(board, move) for move in moves], axis=0)
        return self._forward_policy(trunk, move_features)[-1]

    def policy_distribution(
        self,
        board: chess.Board,
        moves: list[chess.Move],
        temperature: float = 1.0,
    ) -> np.ndarray:
        logits = self.policy_logits(board, moves)
        return _softmax_with_temperature(logits, temperature)

    def make_example(
        self,
        board: chess.Board,
        target_move: chess.Move,
        value_target: float,
    ) -> TrainingExample:
        legal_moves = list(board.legal_moves)
        move_features = np.stack([encode_move(board, move) for move in legal_moves], axis=0)
        target_index = legal_moves.index(target_move)
        return TrainingExample(
            board_features=encode_board(board),
            move_features=move_features,
            target_index=target_index,
            value_target=float(np.clip(value_target, -1.0, 1.0)),
        )

    def train_examples(
        self,
        examples: list[TrainingExample],
        learning_rate: float,
        epochs: int,
        rng: np.random.Generator,
        l2: float = 1e-5,
    ) -> TrainMetrics:
        if not examples:
            return TrainMetrics(
                total_loss=0.0,
                policy_loss=0.0,
                value_loss=0.0,
                examples=0,
                policy_accuracy=0.0,
                value_mae=0.0,
            )
        total_loss = 0.0
        total_policy = 0.0
        total_value = 0.0
        seen = 0
        for _ in range(epochs):
            order = rng.permutation(len(examples))
            for index in order:
                loss, policy_loss, value_loss = self._train_example(examples[index], learning_rate, l2)
                total_loss += loss
                total_policy += policy_loss
                total_value += value_loss
                seen += 1
        policy_accuracy, value_mae = self.evaluate_examples(examples)
        return TrainMetrics(
            total_loss=total_loss / max(seen, 1),
            policy_loss=total_policy / max(seen, 1),
            value_loss=total_value / max(seen, 1),
            examples=seen,
            policy_accuracy=policy_accuracy,
            value_mae=value_mae,
        )

    def evaluate_examples(self, examples: list[TrainingExample]) -> tuple[float, float]:
        if not examples:
            return 0.0, 0.0
        correct = 0
        total_abs_error = 0.0
        for example in examples:
            _, _, trunk = self._forward_trunk(example.board_features.astype(np.float32, copy=False))
            value = self._forward_value(trunk)[-1]
            logits = self._forward_policy(trunk, example.move_features)[-1]
            if int(np.argmax(logits)) == example.target_index:
                correct += 1
            total_abs_error += abs(float(value) - float(example.value_target))
        count = len(examples)
        return correct / count, total_abs_error / count

    def _train_example(
        self,
        example: TrainingExample,
        learning_rate: float,
        l2: float,
    ) -> tuple[float, float, float]:
        w = self.weights
        x = example.board_features.astype(np.float32, copy=False)

        z1, a1, h = self._forward_trunk(x)
        zv1, av1, value = self._forward_value(h)
        zp1, ap1, logits = self._forward_policy(h, example.move_features)

        probs = _softmax(logits)
        target = example.target_index
        policy_loss = -float(np.log(max(probs[target], 1e-8)))
        value_delta = float(value - example.value_target)
        value_loss = 0.5 * value_delta * value_delta
        l2_loss = 0.5 * l2 * sum(float(np.sum(weight * weight)) for key, weight in w.items() if key.startswith("w"))
        total_loss = policy_loss + value_loss + l2_loss

        grads = {key: np.zeros_like(value) for key, value in w.items()}

        dlogits = probs
        dlogits[target] -= 1.0
        d_h = np.zeros_like(h)

        for move_index in range(example.move_features.shape[0]):
            dlogit = dlogits[move_index]
            grads["wp2"] += dlogit * ap1[move_index]
            grads["bp2"] += dlogit
            dap1 = dlogit * w["wp2"]
            dzp1 = dap1 * (1.0 - ap1[move_index] * ap1[move_index])
            policy_input = np.concatenate([h, example.move_features[move_index]])
            grads["wp1"] += np.outer(dzp1, policy_input)
            grads["bp1"] += dzp1
            d_policy_input = w["wp1"].T @ dzp1
            d_h += d_policy_input[: h.shape[0]]

        dvalue = value_delta * (1.0 - value * value)
        grads["wv2"] += dvalue * av1
        grads["bv2"] += dvalue
        dav1 = dvalue * w["wv2"]
        dzv1 = dav1 * (1.0 - av1 * av1)
        grads["wv1"] += np.outer(dzv1, h)
        grads["bv1"] += dzv1
        d_h += w["wv1"].T @ dzv1

        dz2 = d_h * (1.0 - h * h)
        grads["w2"] += np.outer(dz2, a1)
        grads["b2"] += dz2
        da1 = w["w2"].T @ dz2
        dz1 = da1 * (1.0 - a1 * a1)
        grads["w1"] += np.outer(dz1, x)
        grads["b1"] += dz1

        for key, value in w.items():
            if key.startswith("w"):
                grads[key] += l2 * value
            w[key] = value - learning_rate * grads[key].astype(np.float32, copy=False)

        return total_loss, policy_loss, value_loss

    def _forward_trunk(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        z1 = self.weights["w1"] @ x + self.weights["b1"]
        a1 = np.tanh(z1)
        z2 = self.weights["w2"] @ a1 + self.weights["b2"]
        h = np.tanh(z2)
        return z1, a1, h

    def _forward_value(self, h: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        zv1 = self.weights["wv1"] @ h + self.weights["bv1"]
        av1 = np.tanh(zv1)
        value_pre = float(np.dot(self.weights["wv2"], av1) + self.weights["bv2"][0])
        value = float(np.tanh(value_pre))
        return zv1, av1, value

    def _forward_policy(
        self,
        h: np.ndarray,
        move_features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        repeated = np.repeat(h[None, :], move_features.shape[0], axis=0)
        policy_input = np.concatenate([repeated, move_features], axis=1)
        zp1 = policy_input @ self.weights["wp1"].T + self.weights["bp1"][None, :]
        ap1 = np.tanh(zp1)
        logits = ap1 @ self.weights["wp2"] + self.weights["bp2"][0]
        return zp1, ap1, logits.astype(np.float32, copy=False)


def _randn(rng: np.random.Generator, shape: tuple[int, ...], fan_in: int) -> np.ndarray:
    scale = math.sqrt(2.0 / max(fan_in, 1))
    return rng.normal(0.0, scale, size=shape).astype(np.float32)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted, dtype=np.float32)
    denom = np.sum(exp)
    if denom <= 0:
        return np.full_like(logits, 1.0 / max(len(logits), 1))
    return exp / denom


def _softmax_with_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    if logits.size == 0:
        return logits
    bounded_temp = max(float(temperature), 1e-4)
    shifted = (logits - np.max(logits)) / bounded_temp
    exp = np.exp(shifted, dtype=np.float32)
    denom = np.sum(exp)
    if denom <= 0:
        return np.full_like(logits, 1.0 / max(len(logits), 1))
    return exp / denom
