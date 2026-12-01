from __future__ import annotations

from dataclasses import dataclass
import copy
import numpy as np


INPUT_SIZE = 12 * 64 + 10


@dataclass
class NeuralGenome:
    input_size: int
    hidden_sizes: tuple[int, ...]
    weights: list[np.ndarray]
    biases: list[np.ndarray]

    @classmethod
    def random(
        cls,
        rng: np.random.Generator,
        input_size: int = INPUT_SIZE,
        hidden_sizes: tuple[int, ...] = (128, 64),
    ) -> "NeuralGenome":
        dims = (input_size, *hidden_sizes, 1)
        weights = []
        biases = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            scale = np.sqrt(2.0 / max(fan_in, 1))
            weights.append(rng.normal(0.0, scale, size=(fan_out, fan_in)).astype(np.float32))
            biases.append(rng.normal(0.0, 0.05, size=(fan_out,)).astype(np.float32))
        return cls(input_size=input_size, hidden_sizes=hidden_sizes, weights=weights, biases=biases)

    def clone(self) -> "NeuralGenome":
        return copy.deepcopy(self)

    def evaluate(self, encoded_board: np.ndarray) -> float:
        x = encoded_board.astype(np.float32, copy=False)
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            x = np.tanh(weight @ x + bias)
        out = self.weights[-1] @ x + self.biases[-1]
        return float(np.tanh(out[0]))

    def mutate(
        self,
        rng: np.random.Generator,
        mutation_rate: float,
        mutation_scale: float,
    ) -> "NeuralGenome":
        child = self.clone()
        for index in range(len(child.weights)):
            weight_mask = rng.random(child.weights[index].shape) < mutation_rate
            bias_mask = rng.random(child.biases[index].shape) < mutation_rate
            child.weights[index] = child.weights[index] + weight_mask * rng.normal(
                0.0, mutation_scale, size=child.weights[index].shape
            ).astype(np.float32)
            child.biases[index] = child.biases[index] + bias_mask * rng.normal(
                0.0, mutation_scale, size=child.biases[index].shape
            ).astype(np.float32)
        return child

    def crossover(self, other: "NeuralGenome", rng: np.random.Generator) -> "NeuralGenome":
        child = self.clone()
        for index in range(len(child.weights)):
            weight_mask = rng.random(child.weights[index].shape) < 0.5
            bias_mask = rng.random(child.biases[index].shape) < 0.5
            child.weights[index] = np.where(weight_mask, child.weights[index], other.weights[index])
            child.biases[index] = np.where(bias_mask, child.biases[index], other.biases[index])
        return child
