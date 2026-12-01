from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import pickle
import numpy as np

from .arena import GameResult, play_game
from .network import NeuralGenome
from .player import BotPlayer
from .uci import UciPlayer, engine_exists


@dataclass
class Individual:
    genome: NeuralGenome
    score: float = 0.0
    wins: int = 0
    draws: int = 0
    losses: int = 0


@dataclass
class EvolutionConfig:
    population_size: int = 24
    generations: int = 10
    rounds_per_pair: int = 2
    elite_count: int = 4
    mutation_rate: float = 0.08
    mutation_scale: float = 0.12
    search_top_k: int = 12
    search_ply: int = 1
    random_seed: int = 7
    checkpoint_dir: str = "checkpoints"
    engine_path: str | None = None
    engine_games: int = 0
    engine_time_limit: float = 0.05
    max_plies: int = 200


RESULT_BASE_SCORES = {
    1: 10.0,
    0: 1.0,
    -1: 0.0,
}

LOSS_SHAPING_MAX = 1.0
DRAW_SHAPING_MAX = 1.0
WIN_SHAPING_MAX = 1.5
ENGINE_RESULT_MULTIPLIER = 1.25


@dataclass
class ScoreBreakdown:
    total: float
    base_score: float
    shaping_bonus: float
    repetition_penalty: float
    survival_ratio: float
    material_from_perspective: float
    result_label: str
    quality_label: str


class EvolutionTrainer:
    def __init__(
        self,
        config: EvolutionConfig,
        initial_population: list[Individual] | None = None,
        start_generation: int = 0,
    ):
        self.config = config
        self.start_generation = start_generation
        self.rng = np.random.default_rng(config.random_seed)
        if initial_population is None:
            self.population = [
                Individual(genome=NeuralGenome.random(self.rng))
                for _ in range(config.population_size)
            ]
        else:
            self.population = [Individual(genome=item.genome.clone()) for item in initial_population]

    def evolve(self) -> Individual:
        best = self.population[0]
        for generation_offset in range(1, self.config.generations + 1):
            generation = self.start_generation + generation_offset
            self._reset_scores()
            self._run_round_robin()
            self._run_engine_evaluation()
            self.population.sort(key=lambda item: item.score, reverse=True)
            best = self.population[0]
            self._save_checkpoint(generation, best)
            print(
                f"generation={generation} best_score={best.score:.2f} "
                f"record={best.wins}/{best.draws}/{best.losses}"
            )
            if generation_offset != self.config.generations:
                self.population = self._breed_next_generation()
        return best

    def _reset_scores(self) -> None:
        for individual in self.population:
            individual.score = 0.0
            individual.wins = 0
            individual.draws = 0
            individual.losses = 0

    def _run_round_robin(self) -> None:
        for left in range(len(self.population)):
            for right in range(left + 1, len(self.population)):
                for round_index in range(self.config.rounds_per_pair):
                    if round_index % 2 == 0:
                        white_index, black_index = left, right
                    else:
                        white_index, black_index = right, left
                    self._play_population_game(white_index, black_index)

    def _play_population_game(self, white_index: int, black_index: int) -> None:
        white = BotPlayer(
            self.population[white_index].genome,
            search_top_k=self.config.search_top_k,
            search_ply=getattr(self.config, "search_ply", 1),
            noise=0.03,
        )
        black = BotPlayer(
            self.population[black_index].genome,
            search_top_k=self.config.search_top_k,
            search_ply=getattr(self.config, "search_ply", 1),
            noise=0.03,
        )
        result = play_game(white, black, rng=self.rng, max_plies=self.config.max_plies)
        white_individual = self.population[white_index]
        black_individual = self.population[black_index]
        white_score = score_game_result(
            result,
            perspective=1,
            max_plies=self.config.max_plies,
        )
        black_score = score_game_result(
            result,
            perspective=-1,
            max_plies=self.config.max_plies,
        )
        white_individual.score += white_score
        black_individual.score += black_score
        if result.winner > 0:
            white_individual.wins += 1
            black_individual.losses += 1
        elif result.winner < 0:
            black_individual.wins += 1
            white_individual.losses += 1
        else:
            white_individual.draws += 1
            black_individual.draws += 1

    def _run_engine_evaluation(self) -> None:
        if not engine_exists(self.config.engine_path) or self.config.engine_games <= 0:
            return
        engine = UciPlayer(self.config.engine_path, time_limit=self.config.engine_time_limit)
        try:
            sample_size = min(self.config.engine_games, len(self.population))
            for index in range(sample_size):
                bot = BotPlayer(
                    self.population[index].genome,
                    search_top_k=self.config.search_top_k,
                    search_ply=getattr(self.config, "search_ply", 1),
                )
                if index % 2 == 0:
                    result = play_game(bot, engine, rng=self.rng, max_plies=self.config.max_plies)
                    perspective = result.winner
                    score_perspective = 1
                else:
                    result = play_game(engine, bot, rng=self.rng, max_plies=self.config.max_plies)
                    perspective = -result.winner
                    score_perspective = -1
                self.population[index].score += score_game_result(
                    result,
                    perspective=score_perspective,
                    max_plies=self.config.max_plies,
                    result_multiplier=ENGINE_RESULT_MULTIPLIER,
                )
                if perspective > 0:
                    self.population[index].wins += 1
                elif perspective == 0:
                    self.population[index].draws += 1
                else:
                    self.population[index].losses += 1
        finally:
            engine.close()

    def _breed_next_generation(self) -> list[Individual]:
        elite_count = min(self.config.elite_count, len(self.population))
        elites = [Individual(genome=item.genome.clone()) for item in self.population[:elite_count]]
        next_generation = elites[:]
        parent_pool = self.population[: max(elite_count, len(self.population) // 2)]
        while len(next_generation) < self.config.population_size:
            parent_a = parent_pool[int(self.rng.integers(0, len(parent_pool)))]
            parent_b = parent_pool[int(self.rng.integers(0, len(parent_pool)))]
            child = parent_a.genome.crossover(parent_b.genome, self.rng).mutate(
                self.rng,
                mutation_rate=self.config.mutation_rate,
                mutation_scale=self.config.mutation_scale,
            )
            next_generation.append(Individual(genome=child))
        return next_generation

    def _save_checkpoint(self, generation: int, best: Individual) -> None:
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "generation": generation,
            "config": self.config,
            "population": self.population,
            "best": best,
        }
        save_checkpoint_payload(payload, checkpoint_dir / f"generation_{generation:04d}.pkl")
        save_checkpoint_payload(payload, checkpoint_dir / "latest.pkl")


def load_checkpoint(path: str) -> dict:
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


def save_checkpoint_payload(payload: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(payload, handle)


def score_game_result(
    result: GameResult,
    perspective: int,
    max_plies: int,
    result_multiplier: float = 1.0,
) -> float:
    return score_game_result_breakdown(
        result,
        perspective=perspective,
        max_plies=max_plies,
        result_multiplier=result_multiplier,
    ).total


def score_game_result_breakdown(
    result: GameResult,
    perspective: int,
    max_plies: int,
    result_multiplier: float = 1.0,
) -> ScoreBreakdown:
    perspective_winner = result.winner * perspective
    base_score = RESULT_BASE_SCORES[perspective_winner] * result_multiplier
    material_from_perspective = result.final_material * perspective
    survival_ratio = min(result.plies / max(max_plies, 1), 1.0)
    repetition_penalty = min(result.repetition_count * 0.12, 0.6)
    result_label = "win" if perspective_winner > 0 else "draw" if perspective_winner == 0 else "loss"

    if perspective_winner < 0:
        loss_quality = (
            1.5 * survival_ratio
            + 1.1 * np.clip(material_from_perspective + 1.0, 0.0, 2.0) / 2.0
            + 0.4 * float(result.outcome != "checkmate")
        )
        shaping = min(loss_quality, LOSS_SHAPING_MAX) - repetition_penalty
        total = max(base_score, base_score + shaping)
        return ScoreBreakdown(
            total=total,
            base_score=base_score,
            shaping_bonus=max(0.0, total - base_score),
            repetition_penalty=repetition_penalty,
            survival_ratio=survival_ratio,
            material_from_perspective=material_from_perspective,
            result_label=result_label,
            quality_label="quality of loss",
        )

    if perspective_winner == 0:
        draw_quality = 0.5 * survival_ratio + 0.5 * np.clip(material_from_perspective + 1.0, 0.0, 2.0) / 2.0
        shaping = min(draw_quality, DRAW_SHAPING_MAX) - repetition_penalty
        total = max(base_score, base_score + shaping)
        return ScoreBreakdown(
            total=total,
            base_score=base_score,
            shaping_bonus=max(0.0, total - base_score),
            repetition_penalty=repetition_penalty,
            survival_ratio=survival_ratio,
            material_from_perspective=material_from_perspective,
            result_label=result_label,
            quality_label="quality of draw",
        )

    win_quality = (
        0.8 * (1.0 - survival_ratio)
        + 0.7 * np.clip(material_from_perspective + 1.0, 0.0, 2.0) / 2.0
    )
    shaping = min(win_quality, WIN_SHAPING_MAX) - repetition_penalty
    total = max(base_score, base_score + shaping)
    return ScoreBreakdown(
        total=total,
        base_score=base_score,
        shaping_bonus=max(0.0, total - base_score),
        repetition_penalty=repetition_penalty,
        survival_ratio=survival_ratio,
        material_from_perspective=material_from_perspective,
        result_label=result_label,
        quality_label="quality of win",
    )
