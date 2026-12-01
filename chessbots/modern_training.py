from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import chess
import numpy as np

from .arena import build_game_result_from_board
from .evolution import Individual, load_checkpoint, save_checkpoint_payload
from .modern_model import PolicyValueModel, TrainMetrics, TrainingExample
from .player import BotPlayer
from .uci import UciPlayer, engine_exists


@dataclass
class ModernTrainingConfig:
    iterations: int = 24
    teacher_games_per_iteration: int = 24
    self_play_games_per_iteration: int = 8
    epochs_per_iteration: int = 3
    learning_rate: float = 0.0025
    teacher_value_blend: float = 0.75
    random_seed: int = 7
    checkpoint_dir: str = "checkpoints"
    engine_path: str | None = None
    engine_time_limit: float = 0.05
    max_plies: int = 160
    search_top_k: int = 8
    search_ply: int = 1
    random_opening_plies: int = 4
    replay_buffer_size: int = 24000
    replay_sample_size: int = 6000
    self_play_policy_temperature: float = 1.0
    self_play_temperature_decay: float = 0.92
    min_self_play_policy_temperature: float = 0.15
    teacher_workers: int = 2
    self_play_workers: int = 4


class ModernTrainer:
    def __init__(
        self,
        config: ModernTrainingConfig,
        model: PolicyValueModel | None = None,
        start_iteration: int = 0,
        reporter: object | None = None,
        replay_buffer: list[TrainingExample] | None = None,
    ):
        self.config = config
        self.model = model or PolicyValueModel.random(np.random.default_rng(config.random_seed))
        self.start_iteration = start_iteration
        self.rng = np.random.default_rng(config.random_seed)
        self.reporter = reporter
        self.replay_buffer: list[TrainingExample] = list(replay_buffer or [])

    def _notify(self, method: str, *args: object) -> None:
        if self.reporter is None:
            return
        callback = getattr(self.reporter, method, None)
        if callback is None:
            return
        callback(*args)

    def train(self) -> PolicyValueModel:
        if self.config.teacher_games_per_iteration > 0 and not engine_exists(self.config.engine_path):
            raise ValueError(f"Teacher engine not found: {self.config.engine_path}")

        scheduled_games = (
            self.config.iterations
            * (self.config.teacher_games_per_iteration + self.config.self_play_games_per_iteration)
        )
        self._notify(
            "on_training_start",
            self.start_iteration,
            self.start_iteration + self.config.iterations,
            scheduled_games,
        )
        completed_games = 0
        for offset in range(1, self.config.iterations + 1):
            iteration = self.start_iteration + offset
            teacher_summary = {"wins": 0, "draws": 0, "losses": 0}
            selfplay_summary = {"wins": 0, "draws": 0, "losses": 0}
            self._notify("on_iteration_start", iteration, completed_games)

            if self.config.teacher_games_per_iteration > 0:
                new_examples, teacher_summary = self._collect_teacher_examples(iteration, completed_games)
                self._add_examples_to_buffer(new_examples)
                completed_games += self.config.teacher_games_per_iteration
            if self.config.self_play_games_per_iteration > 0:
                new_examples, selfplay_summary = self._collect_self_play_examples(iteration, completed_games)
                self._add_examples_to_buffer(new_examples)
                completed_games += self.config.self_play_games_per_iteration

            examples = self._sample_training_examples()
            metrics = self.model.train_examples(
                examples,
                learning_rate=self.config.learning_rate,
                epochs=self.config.epochs_per_iteration,
                rng=self.rng,
            )
            self._save_checkpoint(iteration, metrics, teacher_summary, selfplay_summary, len(examples))
            self._notify(
                "on_iteration_complete",
                iteration,
                metrics,
                teacher_summary,
                selfplay_summary,
                completed_games,
                len(self.replay_buffer),
            )
            print(
                f"iteration={iteration} examples={len(examples)} replay={len(self.replay_buffer)} "
                f"loss={metrics.total_loss:.4f} policy={metrics.policy_loss:.4f} value={metrics.value_loss:.4f} "
                f"acc={metrics.policy_accuracy:.3f} value_mae={metrics.value_mae:.3f} "
                f"teacher_wdl={teacher_summary['wins']}/{teacher_summary['draws']}/{teacher_summary['losses']} "
                f"self_wdl={selfplay_summary['wins']}/{selfplay_summary['draws']}/{selfplay_summary['losses']}"
            )

        self._notify("on_training_complete", self.model)
        return self.model

    def _collect_teacher_examples(
        self,
        iteration: int,
        completed_offset: int,
    ) -> tuple[list[TrainingExample], dict[str, int]]:
        return self._run_parallel_chunks(
            total_games=self.config.teacher_games_per_iteration,
            worker_limit=self.config.teacher_workers,
            worker_fn=lambda indexes, seed: self._run_teacher_chunk(indexes, iteration, completed_offset, seed),
        )

    def _collect_self_play_examples(
        self,
        iteration: int,
        completed_offset: int,
    ) -> tuple[list[TrainingExample], dict[str, int]]:
        return self._run_parallel_chunks(
            total_games=self.config.self_play_games_per_iteration,
            worker_limit=self.config.self_play_workers,
            worker_fn=lambda indexes, seed: self._run_self_play_chunk(indexes, iteration, completed_offset, seed),
        )

    def _run_parallel_chunks(
        self,
        total_games: int,
        worker_limit: int,
        worker_fn,
    ) -> tuple[list[TrainingExample], dict[str, int]]:
        if total_games <= 0:
            return [], {"wins": 0, "draws": 0, "losses": 0}
        worker_count = max(1, min(worker_limit, total_games))
        chunks = [list(range(worker_index, total_games, worker_count)) for worker_index in range(worker_count)]
        chunks = [chunk for chunk in chunks if chunk]
        seeds = [int(value) for value in self.rng.integers(0, 2**31 - 1, size=len(chunks))]
        if len(chunks) == 1:
            return worker_fn(chunks[0], seeds[0])

        collected: list[tuple[list[TrainingExample], dict[str, int]]] = []
        with ThreadPoolExecutor(max_workers=len(chunks)) as executor:
            futures = [
                executor.submit(worker_fn, chunk, seed)
                for chunk, seed in zip(chunks, seeds, strict=True)
            ]
            for future in as_completed(futures):
                collected.append(future.result())

        examples: list[TrainingExample] = []
        summary = {"wins": 0, "draws": 0, "losses": 0}
        for chunk_examples, chunk_summary in collected:
            examples.extend(chunk_examples)
            for key in summary:
                summary[key] += chunk_summary[key]
        return examples, summary

    def _run_teacher_chunk(
        self,
        game_indexes: list[int],
        iteration: int,
        completed_offset: int,
        seed: int,
    ) -> tuple[list[TrainingExample], dict[str, int]]:
        rng = np.random.default_rng(seed)
        teacher = UciPlayer(self.config.engine_path or "", time_limit=self.config.engine_time_limit)
        bot = BotPlayer(
            self.model,
            search_top_k=self.config.search_top_k,
            search_ply=self.config.search_ply,
            noise=0.0,
        )
        examples: list[TrainingExample] = []
        summary = {"wins": 0, "draws": 0, "losses": 0}
        try:
            for game_index in game_indexes:
                board = chess.Board()
                model_is_white = game_index % 2 == 0
                history: list[tuple[chess.Board, chess.Move, float]] = []
                game_id = f"teacher-{iteration}-{game_index + 1}"
                white_label = "model" if model_is_white else "Stockfish"
                black_label = "Stockfish" if model_is_white else "model"
                self._notify(
                    "on_game_start",
                    iteration,
                    completed_offset + game_index,
                    game_id,
                    board,
                    white_label,
                    black_label,
                    "teacher",
                )
                for ply in range(self.config.max_plies):
                    if board.is_game_over(claim_draw=True):
                        break
                    teacher_move, teacher_value = teacher.best_move_and_value(board)
                    history.append((board.copy(stack=True), teacher_move, teacher_value))

                    if ply < self.config.random_opening_plies:
                        legal_moves = list(board.legal_moves)
                        chosen_move = legal_moves[int(rng.integers(0, len(legal_moves)))]
                    else:
                        side_is_model = (board.turn == chess.WHITE and model_is_white) or (
                            board.turn == chess.BLACK and not model_is_white
                        )
                        chosen_move = bot.choose_move(board, rng=rng) if side_is_model else teacher_move
                    board.push(chosen_move)
                    self._notify("on_game_update", game_id, board, len(board.move_stack))

                result = build_game_result_from_board(
                    board,
                    forced_winner=0 if not board.is_game_over(claim_draw=True) else None,
                    forced_outcome="max-plies" if not board.is_game_over(claim_draw=True) else None,
                )
                perspective = result.winner if model_is_white else -result.winner
                if perspective > 0:
                    summary["wins"] += 1
                elif perspective < 0:
                    summary["losses"] += 1
                else:
                    summary["draws"] += 1

                for past_board, teacher_move, teacher_value in history:
                    outcome_target = float(result.winner if past_board.turn == chess.WHITE else -result.winner)
                    blended_target = self._blend_teacher_target(teacher_value, outcome_target)
                    examples.append(self.model.make_example(past_board, teacher_move, blended_target))

                self._notify(
                    "on_game_complete",
                    iteration,
                    completed_offset + game_index + 1,
                    game_id,
                    board,
                    white_label,
                    black_label,
                    "teacher",
                    result,
                )
        finally:
            teacher.close()
        return examples, summary

    def _run_self_play_chunk(
        self,
        game_indexes: list[int],
        iteration: int,
        completed_offset: int,
        seed: int,
    ) -> tuple[list[TrainingExample], dict[str, int]]:
        rng = np.random.default_rng(seed)
        temperature = self._self_play_temperature(iteration)
        bot_white = BotPlayer(
            self.model,
            search_top_k=self.config.search_top_k,
            search_ply=self.config.search_ply,
            noise=0.0,
            policy_temperature=temperature,
        )
        bot_black = BotPlayer(
            self.model,
            search_top_k=self.config.search_top_k,
            search_ply=self.config.search_ply,
            noise=0.0,
            policy_temperature=temperature,
        )
        examples: list[TrainingExample] = []
        summary = {"wins": 0, "draws": 0, "losses": 0}

        for game_index in game_indexes:
            board = chess.Board()
            history: list[tuple[chess.Board, chess.Move]] = []
            game_id = f"self-{iteration}-{game_index + 1}"
            self._notify("on_game_start", iteration, completed_offset + game_index, game_id, board, "model", "model", "self-play")
            for _ply in range(self.config.max_plies):
                if board.is_game_over(claim_draw=True):
                    break
                actor = bot_white if board.turn == chess.WHITE else bot_black
                move = actor.choose_move(board, rng=rng)
                history.append((board.copy(stack=True), move))
                board.push(move)
                self._notify("on_game_update", game_id, board, len(board.move_stack))

            result = build_game_result_from_board(
                board,
                forced_winner=0 if not board.is_game_over(claim_draw=True) else None,
                forced_outcome="max-plies" if not board.is_game_over(claim_draw=True) else None,
            )
            if result.winner > 0:
                summary["wins"] += 1
            elif result.winner < 0:
                summary["losses"] += 1
            else:
                summary["draws"] += 1

            for past_board, move in history:
                target = float(result.winner if past_board.turn == chess.WHITE else -result.winner)
                examples.append(self.model.make_example(past_board, move, target))

            self._notify(
                "on_game_complete",
                iteration,
                completed_offset + game_index + 1,
                game_id,
                board,
                "model",
                "model",
                "self-play",
                result,
            )
        return examples, summary

    def _self_play_temperature(self, iteration: int) -> float:
        decay_steps = max(iteration - 1, 0)
        temperature = self.config.self_play_policy_temperature * (
            self.config.self_play_temperature_decay ** decay_steps
        )
        return max(self.config.min_self_play_policy_temperature, temperature)

    def _blend_teacher_target(self, teacher_value: float, outcome_target: float) -> float:
        blend = float(np.clip(self.config.teacher_value_blend, 0.0, 1.0))
        mixed = blend * teacher_value + (1.0 - blend) * outcome_target
        return float(np.clip(mixed, -1.0, 1.0))

    def _add_examples_to_buffer(self, examples: list[TrainingExample]) -> None:
        if not examples:
            return
        self.replay_buffer.extend(examples)
        if len(self.replay_buffer) > self.config.replay_buffer_size:
            self.replay_buffer = self.replay_buffer[-self.config.replay_buffer_size :]

    def _sample_training_examples(self) -> list[TrainingExample]:
        if not self.replay_buffer:
            return []
        sample_size = min(self.config.replay_sample_size, len(self.replay_buffer))
        if sample_size >= len(self.replay_buffer):
            return list(self.replay_buffer)
        indices = self.rng.choice(len(self.replay_buffer), size=sample_size, replace=False)
        return [self.replay_buffer[int(index)] for index in indices]

    def _save_checkpoint(
        self,
        iteration: int,
        metrics: TrainMetrics,
        teacher_summary: dict[str, int],
        selfplay_summary: dict[str, int],
        example_count: int,
    ) -> None:
        checkpoint_dir = Path(self.config.checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        best = Individual(genome=self.model, score=-metrics.total_loss)
        payload = {
            "kind": "modern-policy-value",
            "iteration": iteration,
            "config": self.config,
            "best": best,
            "replay_buffer": [example.to_payload() for example in self.replay_buffer],
            "metrics": {
                "loss": metrics.total_loss,
                "policy_loss": metrics.policy_loss,
                "value_loss": metrics.value_loss,
                "examples": example_count,
                "policy_accuracy": metrics.policy_accuracy,
                "value_mae": metrics.value_mae,
                "replay_buffer_size": len(self.replay_buffer),
                "teacher": teacher_summary,
                "self_play": selfplay_summary,
            },
        }
        save_checkpoint_payload(payload, checkpoint_dir / f"iteration_{iteration:04d}.pkl")
        save_checkpoint_payload(payload, checkpoint_dir / "latest.pkl")


def resolve_modern_resume(
    checkpoint_path: str | None,
) -> tuple[PolicyValueModel | None, int, list[TrainingExample]]:
    if not checkpoint_path:
        return None, 0, []
    payload = load_checkpoint(checkpoint_path)
    if payload.get("kind") != "modern-policy-value":
        raise ValueError(f"Checkpoint at {checkpoint_path} is not a modern policy-value checkpoint.")
    best = payload["best"]
    replay_buffer = [
        TrainingExample.from_payload(item)
        for item in payload.get("replay_buffer", [])
    ]
    return best.genome, int(payload.get("iteration", 0)), replay_buffer
