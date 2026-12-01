from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse
import webbrowser

import chess
import numpy as np

from .arena import build_game_result_from_board
from .evolution import (
    ENGINE_RESULT_MULTIPLIER,
    EvolutionConfig,
    EvolutionTrainer,
    Individual,
    save_checkpoint_payload,
    score_game_result,
)
from .modern_model import PolicyValueModel
from .modern_training import ModernTrainer, ModernTrainingConfig
from .player import BotPlayer, normalized_square_control_eval
from .uci import UciPlayer, engine_exists


STATIC_DIR = Path(__file__).resolve().parent / "static"
FRAME_DELAY_SECONDS = 0.01


@dataclass
class LiveMatch:
    match_id: str
    white_index: int
    black_index: int
    board: chess.Board
    white_player: Any
    black_player: Any
    white_label: str
    black_label: str
    source: str
    finished: bool = False
    result_label: str | None = None


class TrainingDashboardState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.version = 0
        self.data: dict[str, Any] = {
            "mode": "training",
            "status": "idle",
            "phase": "waiting",
            "generation": 0,
            "generations": 0,
            "completed_games": 0,
            "scheduled_games": 0,
            "policy_accuracy": 0.0,
            "value_mae": 0.0,
            "teacher_score_pct": 0.0,
            "eta_seconds": None,
            "eta_updated_at": time.time(),
            "active_games": [],
            "recent_results": [],
            "leaderboard": [],
            "message": "Waiting to start",
            "error": None,
        }

    def update(self, **kwargs: Any) -> None:
        with self.lock:
            kwargs.setdefault("eta_updated_at", time.time())
            self.data.update(kwargs)
            self.version += 1

    def append_recent_result(self, item: dict[str, Any]) -> None:
        with self.lock:
            recent = list(self.data.get("recent_results", []))
            recent.insert(0, item)
            self.data["recent_results"] = recent[:14]
            self.version += 1

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            return json.loads(json.dumps(self.data))

    def snapshot_with_version(self) -> tuple[int, dict[str, Any]]:
        with self.lock:
            return self.version, json.loads(json.dumps(self.data))


class ModernDashboardReporter:
    def __init__(self, dashboard: TrainingDashboardState):
        self.dashboard = dashboard
        self.last_loss = 0.0
        self.last_policy_accuracy = 0.0
        self.last_value_mae = 0.0
        self.teacher_score_pct = 0.0
        self.teacher_record = "0/0/0"
        self.self_play_record = "0/0/0"
        self.replay_buffer_size = 0
        self.total_iterations = 0
        self.current_iteration = 0
        self._iteration_started_at: float | None = None
        self._iteration_durations: list[float] = []
        self._lock = threading.RLock()
        self._active_games: dict[str, dict[str, Any]] = {}

    def on_training_start(self, start_iteration: int, total_iterations: int, scheduled_games: int) -> None:
        self.total_iterations = total_iterations
        self.dashboard.update(
            status="running",
            phase="initializing",
            generation=start_iteration,
            generations=total_iterations,
            completed_games=0,
            scheduled_games=scheduled_games,
            policy_accuracy=self.last_policy_accuracy,
            value_mae=self.last_value_mae,
            teacher_score_pct=self.teacher_score_pct,
            leaderboard=self._leaderboard_payload(),
            message="Preparing modern training batches",
            active_games=[],
        )

    def on_iteration_start(self, iteration: int, completed_games: int) -> None:
        with self._lock:
            self._active_games = {}
            self.current_iteration = iteration
            self._iteration_started_at = time.monotonic()
        self.dashboard.update(
            phase="sampling",
            generation=iteration,
            completed_games=completed_games,
            policy_accuracy=self.last_policy_accuracy,
            value_mae=self.last_value_mae,
            teacher_score_pct=self.teacher_score_pct,
            eta_seconds=self._estimate_eta_seconds(iteration),
            leaderboard=self._leaderboard_payload(),
            message=f"Iteration {iteration}: collecting games",
            active_games=[],
        )

    def on_game_start(
        self,
        iteration: int,
        completed_games: int,
        game_id: str,
        board: chess.Board,
        white: str,
        black: str,
        source: str,
    ) -> None:
        with self._lock:
            self._active_games[game_id] = self._match_payload(game_id, board, white, black, source, False, None)
            active_games = list(self._active_games.values())
        self.dashboard.update(
            phase=source,
            generation=iteration,
            completed_games=completed_games,
            active_games=active_games,
            eta_seconds=self._estimate_eta_seconds(iteration),
            leaderboard=self._leaderboard_payload(),
            message=f"Iteration {iteration}: {source}",
        )

    def on_game_update(self, game_id: str, board: chess.Board, plies: int) -> None:
        with self._lock:
            current = self._active_games.get(game_id)
            if current is None:
                return
            current = dict(current)
            current["fen"] = board.fen()
            current["plies"] = plies
            current["eval_white"] = _eval_for_dashboard(board)
            current["moves"] = _san_moves_for_board(board)
            self._active_games[game_id] = current
            active_games = list(self._active_games.values())
        self.dashboard.update(active_games=active_games, eta_seconds=self._estimate_eta_seconds(None))

    def on_game_complete(
        self,
        iteration: int,
        completed_games: int,
        game_id: str,
        board: chess.Board,
        white: str,
        black: str,
        source: str,
        result: Any,
    ) -> None:
        label = _result_label(result)
        with self._lock:
            self._active_games.pop(game_id, None)
            active_games = list(self._active_games.values())
        self.dashboard.append_recent_result(
            {
                "id": game_id,
                "source": source,
                "white": white,
                "black": black,
                "plies": len(board.move_stack),
                "result": label,
            }
        )
        self.dashboard.update(
            generation=iteration,
            completed_games=completed_games,
            active_games=active_games,
            eta_seconds=self._estimate_eta_seconds(iteration),
            leaderboard=self._leaderboard_payload(),
            message=f"Iteration {iteration}: {source} game complete",
        )

    def on_iteration_complete(
        self,
        iteration: int,
        metrics: Any,
        teacher_summary: dict[str, int],
        selfplay_summary: dict[str, int],
        completed_games: int,
        replay_buffer_size: int,
    ) -> None:
        self.last_loss = float(metrics.total_loss)
        self.last_policy_accuracy = float(metrics.policy_accuracy)
        self.last_value_mae = float(metrics.value_mae)
        self.teacher_record = f"{teacher_summary['wins']}/{teacher_summary['draws']}/{teacher_summary['losses']}"
        self.self_play_record = f"{selfplay_summary['wins']}/{selfplay_summary['draws']}/{selfplay_summary['losses']}"
        self.replay_buffer_size = replay_buffer_size
        teacher_games = sum(teacher_summary.values())
        self.teacher_score_pct = 100.0 * (
            (teacher_summary["wins"] + 0.5 * teacher_summary["draws"]) / teacher_games
            if teacher_games > 0
            else 0.0
        )
        with self._lock:
            if self._iteration_started_at is not None:
                self._iteration_durations.append(max(0.0, time.monotonic() - self._iteration_started_at))
                self._iteration_durations = self._iteration_durations[-32:]
            self._iteration_started_at = None
            self.current_iteration = iteration
        self.dashboard.update(
            phase="training",
            generation=iteration,
            completed_games=completed_games,
            policy_accuracy=self.last_policy_accuracy,
            value_mae=self.last_value_mae,
            teacher_score_pct=self.teacher_score_pct,
            eta_seconds=self._estimate_eta_seconds(iteration + 1),
            leaderboard=self._leaderboard_payload(),
            message=(
                f"Iteration {iteration} complete. "
                f"Loss {metrics.total_loss:.4f} policy {metrics.policy_loss:.4f} value {metrics.value_loss:.4f} "
                f"accuracy {metrics.policy_accuracy * 100.0:.1f}%"
            ),
            active_games=[],
        )

    def on_training_complete(self, model: Any) -> None:
        self.dashboard.update(
            status="complete",
            phase="complete",
            policy_accuracy=self.last_policy_accuracy,
            value_mae=self.last_value_mae,
            teacher_score_pct=self.teacher_score_pct,
            eta_seconds=0.0,
            active_games=[],
            leaderboard=self._leaderboard_payload(),
            message=f"Modern training complete. Final loss {self.last_loss:.4f}",
        )

    def _leaderboard_payload(self) -> list[dict[str, Any]]:
        return [
            {
                "index": 1,
                "rank": 1,
                "score": round(self.last_loss, 4),
                "record": self.teacher_record,
                "active": False,
                "name": "Loss",
                "active_detail": "current total loss",
            },
            {
                "index": 2,
                "rank": 2,
                "score": f"{self.last_policy_accuracy * 100.0:.1f}%",
                "record": f"mae {self.last_value_mae:.3f}",
                "active": False,
                "name": "Policy Accuracy",
                "active_detail": "replay-sample move prediction",
            },
            {
                "index": 3,
                "rank": 3,
                "score": f"{self.teacher_score_pct:.1f}%",
                "record": self.teacher_record,
                "active": False,
                "name": "Teacher Score",
                "active_detail": "score vs Stockfish",
            },
            {
                "index": 4,
                "rank": 4,
                "score": self.replay_buffer_size,
                "record": self.self_play_record,
                "active": False,
                "name": "Replay Buffer",
                "active_detail": "stored training examples",
            },
            {
                "index": 5,
                "rank": 5,
                "score": self.self_play_record,
                "record": "W/D/L",
                "active": False,
                "name": "Self-Play",
                "active_detail": "model vs model",
            },
        ]

    def _estimate_eta_seconds(self, iteration: int | None) -> float | None:
        with self._lock:
            if not self._iteration_durations:
                return None
            average_iteration = sum(self._iteration_durations) / len(self._iteration_durations)
            current_iteration = iteration
            if current_iteration is None:
                current_iteration = self.current_iteration
            remaining_after_current = max(self.total_iterations - max(current_iteration, 0), 0)
            elapsed_current = 0.0
            if self._iteration_started_at is not None:
                elapsed_current = max(0.0, time.monotonic() - self._iteration_started_at)
            current_remaining = max(average_iteration - elapsed_current, 0.0)
            return current_remaining + remaining_after_current * average_iteration

    def _match_payload(
        self,
        game_id: str,
        board: chess.Board,
        white: str,
        black: str,
        source: str,
        finished: bool,
        result: str | None,
    ) -> dict[str, Any]:
        return {
            "id": game_id,
            "fen": board.fen(),
            "white": white,
            "black": black,
            "white_bot_index": 1 if white == "model" else None,
            "black_bot_index": 1 if black == "model" else None,
            "plies": len(board.move_stack),
            "source": source,
            "finished": finished,
            "result": result,
            "eval_white": _eval_for_dashboard(board),
            "moves": _san_moves_for_board(board),
        }


def _display_outcome(outcome: str | None) -> str:
    if not outcome:
        return "draw"
    normalized = outcome.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in {"draw", "insufficient", "insufficient_material"}:
        return "draw" if normalized == "draw" else "insufficient material"
    labels = {
        "checkmate": "checkmate",
        "stalemate": "stalemate",
        "repetition": "repetition",
        "threefold_repetition": "threefold repetition",
        "fivefold_repetition": "fivefold repetition",
        "fifty_moves": "fifty-move rule",
        "seventyfive_moves": "seventy-five-move rule",
        "variant_draw": "variant draw",
        "max_plies": "max plies",
    }
    return labels.get(normalized, normalized.replace("_", " "))


def _result_label(result: Any) -> str:
    outcome = _display_outcome(result.outcome)
    if result.winner > 0:
        return f"white won by {outcome}"
    if result.winner < 0:
        return f"black won by {outcome}"
    if outcome == "draw":
        return "draw"
    return f"draw by {outcome}"


def _eval_for_dashboard(
    board: chess.Board,
    white_player: Any | None = None,
    black_player: Any | None = None,
) -> float:
    if board.is_checkmate():
        return -1.0 if board.turn == chess.WHITE else 1.0
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0.0

    for player in (white_player, black_player):
        if not isinstance(player, BotPlayer):
            continue
        genome = getattr(player, "genome", None)
        if isinstance(genome, PolicyValueModel):
            return float(np.clip(genome.value(board), -1.0, 1.0))

    return normalized_square_control_eval(board)


def _stockfish_eval_for_dashboard(engine: UciPlayer, board: chess.Board) -> float:
    if board.is_checkmate():
        return -1.0 if board.turn == chess.WHITE else 1.0
    if board.is_stalemate() or board.is_insufficient_material() or board.can_claim_draw():
        return 0.0
    try:
        _move, score = engine.best_move_and_value(board)
    except Exception:
        return 0.0
    return float(score if board.turn == chess.WHITE else -score)


def _san_moves_for_board(board: chess.Board) -> list[str]:
    replay = chess.Board()
    moves: list[str] = []
    for move in board.move_stack:
        moves.append(replay.san(move))
        replay.push(move)
    return moves


class LiveEvolutionTrainer(EvolutionTrainer):
    def __init__(
        self,
        config: EvolutionConfig,
        dashboard: TrainingDashboardState,
        initial_population: list[Individual] | None = None,
        start_generation: int = 0,
    ):
        super().__init__(config, initial_population=initial_population, start_generation=start_generation)
        self.dashboard = dashboard

    def evolve(self) -> Individual:
        total_games_per_generation = self._scheduled_games_per_generation()
        self.dashboard.update(
            status="running",
            phase="initializing",
            generation=self.start_generation,
            generations=self.start_generation + self.config.generations,
            completed_games=0,
            scheduled_games=total_games_per_generation * self.config.generations,
            message="Preparing training batches",
        )
        best = self.population[0]
        completed_games = 0
        for generation_offset in range(1, self.config.generations + 1):
            generation = self.start_generation + generation_offset
            self._reset_scores()
            self.dashboard.update(
                phase="self-play",
                generation=generation,
                message=f"Generation {generation}: self-play",
                active_games=[],
                leaderboard=self._leaderboard_payload(),
            )
            completed_games = self._run_round_robin_live(generation, completed_games)
            self.dashboard.update(
                phase="engine-eval" if self.config.engine_games > 0 else "selection",
                generation=generation,
                message=f"Generation {generation}: engine evaluation" if self.config.engine_games > 0 else f"Generation {generation}: selection",
                leaderboard=self._leaderboard_payload(),
            )
            completed_games = self._run_engine_evaluation_live(generation, completed_games)
            self.population.sort(key=lambda item: item.score, reverse=True)
            best = self.population[0]
            self._save_checkpoint(generation, best)
            self.dashboard.update(
                phase="selection",
                generation=generation,
                completed_games=completed_games,
                leaderboard=self._leaderboard_payload(),
                message=(
                    f"Generation {generation} complete. "
                    f"Best score {best.score:.2f} record {best.wins}/{best.draws}/{best.losses}"
                ),
                active_games=[],
            )
            print(
                f"generation={generation} best_score={best.score:.2f} "
                f"record={best.wins}/{best.draws}/{best.losses}"
            )
            if generation_offset != self.config.generations:
                self.population = self._breed_next_generation()

        self.dashboard.update(
            status="complete",
            phase="complete",
            active_games=[],
            leaderboard=self._leaderboard_payload(),
            message=f"Training complete. Best score {best.score:.2f}",
        )
        return best

    def _scheduled_games_per_generation(self) -> int:
        population_games = (len(self.population) * (len(self.population) - 1) // 2) * self.config.rounds_per_pair
        engine_games = min(self.config.engine_games, len(self.population)) if engine_exists(self.config.engine_path) else 0
        return population_games + engine_games

    def _run_round_robin_live(self, generation: int, completed_games: int) -> int:
        pairings: list[tuple[int, int, str]] = []
        for left in range(len(self.population)):
            for right in range(left + 1, len(self.population)):
                for round_index in range(self.config.rounds_per_pair):
                    if round_index % 2 == 0:
                        white_index, black_index = left, right
                    else:
                        white_index, black_index = right, left
                    pairings.append((white_index, black_index, f"pair-{left}-{right}-round-{round_index + 1}"))
        if not pairings:
            return completed_games

        batch_size = max(1, min(12, len(self.population) // 2 if len(self.population) > 1 else 1))
        for batch_start in range(0, len(pairings), batch_size):
            batch = pairings[batch_start: batch_start + batch_size]
            matches = [
                LiveMatch(
                    match_id=f"g{generation}-{label}",
                    white_index=white_index,
                    black_index=black_index,
                    board=chess.Board(),
                    white_player=BotPlayer(
                        self.population[white_index].genome,
                        search_top_k=self.config.search_top_k,
                        search_ply=getattr(self.config, "search_ply", 1),
                        noise=0.03,
                    ),
                    black_player=BotPlayer(
                        self.population[black_index].genome,
                        search_top_k=self.config.search_top_k,
                        search_ply=getattr(self.config, "search_ply", 1),
                        noise=0.03,
                    ),
                    white_label=f"bot {white_index + 1}",
                    black_label=f"bot {black_index + 1}",
                    source="self-play",
                )
                for white_index, black_index, label in batch
            ]
            completed_games = self._play_live_batch(matches, generation, completed_games)
        return completed_games

    def _run_engine_evaluation_live(self, generation: int, completed_games: int) -> int:
        if not engine_exists(self.config.engine_path) or self.config.engine_games <= 0:
            return completed_games
        sample_size = min(self.config.engine_games, len(self.population))
        engine = UciPlayer(self.config.engine_path, time_limit=self.config.engine_time_limit)
        try:
            batch_size = max(1, min(6, sample_size))
            for batch_start in range(0, sample_size, batch_size):
                matches: list[LiveMatch] = []
                for index in range(batch_start, min(batch_start + batch_size, sample_size)):
                    bot = BotPlayer(
                        self.population[index].genome,
                        search_top_k=self.config.search_top_k,
                        search_ply=getattr(self.config, "search_ply", 1),
                        noise=0.0,
                    )
                    if index % 2 == 0:
                        matches.append(
                            LiveMatch(
                                match_id=f"g{generation}-engine-{index}",
                                white_index=index,
                                black_index=-1,
                                board=chess.Board(),
                                white_player=bot,
                                black_player=engine,
                                white_label=f"bot {index + 1}",
                                black_label="Stockfish",
                                source="engine",
                            )
                        )
                    else:
                        matches.append(
                            LiveMatch(
                                match_id=f"g{generation}-engine-{index}",
                                white_index=-1,
                                black_index=index,
                                board=chess.Board(),
                                white_player=engine,
                                black_player=bot,
                                white_label="Stockfish",
                                black_label=f"bot {index + 1}",
                                source="engine",
                            )
                        )
                completed_games = self._play_live_batch(matches, generation, completed_games)
        finally:
            engine.close()
        return completed_games

    def _play_live_batch(self, matches: list[LiveMatch], generation: int, completed_games: int) -> int:
        if not matches:
            return completed_games
        self.dashboard.update(
            active_games=self._matches_payload(matches),
            completed_games=completed_games,
            generation=generation,
            leaderboard=self._leaderboard_payload(),
        )
        while any(not match.finished for match in matches):
            for match in matches:
                if match.finished:
                    continue
                if match.board.is_game_over(claim_draw=True) or len(match.board.move_stack) >= self.config.max_plies:
                    self._finish_live_match(match)
                    completed_games = self._apply_live_match_score(match, completed_games)
                    continue
                actor = match.white_player if match.board.turn == chess.WHITE else match.black_player
                move = actor.choose_move(match.board, rng=self.rng)
                match.board.push(move)
                self.dashboard.update(
                    active_games=self._matches_payload(matches),
                    completed_games=completed_games,
                    leaderboard=self._leaderboard_payload(),
                )
                if match.board.is_game_over(claim_draw=True) or len(match.board.move_stack) >= self.config.max_plies:
                    self._finish_live_match(match)
                    completed_games = self._apply_live_match_score(match, completed_games)
                    self.dashboard.update(
                        active_games=self._matches_payload(matches),
                        completed_games=completed_games,
                        leaderboard=self._leaderboard_payload(),
                    )
            self.dashboard.update(
                active_games=self._matches_payload(matches),
                completed_games=completed_games,
                leaderboard=self._leaderboard_payload(),
            )
            time.sleep(FRAME_DELAY_SECONDS)
        self.dashboard.update(active_games=[], completed_games=completed_games, leaderboard=self._leaderboard_payload())
        return completed_games

    def _finish_live_match(self, match: LiveMatch) -> None:
        result = self._result_for_match(match)
        match.finished = True
        match.result_label = self._result_label(result)

    def _apply_live_match_score(self, match: LiveMatch, completed_games: int) -> int:
        result = self._result_for_match(match)
        if match.source == "self-play":
            white_individual = self.population[match.white_index]
            black_individual = self.population[match.black_index]
            white_individual.score += score_game_result(result, perspective=1, max_plies=self.config.max_plies)
            black_individual.score += score_game_result(result, perspective=-1, max_plies=self.config.max_plies)
            if result.winner > 0:
                white_individual.wins += 1
                black_individual.losses += 1
            elif result.winner < 0:
                black_individual.wins += 1
                white_individual.losses += 1
            else:
                white_individual.draws += 1
                black_individual.draws += 1
        else:
            bot_index = match.white_index if match.white_index >= 0 else match.black_index
            perspective = 1 if match.white_index >= 0 else -1
            bot_result = result.winner * perspective
            self.population[bot_index].score += score_game_result(
                result,
                perspective=perspective,
                max_plies=self.config.max_plies,
                result_multiplier=ENGINE_RESULT_MULTIPLIER,
            )
            if bot_result > 0:
                self.population[bot_index].wins += 1
            elif bot_result < 0:
                self.population[bot_index].losses += 1
            else:
                self.population[bot_index].draws += 1
        completed_games += 1
        self.dashboard.append_recent_result(
            {
                "id": match.match_id,
                "source": match.source,
                "white": match.white_label,
                "black": match.black_label,
                "plies": len(match.board.move_stack),
                "result": self._result_label(result),
            }
        )
        return completed_games

    def _result_for_match(self, match: LiveMatch):
        forced_winner = self._forced_winner_for_max_plies(match.board)
        forced_outcome = "max-plies" if forced_winner is not None else None
        return build_game_result_from_board(
            match.board,
            forced_winner=forced_winner,
            forced_outcome=forced_outcome,
        )

    def _forced_winner_for_max_plies(self, board: chess.Board) -> int | None:
        if len(board.move_stack) < self.config.max_plies or board.is_game_over(claim_draw=True):
            return None
        return 0

    def _result_label(self, result) -> str:
        return _result_label(result)

    def _display_outcome(self, outcome: str | None) -> str:
        return _display_outcome(outcome)

    def _matches_payload(self, matches: list[LiveMatch]) -> list[dict[str, Any]]:
        payload = []
        for match in matches:
            payload.append(
                {
                    "id": match.match_id,
                    "fen": match.board.fen(),
                    "white": match.white_label,
                    "black": match.black_label,
                    "white_bot_index": match.white_index + 1 if match.white_index >= 0 else None,
                    "black_bot_index": match.black_index + 1 if match.black_index >= 0 else None,
                    "plies": len(match.board.move_stack),
                    "source": match.source,
                    "finished": match.finished,
                    "result": match.result_label,
                    "eval_white": _eval_for_dashboard(
                        match.board,
                        white_player=match.white_player,
                        black_player=match.black_player,
                    ),
                    "moves": _san_moves_for_board(match.board),
                }
            )
        return payload

    def _leaderboard_payload(self) -> list[dict[str, Any]]:
        active_lookup: dict[int, str] = {}
        for item in self.dashboard.snapshot().get("active_games", []):
            if item.get("white_bot_index") is not None:
                active_lookup[int(item["white_bot_index"])] = f"vs {item['black']}"
            if item.get("black_bot_index") is not None:
                active_lookup[int(item["black_bot_index"])] = f"vs {item['white']}"

        ordered = sorted(
            enumerate(self.population),
            key=lambda item: item[1].score,
            reverse=True,
        )
        return [
            {
                "index": index + 1,
                "rank": rank + 1,
                "score": round(individual.score, 2),
                "record": f"{individual.wins}/{individual.draws}/{individual.losses}",
                "active": (index + 1) in active_lookup,
                "active_detail": active_lookup.get(index + 1),
            }
            for rank, (index, individual) in enumerate(ordered)
        ]


class TrainingDashboardHandler(BaseHTTPRequestHandler):
    dashboard: TrainingDashboardState

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/state":
            self._send_json(self.dashboard.snapshot())
            return
        if parsed.path == "/api/stream":
            self._serve_stream()
            return
        if parsed.path == "/" or parsed.path == "/training.html":
            self._serve_static("training.html", "text/html; charset=utf-8")
            return
        if parsed.path == "/training.js":
            self._serve_static("training.js", "application/javascript; charset=utf-8")
            return
        if parsed.path == "/training.css":
            self._serve_static("training.css", "text/css; charset=utf-8")
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def log_message(self, format: str, *args: Any) -> None:
        return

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

    def _serve_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        last_version = -1
        try:
            while True:
                version, payload = self.dashboard.snapshot_with_version()
                if version != last_version:
                    self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    last_version = version
                    if payload.get("status") in {"complete", "error"}:
                        break
                time.sleep(0.01)
        except (BrokenPipeError, ConnectionResetError):
            return


def serve_training_dashboard(
    host: str,
    port: int,
    config: EvolutionConfig,
    initial_population: list[Individual] | None = None,
    start_generation: int = 0,
    open_browser: bool = True,
) -> None:
    dashboard = TrainingDashboardState()
    trainer = LiveEvolutionTrainer(
        config,
        dashboard=dashboard,
        initial_population=initial_population,
        start_generation=start_generation,
    )
    handler = type("BoundTrainingHandler", (TrainingDashboardHandler,), {"dashboard": dashboard})
    server = ThreadingHTTPServer((host, port), handler)

    def run_training() -> None:
        try:
            trainer.evolve()
        except Exception as exc:
            dashboard.update(status="error", phase="error", error=str(exc), message=f"Training failed: {exc}", active_games=[])
        finally:
            time.sleep(1.0)
            server.shutdown()

    training_thread = threading.Thread(target=run_training, daemon=True)
    training_thread.start()

    _serve_dashboard_server(
        server,
        host,
        port,
        f"generations={config.generations} population={config.population_size} rounds={config.rounds_per_pair}",
        open_browser=open_browser,
    )


def serve_modern_training_dashboard(
    host: str,
    port: int,
    config: ModernTrainingConfig,
    model: Any | None = None,
    start_iteration: int = 0,
    replay_buffer: list[Any] | None = None,
    open_browser: bool = True,
) -> None:
    dashboard = TrainingDashboardState()
    reporter = ModernDashboardReporter(dashboard)
    trainer = ModernTrainer(
        config,
        model=model,
        start_iteration=start_iteration,
        reporter=reporter,
        replay_buffer=replay_buffer,
    )
    handler = type("BoundTrainingHandler", (TrainingDashboardHandler,), {"dashboard": dashboard})
    server = ThreadingHTTPServer((host, port), handler)

    def run_training() -> None:
        try:
            trainer.train()
        except Exception as exc:
            dashboard.update(status="error", phase="error", error=str(exc), message=f"Training failed: {exc}", active_games=[])
        finally:
            time.sleep(1.0)
            server.shutdown()

    training_thread = threading.Thread(target=run_training, daemon=True)
    training_thread.start()

    _serve_dashboard_server(
        server,
        host,
        port,
        (
            f"iterations={config.iterations} teacher_games={config.teacher_games_per_iteration} "
            f"self_play_games={config.self_play_games_per_iteration}"
        ),
        open_browser=open_browser,
    )


def serve_engine_match_dashboard(
    host: str,
    port: int,
    *,
    games: int,
    stockfish_path: str,
    stockfish_time_limit: float,
    search_top_k: int,
    search_ply: int,
    engine_mode: str,
    engine_think_time: float,
    parallel_root_workers: int,
    open_browser: bool = True,
) -> None:
    dashboard = TrainingDashboardState()
    handler = type("BoundTrainingHandler", (TrainingDashboardHandler,), {"dashboard": dashboard})
    server = ThreadingHTTPServer((host, port), handler)

    def run_match() -> None:
        bot = BotPlayer(
            None,
            search_top_k=search_top_k,
            search_ply=max(1, search_ply),
            noise=0.0,
            think_time_limit=engine_think_time if engine_mode == "time" else None,
            parallel_root_workers=max(0, parallel_root_workers),
        )
        engine = UciPlayer(stockfish_path, time_limit=stockfish_time_limit)
        bot_wins = bot_draws = bot_losses = 0
        completed_games = 0
        completed_durations: list[float] = []

        def update_dashboard(
            *,
            status: str,
            phase: str,
            message: str,
            active_games: list[dict[str, Any]] | None = None,
            result_text: str | None = None,
            active_bot_side: str | None = None,
        ) -> None:
            bot_score = bot_wins + 0.5 * bot_draws
            stockfish_score = bot_losses + 0.5 * bot_draws
            eta_seconds = None
            remaining_games = max(0, games - completed_games)
            if completed_durations and remaining_games > 0:
                eta_seconds = float(sum(completed_durations) / len(completed_durations) * remaining_games)
            leaderboard = [
                {
                    "rank": 1 if bot_score >= stockfish_score else 2,
                    "index": 1,
                    "name": "Search Engine",
                    "score": round(bot_score, 1),
                    "record": f"{bot_wins}/{bot_draws}/{bot_losses}",
                    "active": active_bot_side is not None,
                    "active_detail": f"playing {active_bot_side}" if active_bot_side else None,
                },
                {
                    "rank": 1 if stockfish_score > bot_score else 2,
                    "index": 2,
                    "name": "Stockfish",
                    "score": round(stockfish_score, 1),
                    "record": f"{bot_losses}/{bot_draws}/{bot_wins}",
                    "active": active_bot_side is not None,
                    "active_detail": (
                        "playing black" if active_bot_side == "white" else "playing white" if active_bot_side == "black" else None
                    ),
                },
            ]
            dashboard.update(
                mode="engine_match",
                status=status,
                phase=phase,
                generation=completed_games + (0 if status == "complete" else 1),
                generations=games,
                completed_games=completed_games,
                scheduled_games=games,
                policy_accuracy=0.0,
                value_mae=0.0,
                teacher_score_pct=0.0,
                eta_seconds=eta_seconds,
                leaderboard=leaderboard,
                message=message,
                active_games=active_games or [],
            )
            if result_text:
                dashboard.append_recent_result(
                    {
                        "id": f"result-{completed_games}",
                        "source": "engine match",
                        "white": "Search Engine" if active_bot_side == "white" else "Stockfish",
                        "black": "Stockfish" if active_bot_side == "white" else "Search Engine",
                        "plies": 0,
                        "result": result_text,
                    }
                )

        try:
            update_dashboard(
                status="running",
                phase="initializing",
                message="Preparing search engine vs Stockfish match",
            )
            for game_index in range(games):
                bot_is_white = game_index % 2 == 0
                board = chess.Board()
                game_id = f"engine-match-{game_index + 1}"
                game_started_at = time.monotonic()
                white_label = "Search Engine" if bot_is_white else "Stockfish"
                black_label = "Stockfish" if bot_is_white else "Search Engine"

                def current_game_payload(finished: bool = False, result: str | None = None) -> dict[str, Any]:
                    return {
                        "id": game_id,
                        "white": white_label,
                        "black": black_label,
                        "white_bot_index": 1 if bot_is_white else 2,
                        "black_bot_index": 2 if bot_is_white else 1,
                        "plies": len(board.move_stack),
                        "fen": board.fen(),
                        "source": "engine match",
                        "finished": finished,
                        "result": result,
                        "eval_white": _eval_for_dashboard(
                            board,
                            white_player=bot if bot_is_white else engine,
                            black_player=engine if bot_is_white else bot,
                        ),
                        "stockfish_eval_white": _stockfish_eval_for_dashboard(engine, board),
                        "moves": _san_moves_for_board(board),
                    }

                update_dashboard(
                    status="running",
                    phase="match",
                    message=f"Game {game_index + 1}/{games} in progress",
                    active_games=[current_game_payload()],
                    active_bot_side="white" if bot_is_white else "black",
                )

                for _ply in range(200):
                    if board.is_game_over(claim_draw=True):
                        break
                    actor = bot if board.turn == bot_is_white else engine
                    move = actor.choose_move(board, rng=np.random.default_rng()) if actor is bot else actor.choose_move(board)
                    board.push(move)
                    update_dashboard(
                        status="running",
                        phase="match",
                        message=f"Game {game_index + 1}/{games} in progress",
                        active_games=[current_game_payload()],
                        active_bot_side="white" if bot_is_white else "black",
                    )
                    time.sleep(FRAME_DELAY_SECONDS)

                result = build_game_result_from_board(board)
                result_text = _result_label(result)
                perspective = result.winner if bot_is_white else -result.winner
                if perspective > 0:
                    bot_wins += 1
                elif perspective < 0:
                    bot_losses += 1
                else:
                    bot_draws += 1
                completed_games += 1
                completed_durations.append(max(0.0, time.monotonic() - game_started_at))
                completed_durations = completed_durations[-16:]
                dashboard.append_recent_result(
                    {
                        "id": game_id,
                        "source": "engine match",
                        "white": white_label,
                        "black": black_label,
                        "plies": result.plies,
                        "result": result_text,
                    }
                )
                update_dashboard(
                    status="running" if completed_games < games else "complete",
                    phase="complete" if completed_games >= games else "match",
                    message=(
                        f"Game {game_index + 1}/{games} complete: {result_text}"
                        if completed_games < games
                        else f"Match complete: search engine {bot_wins}/{bot_draws}/{bot_losses}"
                    ),
                    active_games=[current_game_payload(finished=True, result=result_text)],
                    active_bot_side="white" if bot_is_white else "black",
                )
                time.sleep(1.0)

            dashboard.update(active_games=[])
        except Exception as exc:
            dashboard.update(
                status="error",
                phase="error",
                error=str(exc),
                message=f"Engine match failed: {exc}",
                active_games=[],
            )
        finally:
            engine.close()
            time.sleep(1.0)
            server.shutdown()

    match_thread = threading.Thread(target=run_match, daemon=True)
    match_thread.start()

    _serve_dashboard_server(
        server,
        host,
        port,
        (
            f"engine-match games={games} stockfish_time={stockfish_time_limit:.3f}s "
            f"engine_mode={engine_mode} engine_think_time={engine_think_time:.3f}s"
        ),
        open_browser=open_browser,
    )


def _serve_dashboard_server(
    server: ThreadingHTTPServer,
    host: str,
    port: int,
    summary: str,
    open_browser: bool = True,
) -> None:
    dashboard_url = f"http://{host}:{port}"

    if open_browser:
        def open_page() -> None:
            time.sleep(0.2)
            try:
                webbrowser.open(dashboard_url, new=1)
            except Exception:
                return

        threading.Thread(target=open_page, daemon=True).start()

    print(f"Training dashboard at {dashboard_url}")
    print(summary)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
