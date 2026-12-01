from __future__ import annotations

import argparse
from pathlib import Path
import threading
import chess
import numpy as np

from .arena import build_game_result_from_board, play_game
from .evolution import (
    EvolutionConfig,
    EvolutionTrainer,
    Individual,
    load_checkpoint,
    save_checkpoint_payload,
    score_game_result,
    score_game_result_breakdown,
)
from .network import INPUT_SIZE
from .modern_training import ModernTrainer, ModernTrainingConfig, resolve_modern_resume
from .launcher_ui import serve_launcher, LAUNCHER_DEFAULT_PORT
from .player import BotPlayer, choose_human_move
from .training_ui import (
    serve_engine_match_dashboard,
    serve_modern_training_dashboard,
    serve_training_dashboard,
)
from .uci import DEFAULT_ENGINE_PATH, UciPlayer
from .webui import serve_web_ui
from .wizard import run_wizard


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evolutionary chess bots")
    subparsers = parser.add_subparsers(dest="command")

    evolve = subparsers.add_parser("evolve", help="Run evolutionary self-play training")
    evolve.add_argument("--generations", type=int, default=10)
    evolve.add_argument("--population", type=int, default=24)
    evolve.add_argument("--rounds", type=int, default=2)
    evolve.add_argument("--elite-count", type=int, default=4)
    evolve.add_argument("--mutation-rate", type=float, default=0.08)
    evolve.add_argument("--mutation-scale", type=float, default=0.12)
    evolve.add_argument("--search-top-k", type=int, default=12)
    evolve.add_argument("--search-ply", type=int, default=1)
    evolve.add_argument("--seed", type=int, default=7)
    evolve.add_argument("--checkpoint-dir", default="checkpoints")
    evolve.add_argument("--engine", default=None)
    evolve.add_argument("--engine-games", type=int, default=0)
    evolve.add_argument("--engine-time-limit", type=float, default=0.05)
    evolve.add_argument("--max-plies", type=int, default=200)
    evolve.add_argument("--resume-from", default=None)
    evolve.add_argument("--fresh", action="store_true")

    train_web = subparsers.add_parser("train-web", help="Run training with a live browser dashboard")
    train_web.add_argument("--iterations", type=int, default=24)
    train_web.add_argument("--teacher-games", type=int, default=24)
    train_web.add_argument("--self-play-games", type=int, default=8)
    train_web.add_argument("--epochs", type=int, default=3)
    train_web.add_argument("--learning-rate", type=float, default=0.0025)
    train_web.add_argument("--search-top-k", type=int, default=8)
    train_web.add_argument("--search-ply", type=int, default=1)
    train_web.add_argument("--teacher-value-blend", type=float, default=0.75)
    train_web.add_argument("--seed", type=int, default=7)
    train_web.add_argument("--checkpoint-dir", default="checkpoints")
    train_web.add_argument("--engine", default=DEFAULT_ENGINE_PATH)
    train_web.add_argument("--engine-time-limit", type=float, default=0.05)
    train_web.add_argument("--max-plies", type=int, default=160)
    train_web.add_argument("--random-opening-plies", type=int, default=4)
    train_web.add_argument("--replay-buffer-size", type=int, default=24000)
    train_web.add_argument("--replay-sample-size", type=int, default=6000)
    train_web.add_argument("--self-play-policy-temperature", type=float, default=1.0)
    train_web.add_argument("--self-play-temperature-decay", type=float, default=0.92)
    train_web.add_argument("--min-self-play-policy-temperature", type=float, default=0.15)
    train_web.add_argument("--teacher-workers", type=int, default=2)
    train_web.add_argument("--self-play-workers", type=int, default=4)
    train_web.add_argument("--host", default="127.0.0.1")
    train_web.add_argument("--port", type=int, default=8010)
    train_web.add_argument("--resume-from", default=None)
    train_web.add_argument("--fresh", action="store_true")

    play_human = subparsers.add_parser("play-human", help="Play against the search engine")
    play_human.add_argument("--color", choices=("white", "black"), default="white")
    play_human.add_argument("--search-top-k", type=int, default=12)
    play_human.add_argument("--search-ply", type=int, default=3)
    play_human.add_argument("--engine-mode", choices=("depth", "time"), default="depth")
    play_human.add_argument("--engine-think-time", type=float, default=1.0)
    play_human.add_argument("--parallel-root-workers", type=int, default=0)

    learn_human = subparsers.add_parser("learn-human", help="Use human game results to drive one evolved generation")
    learn_human.add_argument("--checkpoint", required=True)
    learn_human.add_argument("--games", type=int, default=4)
    learn_human.add_argument("--color", choices=("white", "black", "alternate"), default="alternate")
    learn_human.add_argument("--candidate-pool", type=int, default=6)
    learn_human.add_argument("--search-top-k", type=int, default=12)
    learn_human.add_argument("--search-ply", type=int, default=1)

    play_engine = subparsers.add_parser("play-engine", help="Play the search engine vs a UCI engine")
    play_engine.add_argument("--engine", required=True)
    play_engine.add_argument("--games", type=int, default=2)
    play_engine.add_argument("--time-limit", type=float, default=0.05)
    play_engine.add_argument("--search-top-k", type=int, default=12)
    play_engine.add_argument("--search-ply", type=int, default=3)
    play_engine.add_argument("--engine-mode", choices=("depth", "time"), default="depth")
    play_engine.add_argument("--engine-think-time", type=float, default=1.0)
    play_engine.add_argument("--parallel-root-workers", type=int, default=0)
    play_engine.add_argument("--dashboard", action="store_true")
    play_engine.add_argument("--host", default="127.0.0.1")
    play_engine.add_argument("--port", type=int, default=8011)

    play_web = subparsers.add_parser("play-web", help="Run a browser UI for human play against the search engine")
    play_web.add_argument("--color", choices=("white", "black"), default="white")
    play_web.add_argument("--host", default="127.0.0.1")
    play_web.add_argument("--port", type=int, default=8000)
    play_web.add_argument("--search-top-k", type=int, default=12)
    play_web.add_argument("--search-ply", type=int, default=3)
    play_web.add_argument("--engine-mode", choices=("depth", "time"), default="depth")
    play_web.add_argument("--engine-think-time", type=float, default=1.0)
    play_web.add_argument("--parallel-root-workers", type=int, default=0)
    play_web.add_argument("--enable-chatgpt-bridge", action="store_true")

    launcher = subparsers.add_parser("launcher", help="Open the browser launcher")
    launcher.add_argument("--host", default="127.0.0.1")
    launcher.add_argument("--port", type=int, default=LAUNCHER_DEFAULT_PORT)

    train_modern = subparsers.add_parser("train-modern", help="Train a modern policy-value model")
    train_modern.add_argument("--iterations", type=int, default=24)
    train_modern.add_argument("--teacher-games", type=int, default=24)
    train_modern.add_argument("--self-play-games", type=int, default=8)
    train_modern.add_argument("--epochs", type=int, default=3)
    train_modern.add_argument("--learning-rate", type=float, default=0.0025)
    train_modern.add_argument("--teacher-value-blend", type=float, default=0.75)
    train_modern.add_argument("--seed", type=int, default=7)
    train_modern.add_argument("--checkpoint-dir", default="checkpoints")
    train_modern.add_argument("--engine", default=DEFAULT_ENGINE_PATH)
    train_modern.add_argument("--engine-time-limit", type=float, default=0.05)
    train_modern.add_argument("--max-plies", type=int, default=160)
    train_modern.add_argument("--search-top-k", type=int, default=8)
    train_modern.add_argument("--search-ply", type=int, default=1)
    train_modern.add_argument("--random-opening-plies", type=int, default=4)
    train_modern.add_argument("--replay-buffer-size", type=int, default=24000)
    train_modern.add_argument("--replay-sample-size", type=int, default=6000)
    train_modern.add_argument("--self-play-policy-temperature", type=float, default=1.0)
    train_modern.add_argument("--self-play-temperature-decay", type=float, default=0.92)
    train_modern.add_argument("--min-self-play-policy-temperature", type=float, default=0.15)
    train_modern.add_argument("--teacher-workers", type=int, default=2)
    train_modern.add_argument("--self-play-workers", type=int, default=4)
    train_modern.add_argument("--resume-from", default=None)
    train_modern.add_argument("--fresh", action="store_true")

    subparsers.add_parser("wizard", help="Run an interactive launcher")

    inspect = subparsers.add_parser("inspect", help="Show checkpoint metadata")
    inspect.add_argument("--checkpoint", required=True)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command in (None, "launcher"):
        run_launcher(args if args.command == "launcher" else argparse.Namespace(host="127.0.0.1", port=LAUNCHER_DEFAULT_PORT))
    elif args.command == "evolve":
        run_evolution(args)
    elif args.command == "train-web":
        run_training_web(args)
    elif args.command == "play-human":
        run_human_game(args)
    elif args.command == "learn-human":
        run_human_learning(args)
    elif args.command == "play-engine":
        run_engine_games(args)
    elif args.command == "play-web":
        run_web_game(args)
    elif args.command == "train-modern":
        run_modern_training(args)
    elif args.command == "inspect":
        run_inspect(args)
    elif args.command == "wizard":
        run_wizard()


def run_evolution(args: argparse.Namespace) -> None:
    config = build_evolution_config(args)
    initial_population, start_generation = resolve_resume_state(args, config)
    trainer = EvolutionTrainer(config, initial_population=initial_population, start_generation=start_generation)
    trainer.evolve()


def run_training_web(args: argparse.Namespace) -> None:
    config = build_modern_training_config(args)
    model = None
    start_iteration = 0
    replay_buffer = []
    if not getattr(args, "fresh", False):
        resume_from = args.resume_from
        if resume_from is None:
            candidate = Path(config.checkpoint_dir) / "latest.pkl"
            resume_from = str(candidate) if candidate.exists() else None
        if resume_from:
            try:
                model, start_iteration, replay_buffer = resolve_modern_resume(resume_from)
                print(f"resuming modern checkpoint from {resume_from} at iteration {start_iteration}")
            except ValueError as exc:
                if args.resume_from is not None:
                    raise
                print(f"{exc} Starting fresh instead.")
    serve_modern_training_dashboard(
        args.host,
        args.port,
        config,
        model=model,
        start_iteration=start_iteration,
        replay_buffer=replay_buffer,
    )


def run_launcher(args: argparse.Namespace) -> None:
    serve_launcher(args.host, args.port)


def build_evolution_config(args: argparse.Namespace) -> EvolutionConfig:
    config = EvolutionConfig(
        population_size=args.population,
        generations=args.generations,
        rounds_per_pair=args.rounds,
        elite_count=args.elite_count,
        mutation_rate=args.mutation_rate,
        mutation_scale=args.mutation_scale,
        search_top_k=args.search_top_k,
        search_ply=max(1, args.search_ply),
        random_seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        engine_path=args.engine,
        engine_games=args.engine_games,
        engine_time_limit=args.engine_time_limit,
        max_plies=args.max_plies,
    )
    return config


def build_modern_training_config(args: argparse.Namespace) -> ModernTrainingConfig:
    return ModernTrainingConfig(
        iterations=args.iterations,
        teacher_games_per_iteration=args.teacher_games,
        self_play_games_per_iteration=args.self_play_games,
        epochs_per_iteration=args.epochs,
        learning_rate=args.learning_rate,
        teacher_value_blend=min(max(args.teacher_value_blend, 0.0), 1.0),
        random_seed=args.seed,
        checkpoint_dir=args.checkpoint_dir,
        engine_path=args.engine,
        engine_time_limit=args.engine_time_limit,
        max_plies=args.max_plies,
        search_top_k=args.search_top_k,
        search_ply=max(1, args.search_ply),
        random_opening_plies=max(0, args.random_opening_plies),
        replay_buffer_size=max(1, args.replay_buffer_size),
        replay_sample_size=max(1, args.replay_sample_size),
        self_play_policy_temperature=max(0.0, args.self_play_policy_temperature),
        self_play_temperature_decay=min(max(args.self_play_temperature_decay, 0.0), 1.0),
        min_self_play_policy_temperature=max(0.0, args.min_self_play_policy_temperature),
        teacher_workers=max(1, args.teacher_workers),
        self_play_workers=max(1, args.self_play_workers),
    )


def run_modern_training(args: argparse.Namespace) -> None:
    config = build_modern_training_config(args)
    model = None
    start_iteration = 0
    replay_buffer = []
    if not getattr(args, "fresh", False):
        resume_from = args.resume_from
        if resume_from is None:
            candidate = Path(config.checkpoint_dir) / "latest.pkl"
            resume_from = str(candidate) if candidate.exists() else None
        if resume_from:
            try:
                model, start_iteration, replay_buffer = resolve_modern_resume(resume_from)
                print(f"resuming modern checkpoint from {resume_from} at iteration {start_iteration}")
            except ValueError as exc:
                if args.resume_from is not None:
                    raise
                print(f"{exc} Starting fresh instead.")
    trainer = ModernTrainer(
        config,
        model=model,
        start_iteration=start_iteration,
        replay_buffer=replay_buffer,
    )
    trainer.train()


def resolve_resume_state(
    args: argparse.Namespace,
    config: EvolutionConfig,
) -> tuple[list[Individual] | None, int]:
    if getattr(args, "fresh", False):
        return None, 0

    resume_from = getattr(args, "resume_from", None)
    explicit_resume = resume_from is not None
    if resume_from is None:
        candidate = Path(config.checkpoint_dir) / "latest.pkl"
        resume_from = str(candidate) if candidate.exists() else None

    if not resume_from:
        return None, 0

    payload = load_checkpoint(resume_from)
    population: list[Individual] = payload["population"]
    generation = int(payload["generation"])
    if len(population) != config.population_size:
        message = (
            f"Resume checkpoint population size {len(population)} does not match "
            f"requested population {config.population_size}."
        )
        if explicit_resume:
            raise ValueError(message)
        print(f"{message} Starting fresh instead.")
        return None, 0
    checkpoint_input_size = population[0].genome.input_size if population else None
    if checkpoint_input_size != INPUT_SIZE:
        message = (
            f"Resume checkpoint input size {checkpoint_input_size} does not match "
            f"current model input size {INPUT_SIZE}."
        )
        if explicit_resume:
            raise ValueError(message)
        print(f"{message} Starting fresh instead.")
        return None, 0
    print(f"resuming from {resume_from} at generation {generation}")
    return population, generation


def run_human_game(args: argparse.Namespace) -> None:
    bot = BotPlayer(
        None,
        search_top_k=args.search_top_k,
        search_ply=max(1, args.search_ply),
        noise=0.0,
        think_time_limit=args.engine_think_time if args.engine_mode == "time" else None,
        parallel_root_workers=max(0, getattr(args, "parallel_root_workers", 0)),
    )
    board = chess.Board()
    human_is_white = args.color == "white"

    while not board.is_game_over(claim_draw=True):
        print(board)
        print()
        if board.turn == chess.WHITE and human_is_white:
            stop_event, ponder_thread, ponder_replies = _start_human_turn_pondering(
                bot,
                board,
                engine_mode=args.engine_mode,
                search_ply=max(1, args.search_ply),
                engine_think_time=args.engine_think_time,
            )
            move = choose_human_move(board)
            cached_reply = ponder_replies.get(move.uci())
            stop_event.set()
            if ponder_thread.is_alive():
                ponder_thread.join(timeout=0.4)
            board.push(move)
            if (
                args.engine_mode == "depth"
                and cached_reply is not None
                and not board.is_game_over(claim_draw=True)
            ):
                reply_move = chess.Move.from_uci(cached_reply)
                if reply_move in board.legal_moves:
                    print(f"bot> {reply_move.uci()}")
                    board.push(reply_move)
            continue
        elif board.turn == chess.BLACK and not human_is_white:
            stop_event, ponder_thread, ponder_replies = _start_human_turn_pondering(
                bot,
                board,
                engine_mode=args.engine_mode,
                search_ply=max(1, args.search_ply),
                engine_think_time=args.engine_think_time,
            )
            move = choose_human_move(board)
            cached_reply = ponder_replies.get(move.uci())
            stop_event.set()
            if ponder_thread.is_alive():
                ponder_thread.join(timeout=0.4)
            board.push(move)
            if (
                args.engine_mode == "depth"
                and cached_reply is not None
                and not board.is_game_over(claim_draw=True)
            ):
                reply_move = chess.Move.from_uci(cached_reply)
                if reply_move in board.legal_moves:
                    print(f"bot> {reply_move.uci()}")
                    board.push(reply_move)
            continue
        else:
            move = bot.choose_move(board, rng=np.random.default_rng())
            print(f"bot> {move.uci()}")
        board.push(move)

    print(board)
    print(board.outcome(claim_draw=True))
    result = build_game_result_from_board(board)
    perspective = -1 if human_is_white else 1
    breakdown = score_game_result_breakdown(result, perspective=perspective, max_plies=200)
    print(_format_score_breakdown(breakdown))


def _start_human_turn_pondering(
    bot: BotPlayer,
    board: chess.Board,
    *,
    engine_mode: str,
    search_ply: int,
    engine_think_time: float,
) -> tuple[threading.Event, threading.Thread, dict[str, str]]:
    stop_event = threading.Event()
    ponder_replies: dict[str, str] = {}
    board_snapshot = board.copy(stack=True)

    def run() -> None:
        legal_moves = list(board_snapshot.legal_moves)
        if engine_mode == "depth":
            ponder_bot = BotPlayer(
                bot.genome,
                search_top_k=bot.search_top_k,
                search_ply=search_ply,
                noise=0.0,
                policy_temperature=bot.policy_temperature,
                parallel_root_workers=bot.parallel_root_workers,
                think_time_limit=None,
            )
            for move in legal_moves:
                if stop_event.is_set():
                    return
                reply = ponder_bot.best_reply_after(board_snapshot, move, search_ply=search_ply, think_time_limit=None)
                if reply is not None:
                    ponder_replies[move.uci()] = reply.uci()
            return

        think_slice = min(0.25, max(0.02, engine_think_time / 8.0))
        while not stop_event.is_set():
            for move in legal_moves:
                if stop_event.is_set():
                    return
                reply = bot.best_reply_after(
                    board_snapshot,
                    move,
                    search_ply=search_ply,
                    think_time_limit=think_slice,
                )
                if reply is not None:
                    ponder_replies[move.uci()] = reply.uci()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return stop_event, thread, ponder_replies


def run_engine_games(args: argparse.Namespace) -> None:
    if getattr(args, "dashboard", False):
        serve_engine_match_dashboard(
            host=args.host,
            port=args.port,
            games=max(1, args.games),
            stockfish_path=args.engine,
            stockfish_time_limit=max(0.001, float(args.time_limit)),
            search_top_k=args.search_top_k,
            search_ply=max(1, args.search_ply),
            engine_mode=args.engine_mode,
            engine_think_time=max(0.01, float(args.engine_think_time)),
            parallel_root_workers=max(0, getattr(args, "parallel_root_workers", 0)),
        )
        return

    bot = BotPlayer(
        None,
        search_top_k=args.search_top_k,
        search_ply=max(1, args.search_ply),
        noise=0.0,
        think_time_limit=args.engine_think_time if args.engine_mode == "time" else None,
        parallel_root_workers=max(0, getattr(args, "parallel_root_workers", 0)),
    )
    engine = UciPlayer(args.engine, time_limit=args.time_limit)
    try:
        wins = draws = losses = 0
        for game_index in range(args.games):
            bot_is_white = game_index % 2 == 0
            print(
                f"starting game {game_index + 1}/{args.games} "
                f"bot={'white' if bot_is_white else 'black'} "
                f"stockfish_time={args.time_limit:.3f}s "
                f"engine_mode={args.engine_mode}",
                flush=True,
            )
            result = _play_engine_match_verbose(
                bot=bot,
                engine=engine,
                bot_is_white=bot_is_white,
                max_plies=200,
            )
            perspective = result.winner if bot_is_white else -result.winner
            if perspective > 0:
                wins += 1
            elif perspective < 0:
                losses += 1
            else:
                draws += 1
            print(
                f"game={game_index + 1} outcome={result.outcome} "
                f"plies={result.plies} "
                f"bot_result={'win' if perspective > 0 else 'loss' if perspective < 0 else 'draw'}",
                flush=True,
            )
        print(f"summary wins={wins} draws={draws} losses={losses}", flush=True)
    finally:
        engine.close()


def _play_engine_match_verbose(
    bot: BotPlayer,
    engine: UciPlayer,
    *,
    bot_is_white: bool,
    max_plies: int,
):
    board = chess.Board()
    pgn: list[str] = []
    repetition_count = 0

    for ply in range(max_plies):
        if board.is_game_over(claim_draw=True):
            break

        fullmove = board.fullmove_number
        move_prefix = f"{fullmove}." if board.turn == chess.WHITE else f"{fullmove}..."

        actor = bot if board.turn == bot_is_white else engine
        move = actor.choose_move(board, rng=np.random.default_rng()) if actor is bot else actor.choose_move(board)
        san = board.san(move)
        pgn.append(san)
        board.push(move)
        if board.is_repetition(2):
            repetition_count += 1

        if actor is bot:
            stats = bot.search_stats()
            detail = (
                f"depth={stats.last_completed_depth}"
                if bot.think_time_limit is not None
                else f"time={stats.last_elapsed_seconds:.2f}s"
            )
            print(
                f"{move_prefix} {san}  bot  {detail}  "
                f"nodes={stats.positions_this_turn:,} total={stats.total_positions:,}",
                flush=True,
            )
        else:
            print(f"{move_prefix} {san}  stockfish", flush=True)

    if not board.is_game_over(claim_draw=True):
        return build_game_result_from_board(
            board,
            pgn=pgn,
            repetition_count=repetition_count,
            forced_winner=0,
            forced_outcome="max-plies",
        )

    return build_game_result_from_board(board, pgn=pgn, repetition_count=repetition_count)


def run_web_game(args: argparse.Namespace) -> None:
    serve_web_ui(
        host=args.host,
        port=args.port,
        color=args.color,
        search_top_k=args.search_top_k,
        search_ply=max(1, args.search_ply),
        engine_mode=args.engine_mode,
        engine_think_time=args.engine_think_time,
        parallel_root_workers=max(0, getattr(args, "parallel_root_workers", 0)),
        enable_chatgpt_bridge=bool(getattr(args, "enable_chatgpt_bridge", False)),
    )


def run_human_learning(args: argparse.Namespace) -> None:
    payload = load_checkpoint(args.checkpoint)
    config: EvolutionConfig = payload["config"]
    config.search_ply = max(1, args.search_ply)
    population: list[Individual] = payload["population"]
    generation = int(payload["generation"])
    trainer = EvolutionTrainer(config, initial_population=population)
    trainer._reset_scores()

    candidate_pool = min(args.candidate_pool, len(trainer.population))
    candidates = trainer.population[:candidate_pool]
    rng = np.random.default_rng(config.random_seed + generation + 1)

    for game_index in range(args.games):
        individual = candidates[game_index % len(candidates)]
        bot = BotPlayer(
            individual.genome,
            search_top_k=args.search_top_k,
            search_ply=max(1, args.search_ply),
            noise=0.0,
        )
        human_is_white = _human_is_white(args.color, game_index)
        result = _play_human_vs_bot(bot, human_is_white, rng)
        perspective = -result.winner if human_is_white else result.winner
        score_perspective = -1 if human_is_white else 1
        individual.score += score_game_result(
            result,
            perspective=score_perspective,
            max_plies=config.max_plies,
        )
        if perspective > 0:
            individual.wins += 1
        elif perspective < 0:
            individual.losses += 1
        else:
            individual.draws += 1
        print(
            f"game={game_index + 1} bot_result="
            f"{'win' if perspective > 0 else 'loss' if perspective < 0 else 'draw'}"
        )

    trainer.population.sort(key=lambda item: item.score, reverse=True)
    best = trainer.population[0]
    next_population = trainer._breed_next_generation()
    next_generation = generation + 1
    next_payload = {
        "generation": next_generation,
        "config": config,
        "population": next_population,
        "best": best,
    }
    checkpoint_dir = Path(config.checkpoint_dir)
    save_checkpoint_payload(next_payload, checkpoint_dir / f"generation_{next_generation:04d}.pkl")
    save_checkpoint_payload(next_payload, checkpoint_dir / "latest.pkl")
    print(
        f"saved_generation={next_generation} best_score={best.score:.2f} "
        f"record={best.wins}/{best.draws}/{best.losses}"
    )


def run_inspect(args: argparse.Namespace) -> None:
    payload = load_checkpoint(args.checkpoint)
    checkpoint = Path(args.checkpoint)
    print(f"path={checkpoint}")
    if payload.get("kind") == "modern-policy-value":
        print("kind=modern-policy-value")
        print(f"iteration={payload.get('iteration', 0)}")
        metrics = payload.get("metrics", {})
        print(f"loss={metrics.get('loss', 0.0):.4f}")
        print(f"policy_loss={metrics.get('policy_loss', 0.0):.4f}")
        print(f"value_loss={metrics.get('value_loss', 0.0):.4f}")
        print(f"examples={metrics.get('examples', 0)}")
        return
    best = payload["best"]
    print("kind=evolutionary")
    print(f"generation={payload['generation']}")
    print(f"best_score={best.score:.2f}")
    print(f"record={best.wins}/{best.draws}/{best.losses}")


def _play_human_vs_bot(
    bot: BotPlayer,
    human_is_white: bool,
    rng: np.random.Generator,
) -> "GameResult":
    board = chess.Board()
    while not board.is_game_over(claim_draw=True):
        print(board)
        print()
        if (board.turn == chess.WHITE and human_is_white) or (board.turn == chess.BLACK and not human_is_white):
            move = choose_human_move(board)
        else:
            move = bot.choose_move(board, rng=rng)
            print(f"bot> {move.uci()}")
        board.push(move)
    print(board)
    print(board.outcome(claim_draw=True))
    return build_game_result_from_board(board)


def _human_is_white(color: str, game_index: int) -> bool:
    if color == "white":
        return True
    if color == "black":
        return False
    return game_index % 2 == 0


def _format_score_breakdown(breakdown) -> str:
    lines = [
        "bot score breakdown:",
        f"  total: {breakdown.total:.2f}",
        f"  base ({breakdown.result_label}): {breakdown.base_score:.2f}",
        f"  shaping ({breakdown.quality_label}): {breakdown.shaping_bonus:.2f}",
        f"  repetition penalty applied: {breakdown.repetition_penalty:.2f}",
        f"  survival ratio: {breakdown.survival_ratio:.2f}",
        f"  material from bot perspective: {breakdown.material_from_perspective:.2f}",
    ]
    return "\n".join(lines)
