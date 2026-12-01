from __future__ import annotations

import argparse

from .uci import DEFAULT_ENGINE_PATH


def run_wizard() -> None:
    print("Chess Search Engine")
    print("Choose an action:")
    print("1. Play against the search engine in the browser")
    print("2. Play against the search engine in the terminal")
    print("3. Run search engine vs Stockfish")

    choice = _prompt_choice("Action", {"1", "2", "3"}, "1")

    if choice == "1":
        from .cli import run_web_game
        engine_mode = _prompt_menu(
            "Search Mode",
            [
                ("Depth (Recommended)", "Choose a fixed search depth.", "depth"),
                ("Time", "Choose a fixed think time per move.", "time"),
            ],
            "1",
        )

        args = argparse.Namespace(
            color=_prompt_menu(
                "Play As",
                [
                    ("White (Recommended)", "You move first.", "white"),
                    ("Black", "Engine moves first.", "black"),
                ],
                "1",
            ),
            host="127.0.0.1",
            port=_prompt_int("Port", 8000),
            search_top_k=12,
            search_ply=_prompt_int("Search depth", 3) if engine_mode == "depth" else 3,
            engine_mode=engine_mode,
            engine_think_time=_prompt_float("Engine think time", 1.0) if engine_mode == "time" else 1.0,
            parallel_root_workers=0,
        )
        print("Open the shown URL in your browser.")
        print("Inside the UI you can switch between the search engine and Stockfish, choose depth or think time, choose difficulty, and set clocks when applicable.")
        run_web_game(args)
        return

    if choice == "2":
        from .cli import run_human_game
        engine_mode = _prompt_menu(
            "Search Mode",
            [
                ("Depth (Recommended)", "Choose a fixed search depth.", "depth"),
                ("Time", "Choose a fixed think time per move.", "time"),
            ],
            "1",
        )

        args = argparse.Namespace(
            color=_prompt_menu(
                "Play As",
                [
                    ("White (Recommended)", "You move first.", "white"),
                    ("Black", "Engine moves first.", "black"),
                ],
                "1",
            ),
            search_top_k=12,
            search_ply=_prompt_int("Search depth", 3) if engine_mode == "depth" else 3,
            engine_mode=engine_mode,
            engine_think_time=_prompt_float("Engine think time", 1.0) if engine_mode == "time" else 1.0,
            parallel_root_workers=0,
        )
        run_human_game(args)
        return

    from .cli import run_engine_games
    engine_mode = _prompt_menu(
        "Search Mode",
        [
            ("Depth (Recommended)", "Choose a fixed search depth.", "depth"),
            ("Time", "Choose a fixed think time per move.", "time"),
        ],
        "1",
    )

    args = argparse.Namespace(
        engine=_prompt_text("Stockfish path", DEFAULT_ENGINE_PATH),
        games=_prompt_int("Games", 2),
        time_limit=_prompt_float("Stockfish think time", 0.05),
        search_top_k=12,
        search_ply=_prompt_int("Search depth", 3) if engine_mode == "depth" else 3,
        engine_mode=engine_mode,
        engine_think_time=_prompt_float("Engine think time", 1.0) if engine_mode == "time" else 1.0,
        parallel_root_workers=0,
        dashboard=True,
        host="127.0.0.1",
        port=8011,
    )
    run_engine_games(args)


def _prompt_text(label: str, default: str) -> str:
    raw = input(f"{label} [{default}]: ").strip()
    return raw or default


def _prompt_int(label: str, default: int) -> int:
    while True:
        raw = input(f"{label} [{default}]: ").strip()
        if not raw:
            return default
        try:
            return int(raw)
        except ValueError:
            print("Enter a whole number.")


def _prompt_float(label: str, default: float) -> float:
    while True:
        raw = input(f"{label} [{default}]: ").strip()
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            print("Enter a number.")


def _prompt_choice(label: str, choices: set[str], default: str) -> str:
    while True:
        raw = input(f"{label} [{default}]: ").strip().lower()
        if not raw:
            return default
        if raw in choices:
            return raw
        print(f"Choose one of: {', '.join(sorted(choices))}")


def _prompt_menu(
    title: str,
    options: list[tuple[str, str, str]],
    default_choice: str,
) -> str:
    print(title)
    for index, (label, description, _value) in enumerate(options, start=1):
        print(f"{index}. {label}")
        print(f"   {description}")
    valid = {str(index): value for index, (_label, _description, value) in enumerate(options, start=1)}
    while True:
        raw = input(f"Choice [{default_choice}]: ").strip()
        if not raw:
            return valid[default_choice]
        if raw in valid:
            return valid[raw]
        print(f"Choose one of: {', '.join(valid)}")
