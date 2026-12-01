from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import chess
import chess.engine
import numpy as np


DEFAULT_ENGINE_PATH = "vendor/stockfish/stockfish.exe" if os.name == "nt" else "vendor/stockfish/stockfish"


@dataclass
class UciPlayer:
    engine_path: str
    time_limit: float = 0.05
    node_limit: int | None = None
    options: dict[str, int | str | bool] | None = None
    _engine: chess.engine.SimpleEngine | None = None

    def choose_move(
        self,
        board: chess.Board,
        rng: np.random.Generator | None = None,
    ) -> chess.Move:
        del rng
        result = self._get_engine().play(board, self._search_limit())
        return result.move

    def best_move_and_value(
        self,
        board: chess.Board,
    ) -> tuple[chess.Move, float]:
        engine = self._get_engine()
        info = engine.analyse(board, self._search_limit())
        pv = info.get("pv")
        if not pv:
            result = engine.play(board, self._search_limit())
            move = result.move
        else:
            move = pv[0]
        score = info.get("score")
        if score is None:
            return move, 0.0
        pov = score.pov(board.turn)
        if pov.is_mate():
            mate = pov.mate()
            if mate is None:
                return move, 0.0
            return move, 1.0 if mate > 0 else -1.0
        cp = pov.score(mate_score=100000) or 0
        return move, float(np.tanh(cp / 600.0))

    def evaluate(self, board: chess.Board) -> chess.engine.PovScore:
        return self._get_engine().analyse(board, self._search_limit(), info=chess.engine.INFO_SCORE)["score"]

    def _get_engine(self) -> chess.engine.SimpleEngine:
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(self.engine_path)
            if self.options:
                self._engine.configure(self.options)
        return self._engine

    def close(self) -> None:
        engine, self._engine = self._engine, None
        if engine is not None:
            try:
                engine.quit()
            except chess.engine.EngineTerminatedError:
                pass

    def _search_limit(self) -> chess.engine.Limit:
        if self.node_limit is not None:
            return chess.engine.Limit(nodes=self.node_limit)
        return chess.engine.Limit(time=self.time_limit)


def engine_exists(path: str | None) -> bool:
    return bool(path and Path(path).is_file())
