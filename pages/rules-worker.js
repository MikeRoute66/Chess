importScripts("./pyodide/pyodide.js");

const ready = (async () => {
  const python = await loadPyodide({ indexURL: new URL("./pyodide/", self.location.href).href });
  const archive = await fetch("./rules.zip");
  if (!archive.ok) throw new Error("Could not load the chess rules.");
  python.unpackArchive(await archive.arrayBuffer(), "zip");
  python.runPython(`
import chess
import json
from chatgpt_rules import ChatGPTChessController

game = ChatGPTChessController()
civ = None
hydro_enabled = False

def search_hydro(icn, time_ms, depth):
    from chessbots.hydrochess_bridge import HydroChessError, HydroChessResult
    try:
        result = json.loads(hydro_search(icn, time_ms, depth or 0))
    except Exception as exc:
        raise HydroChessError(str(exc)) from exc
    if result is None:
        raise HydroChessError("HydroChess returned no move.")
    return HydroChessResult(**result)

def dispatch(action, value):
    if action.startswith("civ:"):
        return dispatch_civ(action.removeprefix("civ:"), value)
    if action == "new":
        return game.new_game(value)
    if action == "user":
        return game.record_user_move(value)
    if action == "engine":
        if chess.Move.from_uci(value) not in game.session.board.legal_moves:
            raise ValueError("Stockfish returned an illegal move.")
        return game.play_ai_move(value)
    if action == "model":
        return game.play_ai_move(value)
    board = chess.Board(value)
    return {"valid": board.is_valid()}

def dispatch_civ(action, value):
    global civ, hydro_enabled
    if civ is None:
        from chessbots.chess_civ import ChessCivController
        civ = ChessCivController()
        civ.new_game({"white_control": "human", "black_control": "local"})
    if action == "init-hydro":
        from chessbots.hydrochess_bridge import HydroChessBridge
        civ.hydro = HydroChessBridge(search_hydro)
        hydro_enabled = True
        return civ.new_game({"white_control": "human", "black_control": "hydro"})
    if action == "state":
        return civ.payload()
    if action == "new-game":
        from chessbots.chess_civ import normalize_control
        options = value.to_py()
        options["white_control"] = normalize_control(options.get("white_control"), "human")
        options["black_control"] = normalize_control(options.get("black_control"), "hydro" if hydro_enabled else "local")
        if options["white_control"] == "hydro" or (options["black_control"] == "hydro" and not hydro_enabled):
            raise ValueError("HydroChess is available for Black in the HydroChess browser build.")
        return civ.new_game(options)
    if action == "move":
        return civ.play_move(value)
    if action == "undo":
        return civ.undo()
    if action == "engine-turn":
        return civ.play_engine_turn()
    raise ValueError("Unknown Alexandria request.")
`);
  return python;
})();

let hydroReady;
async function loadHydro(python) {
  const { default: init, Engine } = await import("./hydrochess/hydrochess_wasm.js");
  await init();
  python.globals.set("hydro_search", (icn, timeMs, depth) => {
    const engine = Engine.from_icn(icn, {});
    try {
      const answer = engine.get_best_move_with_time(timeMs, true, depth || undefined);
      return JSON.stringify(answer && { move_text: `${answer.from}>${answer.to}`, eval_cp: answer.eval });
    } finally {
      engine.free();
    }
  });
}

self.onmessage = async ({ data: { id, action, value } }) => {
  try {
    const python = await ready;
    if (action === "civ:init-hydro") {
      hydroReady ??= loadHydro(python);
      await hydroReady;
    }
    const dispatch = python.globals.get("dispatch");
    let result;
    try {
      result = dispatch(action, value);
    } finally {
      dispatch.destroy();
    }
    try {
      self.postMessage({ id, result: result.toJs({ dict_converter: Object.fromEntries }) });
    } finally {
      result.destroy();
    }
  } catch (error) {
    const message = error.message.trim().split("\n").at(-1);
    self.postMessage({ id, error: message });
  }
};
