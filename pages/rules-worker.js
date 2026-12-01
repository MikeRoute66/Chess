importScripts("./pyodide/pyodide.js");

const ready = (async () => {
  const python = await loadPyodide({ indexURL: new URL("./pyodide/", self.location.href).href });
  const archive = await fetch("./rules.zip");
  if (!archive.ok) throw new Error("Could not load the chess rules.");
  python.unpackArchive(await archive.arrayBuffer(), "zip");
  python.runPython(`
import chess
from chatgpt_rules import ChatGPTChessController

game = ChatGPTChessController()
civ = None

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
    global civ
    if civ is None:
        from chessbots.chess_civ import ChessCivController
        civ = ChessCivController()
        civ.new_game({"white_control": "human", "black_control": "local"})
    if action == "state":
        return civ.payload()
    if action == "new-game":
        options = value.to_py()
        if "hydro" in (options.get("white_control"), options.get("black_control")):
            raise ValueError("Choose Human or Local Engine in the browser edition.")
        return civ.new_game(options)
    if action == "move":
        return civ.play_move(value)
    if action == "undo":
        return civ.undo()
    if action == "engine-turn":
        return civ.play_engine_turn()
    raise ValueError("Unknown Alexandria request.")
`);
  return python.globals.get("dispatch");
})();

self.onmessage = async ({ data: { id, action, value } }) => {
  try {
    const dispatch = await ready;
    const result = dispatch(action, value);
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
