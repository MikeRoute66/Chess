import { callRules } from "./rules-client.js";

const levels = [
  { key: "casual", label: "Casual", skill: 4 },
  { key: "club", label: "Club", skill: 10 },
  { key: "strong", label: "Strong", skill: 20 },
];
const names = { q: "queen", r: "rook", b: "bishop", n: "knight" };

let engine;
let engineQueue = Promise.resolve();

function analyze(fen, { nodes, skill = 20 } = {}) {
  const search = engineQueue.then(() => new Promise((resolve, reject) => {
    if (!engine) engine = new Worker("./stockfish-19-lite-single.js");
    let score;
    const timeout = setTimeout(() => fail("Stockfish timed out."), 20000);
    function fail(message) {
      clearTimeout(timeout);
      engine.terminate();
      engine = null;
      reject(new Error(message));
    }
    engine.onerror = () => fail("Could not start browser Stockfish.");
    engine.onmessage = ({ data }) => {
      const line = String(data);
      const evaluation = / score (cp|mate) (-?\d+)/.exec(line);
      if (evaluation) {
        const sign = fen.split(" ")[1] === "w" ? 1 : -1;
        const value = Number(evaluation[2]) * sign;
        score = evaluation[1] === "cp"
          ? { centipawns: value, mate: null }
          : { centipawns: null, mate: value };
      }
      if (line.startsWith("bestmove ")) {
        clearTimeout(timeout);
        resolve({ move: line.split(" ")[1], score });
      }
    };
    engine.postMessage(`setoption name Skill Level value ${skill}`);
    engine.postMessage(`position fen ${fen}`);
    engine.postMessage(nodes ? `go nodes ${nodes}` : "go movetime 200");
  }));
  engineQueue = search.catch(() => {});
  return search;
}

let game;
let gameId = 0;
let actions = Promise.resolve();
function serialize(run) {
  const next = actions.then(run);
  actions = next.catch(() => {});
  return next;
}
const initialized = serialize(() => newGame({}));

async function newGame(options) {
  const mode = ["engine", "chatgpt", "stockgpt", "ai-mania"].includes(options.opponent_kind)
    ? options.opponent_kind : "engine";
  const color = options.color === "black" ? "black" : "white";
  const rulesColor = mode === "stockgpt" ? (color === "white" ? "black" : "white") : color;
  const snapshot = await callRules("new", rulesColor);
  game = {
    id: ++gameId, mode, color,
    difficulty: levels.find(level => level.key === options.difficulty) || levels[1],
    nodes: Math.max(1, Math.min(100000, Math.trunc(Number(options.engine_node_limit)) || 1000)),
    history: [snapshot.fen], snapshot, scores: new Map(),
    lastMove: null, error: null,
  };
  queueEngineTurn(game);
  return state();
}

function shouldPlayEngine(current) {
  const snapshot = current.snapshot;
  if (snapshot.result) return false;
  if (current.mode === "engine") return snapshot.turn !== current.color;
  return current.mode === "stockgpt" && snapshot.turn !== current.color;
}

function queueEngineTurn(current) {
  if (shouldPlayEngine(current)) void playEngineTurn(current);
}

async function playEngineTurn(current) {
  try {
    const fen = current.snapshot.fen;
    const valid = await callRules("valid", fen);
    if (!valid.valid) throw new Error("Stockfish cannot play this nonstandard position.");
    const settings = current.mode === "stockgpt" ? { nodes: current.nodes } : { skill: current.difficulty.skill };
    const { move } = await analyze(fen, settings);
    await serialize(async () => {
      if (game !== current || current.snapshot.fen !== fen) return;
      const action = current.mode === "stockgpt" ? "user" : "engine";
      record(await callRules(action, move), true);
    });
  } catch (error) {
    if (game === current) game.error = error.message;
  }
}

function awaitingModel() {
  const { mode, color, snapshot } = game;
  return !snapshot.result && (
    mode === "ai-mania" || (mode === "stockgpt" && snapshot.turn === color)
    || (mode === "chatgpt" && snapshot.turn !== color)
  );
}

function record(snapshot, opponentMove) {
  const { pre_forced_result_fen: before } = snapshot;
  if (before && !game.history.includes(before)) game.history.push(before);
  if (game.history.at(-1) !== snapshot.fen) game.history.push(snapshot.fen);
  game.snapshot = snapshot;
  game.lastMove = opponentMove ? snapshot.last_move_san : null;
  game.error = null;
}

function resultCode(result) {
  return result.winner === "white" ? "1-0" : result.winner === "black" ? "0-1" : "1/2-1/2";
}

function state() {
  const { snapshot, mode, color } = game;
  const result = snapshot.result
    ? `${snapshot.result.winner ? `${snapshot.result.winner} wins` : "Draw"} by ${snapshot.result.termination}`
    : null;
  const legal = {};
  const humanTurn = !result && ["engine", "chatgpt"].includes(mode) && snapshot.turn === color;
  if (humanTurn) {
    for (const move of snapshot.legal_moves) {
      (legal[move.from] ??= []).push({
        uci: move.uci,
        to: move.to,
        promotion: names[move.uci[4]] || "",
      });
    }
  }
  return {
    game_id: game.id, board: { fen: snapshot.fen, moves: snapshot.moves_san, history_fens: [...game.history] },
    human_color: color, opponent_kind: mode, stockgpt_model: mode === "stockgpt" ? "clipboard" : null,
    engines: ["Browser Stockfish"], engine_path: "Browser Stockfish",
    engine_node_limit: mode === "stockgpt" ? game.nodes : null,
    difficulty_presets: levels, difficulty_preset: game.difficulty.key,
    time_controls: [], clocks: { enabled: false }, legal_moves: legal, result,
    status: result || game.error || (humanTurn ? "Your turn" : awaitingModel() ? "Enter the model's move" : "Stockfish thinking"),
    last_opponent_move_text: game.lastMove,
    bridge_modes: { enabled: true, stock_enabled: true, mania_enabled: true },
  };
}

async function review(query) {
  const current = game;
  const index = Number(query.get("index"));
  if (Number(query.get("game_id")) !== current.id || !current.snapshot.result ||
      !Number.isInteger(index) || index < 0 || index >= current.history.length) {
    throw new Error("Select a position in the completed game.");
  }
  if (index === current.history.length - 1) return { result: resultCode(current.snapshot.result) };
  const fen = current.history[index];
  if (!current.scores.has(fen)) {
    const pending = (async () => {
      if (!(await callRules("valid", fen)).valid) {
        return { unavailable: "Stockfish cannot evaluate this nonstandard position." };
      }
      const { score } = await analyze(fen);
      return score || { unavailable: "Stockfish returned no evaluation." };
    })();
    current.scores.set(fen, pending);
    pending.catch(() => current.scores.delete(fen));
  }
  return current.scores.get(fen);
}

export async function request(path, options) {
  await initialized;
  const url = new URL(path, location.href);
  switch (url.pathname) {
    case "/api/state":
      return state();
    case "/api/new-game":
      return serialize(() => newGame(JSON.parse(options.body)));
    case "/api/move":
      return serialize(async () => {
        if (game.snapshot.result || !["engine", "chatgpt"].includes(game.mode) ||
            game.snapshot.turn !== game.color) throw new Error("It is not your turn.");
        const { uci } = JSON.parse(options.body);
        if (!game.snapshot.legal_moves.some(move => move.uci === uci)) throw new Error("Illegal move.");
        record(await callRules("user", uci), false);
        queueEngineTurn(game);
        return state();
      });
    case "/api/review-eval":
      return review(url.searchParams);
    default:
      throw new Error("Unknown game request.");
  }
}

const form = document.createElement("form");
form.className = "pages-model-move";
form.hidden = true;
form.innerHTML = `
  <label>Model move <input name="move" required autocomplete="off" placeholder="e.g. Nf6 or g8f6"></label>
  <button type="submit" class="secondary-button">Play move</button>
  <span role="status"></span>`;
const copyPanel = document.getElementById("stockgpt-copy-panel");
copyPanel.after(form);
form.addEventListener("submit", async event => {
  event.preventDefault();
  const message = form.querySelector('[role="status"]');
  const button = form.querySelector("button");
  button.disabled = true;
  try {
    await serialize(async () => {
      if (!awaitingModel()) throw new Error("It is not the model's turn.");
      record(await callRules("model", form.elements.move.value.trim()), true);
      queueEngineTurn(game);
    });
    form.reset();
    message.textContent = "";
  } catch (error) {
    message.textContent = error.message;
  } finally {
    button.disabled = false;
  }
});

export function render() {
  const isManualMode = game && ["chatgpt", "stockgpt", "ai-mania"].includes(game.mode);
  form.hidden = !isManualMode || !awaitingModel();
}
