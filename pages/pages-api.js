import { callRules } from "./rules-client.js";

const levels = [
  { key: "casual", label: "Casual", skill: 4 },
  { key: "club", label: "Club", skill: 10 },
  { key: "strong", label: "Strong", skill: 20 },
];
const names = { q: "queen", r: "rook", b: "bishop", n: "knight" };

let engine;
let engineQueue = Promise.resolve();

function analyze(fen, { skill = 20 } = {}) {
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
    engine.postMessage("go movetime 200");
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
  const players = {white: "human", black: "engine"};
  for (const color of ["white", "black"]) {
    if (["human", "ai", "engine"].includes(options[color])) players[color] = options[color];
  }
  const snapshot = await callRules("new", "white");
  game = {
    id: ++gameId, players,
    color: players.black === "human" && players.white !== "human" ? "black" : "white",
    difficulty: levels.find(level => level.key === options.difficulty) || levels[1],
    history: [snapshot.fen], snapshot, scores: new Map(),
    error: null,
  };
  queueEngineTurn(game);
  return state();
}

function queueEngineTurn(current) {
  if (!current.snapshot.result && current.players[current.snapshot.turn] === "engine") {
    void playEngineTurn(current);
  }
}

async function playEngineTurn(current) {
  try {
    const fen = current.snapshot.fen;
    const valid = await callRules("valid", fen);
    if (!valid.valid) throw new Error("Stockfish cannot play this nonstandard position.");
    if (game !== current) return;
    const { move } = await analyze(fen, { skill: current.difficulty.skill });
    await serialize(async () => {
      if (game !== current || current.snapshot.fen !== fen) return;
      record(await callRules("engine", move));
      queueEngineTurn(current);
    });
  } catch (error) {
    if (game === current) game.error = error.message;
  }
}

function awaitingModel() {
  return game && !game.snapshot.result && game.players[game.snapshot.turn] === "ai";
}

function record(snapshot) {
  const { pre_forced_result_fen: before } = snapshot;
  if (before && !game.history.includes(before)) game.history.push(before);
  if (game.history.at(-1) !== snapshot.fen) game.history.push(snapshot.fen);
  game.snapshot = snapshot;
  game.error = null;
}

function resultCode(result) {
  return result.winner === "white" ? "1-0" : result.winner === "black" ? "0-1" : "1/2-1/2";
}

function state() {
  const { snapshot, players, color } = game;
  const result = snapshot.result
    ? `${snapshot.result.winner ? `${snapshot.result.winner} wins` : "Draw"} by ${snapshot.result.termination}`
    : null;
  const legal = {};
  const humanTurn = !result && players[snapshot.turn] === "human";
  const side = snapshot.turn === "white" ? "White" : "Black";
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
    human_color: color, players,
    difficulty_presets: levels, difficulty_preset: game.difficulty.key,
    legal_moves: legal, result,
    status: result || game.error || (humanTurn ? `${side} to move` : awaitingModel() ? `${side} AI to move` : `${side} engine thinking`),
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
        if (game.snapshot.result || game.players[game.snapshot.turn] !== "human") throw new Error("It is not a human turn.");
        const { uci } = JSON.parse(options.body);
        if (!game.snapshot.legal_moves.some(move => move.uci === uci)) throw new Error("Illegal move.");
        record(await callRules("user", uci));
        queueEngineTurn(game);
        return state();
      });
    case "/api/review-eval":
      return review(url.searchParams);
    default:
      throw new Error("Unknown game request.");
  }
}

const form = document.querySelector(".pages-model-move");
const whitePlayer = document.getElementById("white-player");
const blackPlayer = document.getElementById("black-player");
const difficulty = document.getElementById("difficulty");
const aiLabel = document.getElementById("ai-move-label");

export function syncControls(data) {
  whitePlayer.value = data.players.white;
  blackPlayer.value = data.players.black;
  difficulty.replaceChildren(...data.difficulty_presets.map(level => new Option(level.label, level.key)));
  difficulty.value = data.difficulty_preset;
}

export function gameOptions() {
  return {white: whitePlayer.value, black: blackPlayer.value, difficulty: difficulty.value};
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  const message = form.querySelector('[role="status"]');
  const button = form.querySelector("button");
  const submittingGame = game;
  button.disabled = true;
  try {
    await serialize(async () => {
      if (game !== submittingGame || !awaitingModel()) throw new Error("It is not the model's turn.");
      record(await callRules("model", form.elements.move.value.trim()));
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
  form.hidden = !awaitingModel();
  if (!form.hidden) {
    aiLabel.textContent = game.snapshot.turn === "white" ? "White AI move" : "Black AI move";
  }
}
