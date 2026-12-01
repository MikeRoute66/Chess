const statusEl = document.getElementById("status");
const statsEl = document.getElementById("stats");
const generationEl = document.getElementById("generation");
const phaseEl = document.getElementById("phase");
const completedEl = document.getElementById("completed");
const scheduledEl = document.getElementById("scheduled");
const policyAccuracyEl = document.getElementById("policy-accuracy");
const valueMaeEl = document.getElementById("value-mae");
const teacherScoreEl = document.getElementById("teacher-score");
const etaEl = document.getElementById("eta");
const messageEl = document.getElementById("message");
const boardGridEl = document.getElementById("board-grid");
const notationListEl = document.getElementById("notation-list");
const leaderboardEl = document.getElementById("leaderboard");
const recentResultsEl = document.getElementById("recent-results");
const watchBestEl = document.getElementById("watch-best");
const viewerEl = document.getElementById("viewer");
const viewerBoardEl = document.getElementById("viewer-board");
const viewerEvalEl = document.getElementById("viewer-eval");
const viewerEvalFillEl = document.getElementById("viewer-eval-fill");
const viewerEvalMarkerEl = document.getElementById("viewer-eval-marker");
const viewerStockfishEvalEl = document.getElementById("viewer-stockfish-eval");
const viewerStockfishEvalFillEl = document.getElementById("viewer-stockfish-eval-fill");
const viewerStockfishEvalMarkerEl = document.getElementById("viewer-stockfish-eval-marker");
const viewerWhiteLabelEl = document.getElementById("viewer-white-label");
const viewerBlackLabelEl = document.getElementById("viewer-black-label");
const viewerResultFlashEl = document.getElementById("viewer-result-flash");
const viewerTitleEl = document.getElementById("viewer-title");
const viewerSubtitleEl = document.getElementById("viewer-subtitle");
const closeViewerEl = document.getElementById("close-viewer");

let currentState = null;
let selectedViewerGameId = null;
let selectedViewerBotIndex = null;
let watchMode = false;
let pollInFlight = false;
let stream = null;
let boardTiles = new Map();
let pendingBoardGames = [];
let boardFlushTimer = null;
let lastViewerFinishedGameId = null;
let viewerFlashTimer = null;
let etaTimer = null;

const MINI_BOARD_FLUSH_MS = 150;

async function requestState() {
  const response = await fetch("/api/state");
  if (!response.ok) {
    throw new Error(`State request failed: ${response.status}`);
  }
  return response.json();
}

function applyState(nextState) {
  currentState = nextState;
  render();
}

function render() {
  if (!currentState) return;
  renderDashboardMode();
  statusEl.textContent = currentState.status;
  generationEl.textContent = `${currentState.generation}/${currentState.generations}`;
  phaseEl.textContent = currentState.phase;
  completedEl.textContent = currentState.completed_games;
  scheduledEl.textContent = currentState.scheduled_games;
  policyAccuracyEl.textContent = formatPercent(currentState.policy_accuracy);
  valueMaeEl.textContent = formatMetric(currentState.value_mae, 3);
  teacherScoreEl.textContent = formatPercentFromWhole(currentState.teacher_score_pct);
  renderEta();
  messageEl.textContent = currentState.error || currentState.message || "";
  renderWatchButton();
  scheduleBoardRender(currentState.active_games || []);
  renderNotation();
  renderLeaderboard(currentState.leaderboard || []);
  renderRecentResults(currentState.recent_results || []);
  renderViewer();
}

function renderDashboardMode() {
  if (!statsEl) {
    return;
  }
  statsEl.style.display = currentState?.mode === "engine_match" ? "none" : "grid";
}

function formatMetric(value, digits = 2) {
  return Number.isFinite(value) ? Number(value).toFixed(digits) : "-";
}

function formatPercent(value) {
  return Number.isFinite(value) ? `${(Number(value) * 100).toFixed(1)}%` : "-";
}

function formatPercentFromWhole(value) {
  return Number.isFinite(value) ? `${Number(value).toFixed(1)}%` : "-";
}

function renderEta() {
  if (!etaEl) {
    return;
  }
  const etaSeconds = currentState?.eta_seconds;
  const etaUpdatedAt = currentState?.eta_updated_at;
  if (!Number.isFinite(etaSeconds)) {
    etaEl.textContent = "-";
    stopEtaTimer();
    return;
  }
  const elapsed = Number.isFinite(etaUpdatedAt) ? Math.max(0, Date.now() / 1000 - Number(etaUpdatedAt)) : 0;
  const remaining = Math.max(0, Number(etaSeconds) - elapsed);
  etaEl.textContent = formatDuration(remaining);
  if (remaining > 0 && currentState?.status === "running") {
    startEtaTimer();
  } else {
    stopEtaTimer();
  }
}

function startEtaTimer() {
  if (etaTimer !== null) {
    return;
  }
  etaTimer = window.setInterval(() => {
    renderEta();
  }, 1000);
}

function stopEtaTimer() {
  if (etaTimer === null) {
    return;
  }
  window.clearInterval(etaTimer);
  etaTimer = null;
}

function formatDuration(totalSeconds) {
  const seconds = Math.max(0, Math.round(totalSeconds));
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const secs = seconds % 60;
  if (hours > 0) {
    return `${hours}:${String(minutes).padStart(2, "0")}:${String(secs).padStart(2, "0")}`;
  }
  return `${minutes}:${String(secs).padStart(2, "0")}`;
}

function scheduleBoardRender(games) {
  pendingBoardGames = games;
  if (boardFlushTimer !== null) {
    return;
  }
  boardFlushTimer = window.setTimeout(() => {
    boardFlushTimer = null;
    flushBoardRender(pendingBoardGames);
  }, MINI_BOARD_FLUSH_MS);
}

function flushBoardRender(games) {
  if (games.length === 0) {
    boardTiles.clear();
    boardGridEl.innerHTML = "<p>No active games in this phase.</p>";
    return;
  }
  if (boardGridEl.firstElementChild?.tagName === "P") {
    boardGridEl.innerHTML = "";
  }
  const nextIds = new Set(games.map((game) => game.id));
  for (const [gameId, tile] of boardTiles.entries()) {
    if (nextIds.has(gameId)) {
      continue;
    }
    tile.remove();
    boardTiles.delete(gameId);
  }
  for (const game of games) {
    let tile = boardTiles.get(game.id);
    if (!tile) {
      tile = createBoardTile(game);
      boardTiles.set(game.id, tile);
      boardGridEl.appendChild(tile);
    }
    updateBoardTile(tile, game);
  }
}

function createBoardTile(game) {
  const tile = document.createElement("article");
  tile.className = "board-tile";

  const board = document.createElement("chess-board");
  board.draggablePieces = false;
  board.showNotation = false;
  board.moveSpeed = 22;
  board.snapSpeed = 0;

  const meta = document.createElement("div");
  meta.className = "board-meta";

  tile.appendChild(board);
  tile.appendChild(meta);
  tile.boardEl = board;
  tile.metaEl = meta;
  tile.lastFen = "";
  tile.currentGame = game;
  tile.addEventListener("click", () => openViewer(tile.currentGame));
  return tile;
}

function updateBoardTile(tile, game) {
  tile.currentGame = game;
  if (tile.lastFen !== game.fen) {
    setBoardPosition(tile.boardEl, game.fen, false);
    tile.lastFen = game.fen;
  }
  tile.metaEl.innerHTML = `
    <p><strong>${game.white}</strong> vs <strong>${game.black}</strong></p>
    <p>${game.source} · plies ${game.plies}</p>
    <p>${game.finished ? game.result : "live"}</p>
  `;
}

function renderLeaderboard(entries) {
  leaderboardEl.innerHTML = "";
  if (entries.length === 0) {
    leaderboardEl.innerHTML = "<p>No scores yet.</p>";
    return;
  }
  for (const [position, entry] of entries.entries()) {
    const rank = Number.isFinite(entry.rank) ? entry.rank : position + 1;
    const index = Number.isFinite(entry.index) ? entry.index : position + 1;
    const label = entry.name || `Bot ${index}`;
    const row = document.createElement("div");
    row.className = "row leaderboard-row";
    row.innerHTML = `
      <span>#${rank} ${label}${entry.active ? " · live" : ""}</span>
      <span>${entry.score} (${entry.record})${entry.active_detail ? ` · ${entry.active_detail}` : ""}</span>
    `;
    if (!entry.name) {
      row.addEventListener("click", () => openViewerForBot(index));
    }
    leaderboardEl.appendChild(row);
  }
}

function renderRecentResults(items) {
  recentResultsEl.innerHTML = "";
  if (items.length === 0) {
    recentResultsEl.innerHTML = "<p>No finished games yet.</p>";
    return;
  }
  for (const item of items) {
    const row = document.createElement("div");
    row.className = "row";
    row.innerHTML = `<span>${item.white} vs ${item.black}</span><span>${item.result}</span>`;
    recentResultsEl.appendChild(row);
  }
}

function renderNotation() {
  if (!notationListEl) {
    return;
  }
  const game = getNotationGame();
  notationListEl.innerHTML = "";
  if (!game || !Array.isArray(game.moves) || game.moves.length === 0) {
    notationListEl.innerHTML = "<li>No moves yet.</li>";
    return;
  }
  for (let i = 0; i < game.moves.length; i += 2) {
    const item = document.createElement("li");
    const white = game.moves[i] || "";
    const black = game.moves[i + 1] || "";
    item.textContent = black ? `${white} ${black}` : white;
    notationListEl.appendChild(item);
  }
}

function getNotationGame() {
  if (!currentState) {
    return null;
  }
  const activeGames = currentState.active_games || [];
  if (watchMode) {
    return getBestActiveWatchTarget().game;
  }
  if (selectedViewerGameId) {
    return activeGames.find((item) => item.id === selectedViewerGameId) || null;
  }
  if (selectedViewerBotIndex) {
    return activeGames.find((item) => {
      const { whiteBotIndex, blackBotIndex } = getGameBotIndexes(item);
      return whiteBotIndex === selectedViewerBotIndex || blackBotIndex === selectedViewerBotIndex;
    }) || null;
  }
  return activeGames[0] || null;
}

function openViewer(game) {
  watchMode = false;
  renderWatchButton();
  selectedViewerGameId = game.id;
  selectedViewerBotIndex = null;
  renderViewer();
  viewerEl.classList.remove("hidden");
}

function openViewerForBot(botIndex) {
  watchMode = false;
  renderWatchButton();
  selectedViewerBotIndex = botIndex;
  selectedViewerGameId = null;
  renderViewer();
  viewerEl.classList.remove("hidden");
}

function renderWatchButton() {
  if (!watchBestEl) {
    return;
  }
  watchBestEl.textContent = watchMode ? "Stop Watching" : "Watch Best";
}

function getLeaderboardEntry(botIndex) {
  return (currentState?.leaderboard || []).find((entry) => entry.index === botIndex) || null;
}

function inferBotIndex(value, fallbackLabel = "") {
  if (Number.isFinite(value)) {
    return value;
  }
  if (typeof value === "string" && /^\d+$/.test(value.trim())) {
    return Number(value.trim());
  }
  const match = String(fallbackLabel).match(/\bbot\s+(\d+)\b/i);
  return match ? Number(match[1]) : null;
}

function getGameBotIndexes(game) {
  return {
    whiteBotIndex: inferBotIndex(game.white_bot_index, game.white),
    blackBotIndex: inferBotIndex(game.black_bot_index, game.black),
  };
}

function getBotScore(botIndex) {
  const entry = getLeaderboardEntry(botIndex);
  return entry ? entry.score : null;
}

function formatPlayerLabel(name, botIndex) {
  if (!botIndex) {
    return name;
  }
  const score = getBotScore(botIndex);
  return score === null ? name : `${name} (${score})`;
}

function getBestActiveWatchTarget() {
  const games = currentState?.active_games || [];
  let bestGame = null;
  let bestBotIndex = null;
  let bestScore = -Infinity;
  for (const game of games) {
    const { whiteBotIndex, blackBotIndex } = getGameBotIndexes(game);
    for (const botIndex of [whiteBotIndex, blackBotIndex]) {
      if (!botIndex) {
        continue;
      }
      const score = getBotScore(botIndex);
      const numericScore = Number.isFinite(score) ? score : -Infinity;
      if (bestGame === null || numericScore > bestScore) {
        bestGame = game;
        bestBotIndex = botIndex;
        bestScore = numericScore;
      }
    }
  }
  return { game: bestGame, botIndex: bestBotIndex };
}

function startWatchMode() {
  watchMode = true;
  selectedViewerGameId = null;
  selectedViewerBotIndex = null;
  viewerEl.classList.remove("hidden");
  render();
}

function stopWatchMode() {
  watchMode = false;
  renderWatchButton();
}

function flashViewerResult(resultText) {
  if (!viewerResultFlashEl || !resultText) {
    return;
  }
  if (viewerFlashTimer !== null) {
    window.clearTimeout(viewerFlashTimer);
  }
  viewerResultFlashEl.textContent = resultText;
  viewerResultFlashEl.classList.remove("hidden", "show");
  void viewerResultFlashEl.offsetWidth;
  viewerResultFlashEl.classList.add("show");
  viewerFlashTimer = window.setTimeout(() => {
    viewerResultFlashEl.classList.remove("show");
    viewerResultFlashEl.classList.add("hidden");
    viewerFlashTimer = null;
  }, 200);
}

function renderViewer() {
  if (!currentState) {
    return;
  }
  if (watchMode) {
    const target = getBestActiveWatchTarget();
    selectedViewerGameId = target.game ? target.game.id : null;
    selectedViewerBotIndex = target.botIndex;
  }
  if ((!selectedViewerGameId && !selectedViewerBotIndex) || !currentState) {
    if (watchMode) {
      viewerTitleEl.textContent = "Watch Best";
      viewerWhiteLabelEl.textContent = "White";
      viewerBlackLabelEl.textContent = "Black";
      viewerSubtitleEl.textContent = "No active bot game is available right now.";
      renderEvalBars(0, 0);
    }
    return;
  }
  let game = null;
  if (selectedViewerBotIndex) {
    game = (currentState.active_games || []).find(
      (item) => {
        const { whiteBotIndex, blackBotIndex } = getGameBotIndexes(item);
        return whiteBotIndex === selectedViewerBotIndex || blackBotIndex === selectedViewerBotIndex;
      }
    );
    viewerTitleEl.textContent = `Bot ${selectedViewerBotIndex}`;
    if (!game) {
      viewerWhiteLabelEl.textContent = "White";
      viewerBlackLabelEl.textContent = "Black";
      viewerSubtitleEl.textContent = watchMode
        ? "Waiting for the next highest-rated active bot game."
        : `Bot ${selectedViewerBotIndex} has no active game in the current batch.`;
      renderEvalBars(0, 0);
      return;
    }
  } else {
    game = (currentState.active_games || []).find((item) => item.id === selectedViewerGameId);
  }
  if (!game) {
    viewerWhiteLabelEl.textContent = "White";
    viewerBlackLabelEl.textContent = "Black";
    viewerSubtitleEl.textContent = watchMode
      ? "Waiting for the next highest-rated active bot game."
      : "This game is no longer active.";
    renderEvalBars(0, 0);
    return;
  }
  viewerBoardEl.orientation = "white";
  viewerBoardEl.draggablePieces = false;
  viewerBoardEl.moveSpeed = 35;
  viewerBoardEl.snapSpeed = 10;
  setBoardPosition(viewerBoardEl, game.fen, false);
  const { whiteBotIndex, blackBotIndex } = getGameBotIndexes(game);
  const whiteLabel = formatPlayerLabel(game.white, whiteBotIndex);
  const blackLabel = formatPlayerLabel(game.black, blackBotIndex);
  viewerTitleEl.textContent = watchMode ? "Watch Best" : "Game";
  viewerWhiteLabelEl.textContent = whiteLabel;
  viewerBlackLabelEl.textContent = blackLabel;
  viewerSubtitleEl.textContent = `${game.source} · plies ${game.plies} · ${game.finished ? game.result : "live"}`;
  renderEvalBars(game.eval_white, game.stockfish_eval_white);
  if (game.finished && game.id !== lastViewerFinishedGameId) {
    flashViewerResult(game.result || "game over");
    lastViewerFinishedGameId = game.id;
  } else if (!game.finished) {
    lastViewerFinishedGameId = null;
  }
}

function renderEvalBars(engineEvalWhite, stockfishEvalWhite) {
  renderSingleEvalBar(
    viewerEvalEl,
    viewerEvalFillEl,
    viewerEvalMarkerEl,
    engineEvalWhite,
    "Search engine",
    true
  );
  renderSingleEvalBar(
    viewerStockfishEvalEl,
    viewerStockfishEvalFillEl,
    viewerStockfishEvalMarkerEl,
    stockfishEvalWhite,
    "Stockfish",
    currentState?.mode === "engine_match"
  );
}

function renderSingleEvalBar(containerEl, fillEl, markerEl, evalWhite, label, visible) {
  if (!containerEl || !fillEl || !markerEl) {
    return;
  }
  containerEl.style.display = visible ? "block" : "none";
  const normalized = Number.isFinite(evalWhite) ? Math.max(-1, Math.min(1, Number(evalWhite))) : 0;
  const whiteShare = (normalized + 1) / 2;
  fillEl.style.transform = `scaleY(${whiteShare})`;
  markerEl.style.top = `${(1 - whiteShare) * 100}%`;
  containerEl.title = `${label} white eval ${normalized.toFixed(2)}`;
}

function setBoardPosition(board, fen, animated) {
  if (!board) {
    return;
  }
  if (typeof board.setPosition === "function") {
    board.setPosition(fen, animated);
    return;
  }
  if (typeof board.setposition === "function") {
    board.setposition(fen, animated);
    return;
  }
  board.position = fen;
}

closeViewerEl.addEventListener("click", () => {
  stopWatchMode();
  selectedViewerGameId = null;
  selectedViewerBotIndex = null;
  lastViewerFinishedGameId = null;
  viewerEl.classList.add("hidden");
});

viewerEl.addEventListener("click", (event) => {
  if (event.target === viewerEl) {
    stopWatchMode();
    selectedViewerGameId = null;
    selectedViewerBotIndex = null;
    lastViewerFinishedGameId = null;
    viewerEl.classList.add("hidden");
  }
});

watchBestEl.addEventListener("click", () => {
  if (watchMode) {
    stopWatchMode();
    selectedViewerGameId = null;
    selectedViewerBotIndex = null;
    lastViewerFinishedGameId = null;
    viewerEl.classList.add("hidden");
    return;
  }
  startWatchMode();
});

async function poll() {
  if (pollInFlight) {
    return;
  }
  pollInFlight = true;
  try {
    applyState(await requestState());
  } catch (error) {
    statusEl.textContent = error.message;
  } finally {
    pollInFlight = false;
  }
}

function connectStream() {
  if (stream) {
    stream.close();
  }
  stream = new EventSource("/api/stream");
  stream.onmessage = (event) => {
    try {
      applyState(JSON.parse(event.data));
    } catch (error) {
      statusEl.textContent = error.message;
    }
  };
  stream.onerror = async () => {
    if (stream) {
      stream.close();
      stream = null;
    }
    await poll();
    setTimeout(connectStream, 250);
  };
}

await customElements.whenDefined("chess-board");
await poll();
connectStream();
