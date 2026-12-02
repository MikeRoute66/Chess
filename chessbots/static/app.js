const pagesApi = document.documentElement.hasAttribute("data-pages")
  ? await import("./pages-api.js")
  : null;
const boardEl = document.getElementById("board");
const boardFrameEl = document.getElementById("board-frame");
const moveHintLayerEl = document.getElementById("move-hint-layer");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const turnEl = document.getElementById("turn");
const fenEl = document.getElementById("fen");
const moveListEl = document.getElementById("move-list");
const enginePathEl = document.getElementById("engine-path");
const difficultyEl = document.getElementById("difficulty");
const engineNodeLimitEl = document.getElementById("engine-node-limit");
const opponentKindEl = document.getElementById("opponent-kind");
const stockgptModelEl = document.getElementById("stockgpt-model");
const stockgptModelRowEl = document.getElementById("stockgpt-model-row");
const colorLabelEl = document.getElementById("color-label");
const timeControlEl = document.getElementById("time-control");
const colorEl = document.getElementById("color");
const newGameEl = document.getElementById("new-game");
const promotionModalEl = document.getElementById("promotion-modal");
const promotionButtonsEl = document.getElementById("promotion-buttons");
const whiteClockEl = document.getElementById("white-clock");
const blackClockEl = document.getElementById("black-clock");
const replayPrevEl = document.getElementById("replay-prev");
const replayNextEl = document.getElementById("replay-next");
const replayInfoEl = document.getElementById("replay-info");
const reviewEvalEl = document.getElementById("review-eval");
const reviewEvalScoreEl = document.getElementById("review-eval-score");
const engineRowEl = document.getElementById("engine-row");
const difficultyRowEl = document.getElementById("difficulty-row");
const engineNodeRowEl = document.getElementById("engine-node-row");
const stockgptCopyPanelEl = document.getElementById("stockgpt-copy-panel");
const stockgptCopyMoveEl = document.getElementById("stockgpt-copy-move");
const stockgptCopyButtonEl = document.getElementById("stockgpt-copy-button");

const state = {
  data: null,
  pendingPromotionMoves: [],
  promotionLanded: false,
  replayIndex: null,
  selectedSquare: null,
  movePending: false,
  draggingPiece: false,
  suppressBoardClick: false,
  positionEpoch: 0,
  renderedPlacement: null,
  reviewEval: { gameId: null, key: null, timer: null, scores: new Map() },
};
const query = new URLSearchParams(window.location.search);
const MOVE_ANIMATION_MS = 180;

const GLYPHS = {
  q: "♕",
  r: "♖",
  b: "♗",
  n: "♘",
};

async function request(path, options = {}) {
  if (pagesApi) return pagesApi.request(path, options);
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const payload = await response.json();
  if (!response.ok) {
    throw new Error(payload.error || "Request failed");
  }
  return payload;
}

async function loadState() {
  state.data = await request("/api/state");
  syncControls();
  render();
  if (pagesApi) {
    await boardEl.updateComplete;
    boardEl.removeAttribute("aria-hidden");
    document.getElementById("standard-opening")?.setAttribute("hidden", "");
    document.querySelector(".startup-progress")?.setAttribute("hidden", "");
    newGameEl.disabled = false;
  }
}

function syncControls() {
  if (pagesApi) {
    pagesApi.syncControls(state.data);
    return;
  }
  syncSelect(enginePathEl, state.data.engines || [], state.data.engine_path);
  syncPresetSelect(
    difficultyEl,
    state.data.difficulty_presets || [],
    state.data.difficulty_preset
  );
  syncPresetSelect(
    timeControlEl,
    state.data.time_controls || [],
    state.data.time_control_preset
  );
  const chatgptOption = opponentKindEl.querySelector('option[value="chatgpt"]');
  if (chatgptOption) {
    chatgptOption.disabled = !state.data.bridge_modes?.enabled;
  }
  const stockgptOption = opponentKindEl.querySelector('option[value="stockgpt"]');
  if (stockgptOption) {
    stockgptOption.disabled = !state.data.bridge_modes?.stock_enabled;
  }
  const localOption = opponentKindEl.querySelector('option[value="local-llama"]');
  if (localOption) {
    localOption.disabled = !state.data.bridge_modes?.local_llama_enabled;
  }
  const maniaOption = opponentKindEl.querySelector('option[value="ai-mania"]');
  if (maniaOption) {
    maniaOption.disabled = !state.data.bridge_modes?.mania_enabled;
  }
  const requestedOpponent = query.get("opponent");
  const canUseRequestedChatgpt = requestedOpponent === "chatgpt" && state.data.bridge_modes?.enabled;
  const canUseRequestedStockgpt = requestedOpponent === "stockgpt" && state.data.bridge_modes?.stock_enabled;
  const canUseRequestedMania = requestedOpponent === "ai-mania" && state.data.bridge_modes?.mania_enabled;
  opponentKindEl.value = canUseRequestedChatgpt
    ? "chatgpt"
    : canUseRequestedStockgpt
      ? "stockgpt"
      : canUseRequestedMania
        ? "ai-mania"
        : state.data.opponent_kind;
  const models = state.data.stockgpt_models || [];
  syncPresetSelect(
    stockgptModelEl,
    [...(models.length ? models : [{ key: "", label: "Choose a model" }]),
      { key: "clipboard", label: "ChatGPT (clipboard)" }],
    state.data.stockgpt_model || models[0]?.key
  );
  colorEl.value = state.data.human_color;
  engineNodeLimitEl.value = state.data.engine_node_limit ? String(state.data.engine_node_limit) : "";
  toggleOpponentControls();
}

function render(animateBoard = true) {
  syncReplayState();
  renderBoard(animateBoard);
  syncSelectedSquare();
  renderMeta();
  renderReviewEvaluation();
  renderMoves();
  renderStockGptCopyPanel();
  renderMoveHints();
  pagesApi?.render();
}

function currentReplayFen() {
  const history = state.data?.board?.history_fens || [];
  if (state.replayIndex === null || state.replayIndex === undefined) {
    return state.data?.board?.fen || "";
  }
  return history[state.replayIndex] || state.data?.board?.fen || "";
}

function syncReplayState() {
  const history = state.data?.board?.history_fens || [];
  if (!state.data?.result || history.length === 0) {
    state.replayIndex = null;
    return;
  }
  if (state.replayIndex !== null) {
    state.replayIndex = Math.max(0, Math.min(state.replayIndex, history.length - 1));
  }
}

function renderReviewEvaluation() {
  const review = state.reviewEval;
  const history = state.data?.board?.history_fens || [];
  const visible = Boolean(state.data?.result && history.length > 1);
  reviewEvalEl.hidden = !visible;
  if (!visible) {
    clearTimeout(review.timer);
    review.key = null;
    return;
  }

  const gameId = state.data.game_id;
  const index = state.replayIndex ?? history.length - 1;
  const key = `${gameId}:${index}`;
  reviewEvalEl.dataset.orientation = state.data.human_color;
  if (review.key === key) {
    return;
  }
  clearTimeout(review.timer);
  if (review.gameId !== gameId) {
    review.gameId = gameId;
    review.scores.clear();
  }
  review.key = key;
  if (review.scores.has(index)) {
    showReviewEvaluation(review.scores.get(index));
    return;
  }
  showReviewEvaluation({ unavailable: "Stockfish is evaluating this position." });
  review.timer = setTimeout(async () => {
    try {
      const score = await request(`/api/review-eval?game_id=${gameId}&index=${index}`);
      if (review.gameId === gameId) {
        review.scores.set(index, score);
      }
      if (review.key === key) {
        showReviewEvaluation(score);
      }
    } catch (error) {
      if (review.key === key) {
        showReviewEvaluation({ unavailable: error.message });
      }
    }
  }, 100);
}

function showReviewEvaluation(score) {
  let whiteShare = 50;
  let leader = "white";
  let text;
  let description;
  if (score.unavailable) {
    leader = "none";
    text = "?";
    description = score.unavailable;
  } else if (score.result) {
    whiteShare = { "1-0": 100, "0-1": 0 }[score.result] ?? 50;
    leader = whiteShare === 0 ? "black" : "white";
    text = whiteShare === 50 ? "?" : "1";
    description = `Game result: ${score.result}`;
  } else if (score.mate !== null) {
    whiteShare = score.mate > 0 ? 100 : 0;
    leader = score.mate > 0 ? "white" : "black";
    text = `M${Math.abs(score.mate)}`;
    description = `${leader === "white" ? "White" : "Black"} mates in ${Math.abs(score.mate)}`;
  } else {
    const pawns = score.centipawns / 100;
    whiteShare = 50 + 50 * Math.tanh(pawns / 4);
    leader = pawns < 0 ? "black" : "white";
    const magnitude = Math.abs(pawns).toFixed(Math.abs(pawns) >= 10 ? 0 : 1);
    text = pawns < 0 ? `?${magnitude}` : magnitude;
    description = pawns === 0
      ? "Stockfish evaluation: equal"
      : `Stockfish evaluation: ${magnitude} for ${leader}`;
  }
  reviewEvalEl.style.setProperty("--white-share", `${whiteShare}%`);
  reviewEvalEl.dataset.leader = leader;
  reviewEvalEl.setAttribute("aria-label", description);
  reviewEvalEl.title = description;
  reviewEvalScoreEl.textContent = text;
}

function syncSelect(element, items, selected) {
  element.innerHTML = "";
  items.forEach((item) => {
    const option = document.createElement("option");
    option.value = item;
    option.textContent = item;
    if (item === selected) {
      option.selected = true;
    }
    element.appendChild(option);
  });
}

function syncPresetSelect(element, items, selected) {
  element.innerHTML = "";
  items.forEach((item) => {
    const option = document.createElement("option");
    option.value = item.key;
    option.textContent = item.label;
    if (item.key === selected) {
      option.selected = true;
    }
    element.appendChild(option);
  });
}

function renderBoard(animate = true) {
  boardEl.orientation = state.data.human_color;
  boardEl.draggablePieces = true;
  boardEl.moveSpeed = 180;
  boardEl.snapSpeed = 40;
  boardEl.snapbackSpeed = 80;
  const fen = currentReplayFen();
  const placement = fen.split(" ")[0];
  if (placement === state.renderedPlacement) return;
  const animated = animate && state.renderedPlacement !== null
    && (state.movePending || !["chatgpt", "stockgpt", "ai-mania"].includes(state.data?.opponent_kind));
  setBoardPosition(boardEl, fen, animated);
  state.renderedPlacement = placement;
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

function renderMeta() {
  const displayedFen = currentReplayFen();
  const fenParts = displayedFen.split(" ");
  const displayedTurn = fenParts[1] === "b" ? "black" : "white";
  const history = state.data.board.history_fens || [];
  statusEl.textContent = state.data.status;
  if (resultEl) resultEl.textContent = state.data.result || "Game in progress.";
  if (turnEl) turnEl.textContent = `Turn: ${displayedTurn}`;
  fenEl.textContent = `FEN: ${displayedFen}`;
  if (!state.data.result || history.length < 2) {
    replayInfoEl.textContent = "Live";
    replayPrevEl.disabled = true;
    replayNextEl.disabled = true;
  } else {
    const liveIndex = history.length - 1;
    const shownIndex = state.replayIndex === null ? liveIndex : state.replayIndex;
    replayInfoEl.textContent = `${shownIndex + 1}/${history.length}${state.replayIndex === null ? " Final" : ""}`;
    replayPrevEl.disabled = shownIndex <= 0;
    replayNextEl.disabled = state.replayIndex === null;
  }
  if (pagesApi) {
    replayInfoEl.parentElement.hidden = !state.data.result || history.length < 2;
    return;
  }
  if (state.data.clocks?.enabled === false) {
    whiteClockEl.textContent = "--:--";
    blackClockEl.textContent = "--:--";
  } else {
    whiteClockEl.textContent = formatClock(state.data.clocks.white_seconds);
    blackClockEl.textContent = formatClock(state.data.clocks.black_seconds);
  }
}

function renderMoves() {
  moveListEl.innerHTML = "";
  const moves = state.data.board.moves || [];
  for (let i = 0; i < moves.length; i += 2) {
    const item = document.createElement("li");
    const white = moves[i] || "";
    const black = moves[i + 1] || "";
    item.textContent = black ? `${white} ${black}` : white;
    moveListEl.appendChild(item);
  }
}

function renderStockGptCopyPanel() {
  if (!stockgptCopyPanelEl) return;
  const move = state.data?.last_opponent_move_text || state.data?.last_opponent_move || "";
  const usesClipboard = state.data?.opponent_kind === "ai-mania"
    || (state.data?.opponent_kind === "stockgpt" && state.data.stockgpt_model === "clipboard");
  const shouldShow = usesClipboard && Boolean(move);
  stockgptCopyPanelEl.classList.toggle("hidden", !shouldShow);
  stockgptCopyMoveEl.textContent = move || "-";
  stockgptCopyButtonEl.disabled = !move;
}

function syncSelectedSquare() {
  if (!state.selectedSquare) {
    return;
  }
  const legalMap = state.data?.legal_moves || {};
  if (!legalMap[state.selectedSquare] || state.replayIndex !== null) {
    state.selectedSquare = null;
  }
}

function renderMoveHints() {
  moveHintLayerEl.innerHTML = "";
  const legalMap = state.data?.legal_moves || {};
  const selected = state.selectedSquare;
  if (!selected || !legalMap[selected] || state.replayIndex !== null) {
    return;
  }

  const selectedMarker = document.createElement("div");
  selectedMarker.className = "move-hint-selected";
  positionHintElement(selectedMarker, selected);
  moveHintLayerEl.appendChild(selectedMarker);

  const seenTargets = new Set();
  for (const move of legalMap[selected]) {
    if (seenTargets.has(move.to)) {
      continue;
    }
    seenTargets.add(move.to);
    const dot = document.createElement("div");
    dot.className = "move-hint-dot";
    dot.dataset.square = move.to;
    positionHintElement(dot, move.to);
    moveHintLayerEl.appendChild(dot);
  }
}

function positionHintElement(element, square) {
  const { fileIndex, rankIndex } = squareToBoardIndexes(square);
  const cellSize = 100 / 8;
  element.style.left = `${fileIndex * cellSize}%`;
  element.style.top = `${rankIndex * cellSize}%`;
  element.style.width = `${cellSize}%`;
  element.style.height = `${cellSize}%`;
}

function squareToBoardIndexes(square) {
  const file = square.charCodeAt(0) - "a".charCodeAt(0);
  const rank = Number(square[1]);
  if (state.data?.human_color === "black") {
    return { fileIndex: 7 - file, rankIndex: rank - 1 };
  }
  return { fileIndex: file, rankIndex: 8 - rank };
}

function squareFromPointerEvent(event) {
  const rect = boardFrameEl.getBoundingClientRect();
  const x = event.clientX - rect.left;
  const y = event.clientY - rect.top;
  if (x < 0 || y < 0 || x > rect.width || y > rect.height) {
    return null;
  }
  let fileIndex = Math.min(7, Math.max(0, Math.floor((x / rect.width) * 8)));
  let rankIndex = Math.min(7, Math.max(0, Math.floor((y / rect.height) * 8)));
  if (state.data?.human_color === "black") {
    fileIndex = 7 - fileIndex;
    return `${String.fromCharCode("a".charCodeAt(0) + fileIndex)}${rankIndex + 1}`;
  }
  return `${String.fromCharCode("a".charCodeAt(0) + fileIndex)}${8 - rankIndex}`;
}

function handleBoardSquareClick(square) {
  if (!square || state.replayIndex !== null) {
    return;
  }
  const legalMap = state.data?.legal_moves || {};
  if (state.selectedSquare) {
    if (square === state.selectedSquare) {
      state.selectedSquare = null;
      renderMoveHints();
      return;
    }
    const candidates = (legalMap[state.selectedSquare] || []).filter((move) => move.to === square);
    if (candidates.length === 1) {
      const move = candidates[0].uci;
      state.selectedSquare = null;
      renderMoveHints();
      submitMove(move);
      return;
    }
    if (candidates.length > 1) {
      state.selectedSquare = null;
      renderMoveHints();
      showPromotionChoices(candidates);
      return;
    }
  }
  if (legalMap[square] && legalMap[square].length > 0) {
    state.selectedSquare = square;
  } else {
    state.selectedSquare = null;
  }
  renderMoveHints();
}

function formatClock(totalSeconds) {
  if (!Number.isFinite(totalSeconds)) {
    return "--:--";
  }
  const bounded = Math.max(0, Math.round(totalSeconds));
  const minutes = Math.floor(bounded / 60);
  const seconds = bounded % 60;
  return `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
}

function formatMetric(value, digits = 2) {
  return Number.isFinite(value) ? Number(value).toFixed(digits) : "-";
}

function formatSigned(value, digits = 1) {
  if (!Number.isFinite(value)) {
    return "-";
  }
  const number = Number(value);
  return `${number >= 0 ? "+" : ""}${number.toFixed(digits)}`;
}

function formatInteger(value) {
  return Number.isFinite(value) ? Math.round(Number(value)).toLocaleString() : "-";
}

function toggleOpponentControls() {
  const stockfishMode = opponentKindEl.value === "engine";
  const stockgptMode = opponentKindEl.value === "stockgpt";
  const chatgptMode = ["chatgpt", "local-llama"].includes(opponentKindEl.value);
  const maniaMode = opponentKindEl.value === "ai-mania";
  stockgptModelRowEl.style.display = stockgptMode ? "grid" : "none";
  colorLabelEl.textContent = stockgptMode ? "Model Color" : "Your Color";
  engineRowEl.style.display = stockfishMode || stockgptMode ? "grid" : "none";
  difficultyRowEl.style.display = stockfishMode ? "grid" : "none";
  engineNodeRowEl.style.display = stockfishMode || stockgptMode ? "grid" : "none";
  timeControlEl.closest("label").style.display = pagesApi || stockgptMode || chatgptMode || maniaMode ? "none" : "grid";
  whiteClockEl.closest(".clock-box").style.display = stockgptMode || chatgptMode || maniaMode ? "none" : "block";
  blackClockEl.closest(".clock-box").style.display = stockgptMode || chatgptMode || maniaMode ? "none" : "block";
}

function sleep(ms) {
  return new Promise((resolve) => window.setTimeout(resolve, ms));
}

function cloneData(data) {
  if (typeof structuredClone === "function") {
    return structuredClone(data);
  }
  return JSON.parse(JSON.stringify(data));
}

function optimisticDataForMove(data, uci) {
  const optimisticFen = optimisticFenFromUci(data?.board?.fen || "", uci);
  if (!optimisticFen) {
    return null;
  }
  const nextData = cloneData(data);
  nextData.board.fen = optimisticFen;
  nextData.board.turn = optimisticFen.split(" ")[1] === "b" ? "black" : "white";
  nextData.legal_moves = {};
  nextData.status = "Move submitted...";
  nextData.last_error = null;
  return nextData;
}

function optimisticFenFromUci(fen, uci) {
  const parts = String(fen || "").split(" ");
  if (parts.length < 4 || !/^[a-h][1-8][a-h][1-8][qrbn]?$/i.test(uci)) {
    return null;
  }
  const board = boardFromFenPlacement(parts[0]);
  const from = uci.slice(0, 2).toLowerCase();
  const to = uci.slice(2, 4).toLowerCase();
  const promotion = uci.slice(4, 5).toLowerCase();
  const fromCoord = coordFromSquare(from);
  const toCoord = coordFromSquare(to);
  const piece = board[fromCoord.row][fromCoord.col];
  if (!piece) {
    return null;
  }

  const targetPiece = board[toCoord.row][toCoord.col];
  const isPawn = piece.toLowerCase() === "p";
  const isCapture = Boolean(targetPiece) || (isPawn && fromCoord.col !== toCoord.col);

  board[fromCoord.row][fromCoord.col] = "";
  if (isPawn && !targetPiece && fromCoord.col !== toCoord.col && parts[3] === to) {
    board[fromCoord.row][toCoord.col] = "";
  }
  board[toCoord.row][toCoord.col] = promotion ? promotedPiece(piece, promotion) : piece;

  if (piece.toLowerCase() === "k" && Math.abs(toCoord.col - fromCoord.col) === 2) {
    applyOptimisticCastle(board, piece, fromCoord, toCoord);
  }

  parts[0] = fenPlacementFromBoard(board);
  parts[1] = parts[1] === "w" ? "b" : "w";
  parts[2] = updateCastlingRights(parts[2], piece, from, to);
  parts[3] = optimisticEnPassantSquare(piece, fromCoord, toCoord);
  parts[4] = isPawn || isCapture ? "0" : String((Number(parts[4]) || 0) + 1);
  if (parts[1] === "w") {
    parts[5] = String((Number(parts[5]) || 1) + 1);
  }
  return parts.join(" ");
}

function boardFromFenPlacement(placement) {
  return placement.split("/").map((rank) => {
    const row = [];
    for (const char of rank) {
      if (/\d/.test(char)) {
        for (let i = 0; i < Number(char); i += 1) {
          row.push("");
        }
      } else {
        row.push(char);
      }
    }
    return row;
  });
}

function fenPlacementFromBoard(board) {
  return board
    .map((row) => {
      let text = "";
      let empty = 0;
      for (const piece of row) {
        if (!piece) {
          empty += 1;
          continue;
        }
        if (empty) {
          text += String(empty);
          empty = 0;
        }
        text += piece;
      }
      return text + (empty ? String(empty) : "");
    })
    .join("/");
}

function coordFromSquare(square) {
  return {
    col: square.charCodeAt(0) - "a".charCodeAt(0),
    row: 8 - Number(square[1]),
  };
}

function promotedPiece(piece, promotion) {
  const promoted = promotion || "q";
  return piece === piece.toUpperCase() ? promoted.toUpperCase() : promoted;
}

function applyOptimisticCastle(board, piece, fromCoord, toCoord) {
  const row = fromCoord.row;
  if (toCoord.col === 6) {
    board[row][5] = piece === "K" ? "R" : "r";
    board[row][7] = "";
  } else if (toCoord.col === 2) {
    board[row][3] = piece === "K" ? "R" : "r";
    board[row][0] = "";
  }
}

function updateCastlingRights(rights, piece, from, to) {
  let next = rights === "-" ? "" : rights;
  const remove = (chars) => {
    for (const char of chars) {
      next = next.replace(char, "");
    }
  };
  if (piece === "K") remove("KQ");
  if (piece === "k") remove("kq");
  if (from === "h1" || to === "h1") remove("K");
  if (from === "a1" || to === "a1") remove("Q");
  if (from === "h8" || to === "h8") remove("k");
  if (from === "a8" || to === "a8") remove("q");
  return next || "-";
}

function optimisticEnPassantSquare(piece, fromCoord, toCoord) {
  if (piece.toLowerCase() !== "p" || Math.abs(toCoord.row - fromCoord.row) !== 2) {
    return "-";
  }
  const file = String.fromCharCode("a".charCodeAt(0) + fromCoord.col);
  const rank = 8 - ((fromCoord.row + toCoord.row) / 2);
  return `${file}${rank}`;
}

async function submitMove(uci, dropFinished = null) {
  if (state.movePending) return;
  state.movePending = true;
  state.positionEpoch += 1;
  const previousData = state.data ? cloneData(state.data) : null;
  try {
    if (dropFinished) await dropFinished;
    state.selectedSquare = null;
    const optimisticData = optimisticDataForMove(state.data, uci);
    if (optimisticData) {
      state.data = optimisticData;
      state.replayIndex = null;
      render(!dropFinished);
      if (!dropFinished) await sleep(MOVE_ANIMATION_MS);
    }
    state.data = await request("/api/move", {
      method: "POST",
      body: JSON.stringify({ uci }),
    });
    state.movePending = false;
    state.replayIndex = null;
    render();
  } catch (error) {
    state.movePending = false;
    if (previousData) {
      state.data = previousData;
      render();
    }
    alert(error.message);
  }
}

function showPromotionChoices(moves, landed = false) {
  state.pendingPromotionMoves = moves;
  state.promotionLanded = landed;
  promotionButtonsEl.innerHTML = "";
  moves.forEach((move) => {
    const button = document.createElement("button");
    button.className = "promotion-choice";
    button.textContent = GLYPHS[move.promotion] || move.promotion.toUpperCase();
    button.addEventListener("click", () => {
      promotionModalEl.classList.add("hidden");
      const landed = state.promotionLanded;
      state.promotionLanded = false;
      state.pendingPromotionMoves = [];
      submitMove(move.uci, landed ? Promise.resolve() : null);
    });
    promotionButtonsEl.appendChild(button);
  });
  promotionModalEl.classList.remove("hidden");
}

promotionModalEl.addEventListener("click", (event) => {
  if (event.target === promotionModalEl) {
    promotionModalEl.classList.add("hidden");
    state.pendingPromotionMoves = [];
    if (state.promotionLanded) {
      state.promotionLanded = false;
      state.renderedPlacement = null;
      render(false);
    }
  }
});

newGameEl.addEventListener("click", async () => {
  if (state.movePending || state.draggingPiece || state.pendingPromotionMoves.length) return;
  if (opponentKindEl?.value === "stockgpt" && !stockgptModelEl.value) {
    statusEl.textContent = "Choose a model before starting StockGPT.";
    return;
  }
  state.movePending = true;
  state.positionEpoch += 1;
  try {
    state.data = await request("/api/new-game", {
      method: "POST",
      body: JSON.stringify(pagesApi ? pagesApi.gameOptions() : {
        opponent_kind: opponentKindEl.value,
        stockgpt_model: opponentKindEl.value === "stockgpt" ? stockgptModelEl.value : null,
        engine_path: enginePathEl.value,
        difficulty: difficultyEl.value,
        time_control: timeControlEl.value,
        color: colorEl.value,
        engine_mode: "depth",
        engine_think_time: 1.0,
        search_ply: 3,
        engine_node_limit: engineNodeLimitEl.value ? Number(engineNodeLimitEl.value) : null,
      }),
    });
    state.replayIndex = null;
    render();
  } catch (error) {
    alert(error.message);
  } finally {
    state.movePending = false;
  }
});

opponentKindEl?.addEventListener("change", toggleOpponentControls);

boardEl.addEventListener("click", (event) => {
  if (state.suppressBoardClick || state.movePending || state.pendingPromotionMoves.length) return;
  event.preventDefault();
  const square = squareFromPointerEvent(event);
  handleBoardSquareClick(square);
});

stockgptCopyButtonEl?.addEventListener("click", async () => {
  const move = state.data?.last_opponent_move_text || state.data?.last_opponent_move || "";
  if (!move) {
    return;
  }
  try {
    await navigator.clipboard.writeText(move);
    stockgptCopyButtonEl.textContent = "Copied";
    window.setTimeout(() => {
      stockgptCopyButtonEl.textContent = "Copy";
    }, 900);
  } catch (error) {
    window.prompt("Copy Stockfish move:", move);
  }
});

boardEl.addEventListener("drag-start", (event) => {
  const source = event.detail.source;
  const legalMap = state.data?.legal_moves || {};
  if (boardEl.hasAttribute("aria-hidden") || state.movePending || state.pendingPromotionMoves.length || !legalMap[source]?.length) {
    event.preventDefault();
    return;
  }
  state.suppressBoardClick = false;
  state.draggingPiece = true;
  state.positionEpoch += 1;
});

function waitForDrop(eventName) {
  return new Promise(resolve => {
    const timeout = window.setTimeout(finish, 200);
    function finish() {
      window.clearTimeout(timeout);
      boardEl.removeEventListener(eventName, finish);
      state.draggingPiece = false;
      resolve();
    }
    boardEl.addEventListener(eventName, finish, { once: true });
  });
}

boardEl.addEventListener("drop", (event) => {
  const { source, target, setAction } = event.detail;
  if (source !== target) {
    state.suppressBoardClick = true;
    window.setTimeout(() => { state.suppressBoardClick = false; }, 0);
  }
  const candidates = (state.data?.legal_moves?.[source] || []).filter((move) => move.to === target);
  if (candidates.length === 1 && !state.movePending) {
    // The board component owns the drag animation until it has landed.
    submitMove(candidates[0].uci, waitForDrop("snap-end"));
    return;
  }
  if (candidates.length > 1 && !state.movePending) {
    waitForDrop("snap-end").then(() => showPromotionChoices(candidates, true));
    return;
  }
  setAction("snapback");
  void waitForDrop("snapback-end");
});

let polling = false;
setInterval(async () => {
  if (!state.data || state.movePending || state.draggingPiece || state.pendingPromotionMoves.length || polling) return;
  const epoch = state.positionEpoch;
  polling = true;
  try {
    const nextState = await request("/api/state");
    if (epoch !== state.positionEpoch || state.movePending || state.draggingPiece || state.pendingPromotionMoves.length) return;
    state.data = nextState;
    render();
  } catch (error) {
    if (epoch === state.positionEpoch) statusEl.textContent = error.message;
  } finally {
    polling = false;
  }
}, 250);

await customElements.whenDefined("chess-board");

loadState().catch((error) => {
  document.querySelector(".startup-progress")?.setAttribute("hidden", "");
  statusEl.textContent = error.message;
});

if (!pagesApi && ["chatgpt", "stockgpt", "ai-mania"].includes(query.get("opponent"))) {
  window.addEventListener(
    "load",
    async () => {
      try {
        await customElements.whenDefined("chess-board");
        const requestedOpponent = query.get("opponent");
        if (
          (requestedOpponent === "chatgpt" && !state.data?.bridge_modes?.enabled) ||
          (requestedOpponent === "stockgpt" && !state.data?.bridge_modes?.stock_enabled) ||
          (requestedOpponent === "ai-mania" && !state.data?.bridge_modes?.mania_enabled)
        ) {
          return;
        }
        if (state.data?.opponent_kind === requestedOpponent) {
          return;
        }
        state.data = await request("/api/new-game", {
          method: "POST",
          body: JSON.stringify({
            opponent_kind: requestedOpponent,
            color: colorEl.value || "white",
            time_control: timeControlEl.value || "short",
            difficulty: difficultyEl.value || "club",
            engine_mode: "depth",
            engine_think_time: 1.0,
            search_ply: 3,
            engine_node_limit: null,
          }),
        });
        syncControls();
        render();
      } catch (error) {
        statusEl.textContent = error.message;
      }
    },
    { once: true }
  );
}
replayPrevEl.addEventListener("click", () => {
  const history = state.data?.board?.history_fens || [];
  if (!state.data?.result || history.length < 2) {
    return;
  }
  const currentIndex = state.replayIndex === null ? history.length - 1 : state.replayIndex;
  state.replayIndex = Math.max(0, currentIndex - 1);
  render();
});

replayNextEl.addEventListener("click", () => {
  const history = state.data?.board?.history_fens || [];
  if (state.replayIndex === null || history.length < 2) {
    return;
  }
  const nextIndex = state.replayIndex + 1;
  state.replayIndex = nextIndex >= history.length - 1 ? null : nextIndex;
  render();
});
