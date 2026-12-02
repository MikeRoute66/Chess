import { renderPiece as renderWikipediaPiece } from "./local-pieces.js";

const boardPanelEl = document.querySelector(".board-panel");
const boardsEl = document.getElementById("boards");
const viewportEl = document.getElementById("world-viewport");
const statusEl = document.getElementById("status");
const resultEl = document.getElementById("result");
const turnEl = document.getElementById("turn");
const positionEl = document.getElementById("position");
const arcadeScoreEl = document.getElementById("arcade-score");
const fullscreenScoreEl = document.getElementById("fullscreen-score");
const hydroWhiteTimerEl = document.getElementById("hydro-white-timer");
const hydroBlackTimerEl = document.getElementById("hydro-black-timer");
const moveListEl = document.getElementById("move-list");
const capturedBlackEl = document.getElementById("captured-black");
const reserveBudgetEl = document.getElementById("reserve-budget");
const newGameEl = document.getElementById("new-game");
const resetGameEl = document.getElementById("reset-game");
const undoMoveEl = document.getElementById("undo-move");
const zoomInEl = document.getElementById("zoom-in");
const zoomOutEl = document.getElementById("zoom-out");
const zoomReadoutEl = document.getElementById("zoom-readout");
const whiteControlEl = document.getElementById("white-control");
const blackControlEl = document.getElementById("black-control");
const searchModeEl = document.getElementById("search-mode");
const searchDepthEl = document.getElementById("search-depth");
const engineTimeLimitEl = document.getElementById("engine-time-limit");
const depthFieldEl = document.getElementById("depth-field");
const timeFieldEl = document.getElementById("time-field");

const BOARD_SIZE = 8;
const BASE_SQUARE_PX = 52;
const MIN_ZOOM = 0.05;
const FIT_PADDING_PX = 28;
const DROP_COSTS = { P: 1, N: 3, B: 3, R: 5, Q: 9 };

const state = {
  data: null,
  selected: null,
  selectedDrop: null,
  zoom: 1,
  centered: false,
  fitMode: false,
  suppressClick: false,
  autoplaying: false,
  hydroStopwatch: {
    color: null,
    startedAt: 0,
    intervalId: null,
  },
  drag: {
    active: false,
    startX: 0,
    startY: 0,
    scrollLeft: 0,
    scrollTop: 0,
    moved: false,
  },
};

const browserRules = document.documentElement.hasAttribute("data-pages")
  ? import("./rules-client.js").then(module => module.callRules)
  : null;

async function request(path, options = {}) {
  if (browserRules) {
    const action = path.slice("/api/".length);
    const body = options.body ? JSON.parse(options.body) : {};
    return (await browserRules)(`civ:${action}`, action === "move" ? body.uci : body);
  }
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
  const opening = document.getElementById("alexandria-opening");
  if (opening) {
    newGameEl.disabled = true;
    resetGameEl.disabled = true;
    state.data = JSON.parse(opening.textContent);
    render();
  }
  const response = browserRules && document.documentElement.hasAttribute("data-hydrochess")
    ? await (await browserRules)("civ:init-hydro", {})
    : await request("/api/state");
  state.data = response;
  document.querySelector(".startup-progress")?.setAttribute("hidden", "");
  newGameEl.disabled = false;
  resetGameEl.disabled = false;
  syncControlsFromState();
  render();
  await maybeAutoplay();
}

function render() {
  if (state.fitMode) {
    state.zoom = fittedZoomForBoards();
  }
  renderBoards();
  renderCapturedBlack();
  renderMeta();
  renderMoves();
  renderZoom();
  updateFieldVisibility();
  if (state.fitMode) {
    centerViewport();
  }
}

function renderBoards() {
  boardsEl.innerHTML = "";
  const boards = state.data?.board?.boards || [];
  if (boards.length === 0) {
    boardsEl.style.width = "100%";
    boardsEl.style.height = "100%";
    return;
  }

  const boardXs = boards.map((board) => board.squares[0]?.board_x ?? 0);
  const boardYs = boards.map((board) => board.squares[0]?.board_y ?? 0);
  const minBoardX = Math.min(...boardXs);
  const maxBoardX = Math.max(...boardXs);
  const minBoardY = Math.min(...boardYs);
  const maxBoardY = Math.max(...boardYs);
  const squarePx = BASE_SQUARE_PX * state.zoom;
  const boardPx = BOARD_SIZE * squarePx;
  const contentWidth = (maxBoardX - minBoardX + 1) * boardPx;
  const contentHeight = (maxBoardY - minBoardY + 1) * boardPx;
  const viewportWidth = viewportEl.clientWidth;
  const viewportHeight = viewportEl.clientHeight;
  const worldWidth = Math.max(contentWidth, viewportWidth);
  const worldHeight = Math.max(contentHeight, viewportHeight);
  const offsetX = Math.max((worldWidth - contentWidth) / 2, 0);
  const offsetY = Math.max((worldHeight - contentHeight) / 2, 0);

  boardsEl.style.width = `${worldWidth}px`;
  boardsEl.style.height = `${worldHeight}px`;

  boards
    .slice()
    .sort((a, b) => {
      const ay = a.squares[0]?.board_y ?? 0;
      const by = b.squares[0]?.board_y ?? 0;
      const ax = a.squares[0]?.board_x ?? 0;
      const bx = b.squares[0]?.board_x ?? 0;
      return by - ay || ax - bx;
    })
    .forEach((board) => {
      const boardX = board.squares[0]?.board_x ?? 0;
      const boardY = board.squares[0]?.board_y ?? 0;
      const left = offsetX + (boardX - minBoardX) * boardPx;
      const top = offsetY + (maxBoardY - boardY) * boardPx;

      const zone = document.createElement("section");
      zone.className = "board-zone";
      zone.dataset.boardKey = board.key;
      zone.style.left = `${left}px`;
      zone.style.top = `${top}px`;
      zone.style.width = `${boardPx}px`;

      const grid = document.createElement("div");
      grid.className = "board-grid";
      grid.style.width = `${boardPx}px`;
      grid.style.height = `${boardPx}px`;
      board.squares.forEach((square) => {
        const button = document.createElement("button");
        button.type = "button";
        button.className = `square ${square.dark ? "dark" : "light"}`;
        button.style.width = `${squarePx}px`;
        button.style.height = `${squarePx}px`;
        if (state.selected === square.name) {
          button.classList.add("selected");
        }
        if (state.selectedDrop && isLegalDropTarget(square.name)) {
          button.classList.add("legal");
        }
        if (isLegalTarget(square.name)) {
          button.classList.add("legal");
        }
        button.dataset.square = square.name;
        const pieceMarkup = square.piece
          ? `<span class="piece-host" data-piece="${square.piece}"></span>`
          : "";
        button.innerHTML = pieceMarkup;
        const pieceHost = button.querySelector(".piece-host");
        if (pieceHost) {
          renderWikipediaPiece(pieceCode(square.piece), pieceHost);
        }
        button.addEventListener("click", () => handleSquareClick(square.name));
        grid.appendChild(button);
      });
      zone.appendChild(grid);
      boardsEl.appendChild(zone);
    });

  if (!state.centered) {
    centerViewport();
    state.centered = true;
  }
}

function renderMeta() {
  const scoreText = `Score: ${state.data?.arcade_score ?? 0}`;
  const timers = state.data?.hydro_turn_timers || {};
  statusEl.textContent = state.data?.status || "Ready";
  arcadeScoreEl.textContent = scoreText;
  fullscreenScoreEl.textContent = scoreText;
  if (state.hydroStopwatch.color !== "white") {
    hydroWhiteTimerEl.textContent = formatHydroTimer(timers.white);
  }
  if (state.hydroStopwatch.color !== "black") {
    hydroBlackTimerEl.textContent = formatHydroTimer(timers.black);
  }
  resultEl.textContent = state.data?.result || "Game in progress.";
  turnEl.textContent = `Turn: ${state.data?.turn || "-"}`;
  positionEl.textContent = `Position: ${state.data?.board?.position || "-"}`;
  undoMoveEl.disabled = state.data?.can_undo !== true;
}

function formatHydroTimer(seconds) {
  if (typeof seconds !== "number" || !Number.isFinite(seconds)) {
    return "--";
  }
  return `${seconds.toFixed(2)} s`;
}

function timerElementForColor(color) {
  return color === "white" ? hydroWhiteTimerEl : hydroBlackTimerEl;
}

function startHydroStopwatch(color) {
  stopHydroStopwatch();
  state.hydroStopwatch.color = color;
  state.hydroStopwatch.startedAt = performance.now();
  const timerEl = timerElementForColor(color);
  timerEl.classList.add("running");
  timerEl.textContent = "0.00 s";
  state.hydroStopwatch.intervalId = window.setInterval(() => {
    const elapsedSeconds = (performance.now() - state.hydroStopwatch.startedAt) / 1000;
    timerEl.textContent = formatHydroTimer(elapsedSeconds);
  }, 10);
}

function stopHydroStopwatch() {
  let elapsedSeconds = null;
  if (state.hydroStopwatch.startedAt > 0) {
    elapsedSeconds = (performance.now() - state.hydroStopwatch.startedAt) / 1000;
  }
  if (state.hydroStopwatch.intervalId !== null) {
    window.clearInterval(state.hydroStopwatch.intervalId);
  }
  if (state.hydroStopwatch.color) {
    timerElementForColor(state.hydroStopwatch.color).classList.remove("running");
  }
  state.hydroStopwatch.color = null;
  state.hydroStopwatch.startedAt = 0;
  state.hydroStopwatch.intervalId = null;
  return elapsedSeconds;
}

function renderCapturedBlack() {
  capturedBlackEl.innerHTML = "";
  const reserveBudget = state.data?.reserve_budget ?? 0;
  reserveBudgetEl.textContent = `Budget: ${reserveBudget}`;
  const pieces = ["Q", "R", "B", "N", "P"];
  let hasAny = false;

  pieces.forEach((piece) => {
    const cost = DROP_COSTS[piece];
    if (reserveBudget < cost) {
      return;
    }
    hasAny = true;
    const stack = document.createElement("button");
    stack.type = "button";
    stack.className = "capture-stack";
    if (state.selectedDrop === piece) {
      stack.classList.add("selected");
    }
    const canDrop = state.data?.turn === "white" && state.data?.awaiting_human === true;
    stack.disabled = !canDrop;
    stack.innerHTML = `
      <span class="capture-piece"></span>
      <span class="capture-count">${cost}</span>
    `;
    const pieceHost = stack.querySelector(".capture-piece");
    renderWikipediaPiece(pieceCode(piece.toLowerCase()), pieceHost);
    stack.addEventListener("click", () => handleDropSelection(piece));
    capturedBlackEl.appendChild(stack);
  });

  if (!hasAny) {
    capturedBlackEl.innerHTML = '<p class="muted captures-empty">No piece is affordable yet.</p>';
  }
}

function renderMoves() {
  moveListEl.innerHTML = "";
  const moves = state.data?.moves || [];
  moves.forEach((move) => {
    const item = document.createElement("li");
    item.textContent = move;
    moveListEl.appendChild(item);
  });
}

function renderZoom() {
  zoomReadoutEl.textContent = `${Math.round(state.zoom * 100)}%`;
}

function syncControlsFromState() {
  const config = state.data?.config;
  if (!config) {
    return;
  }
  whiteControlEl.value = config.white_control;
  blackControlEl.value = config.black_control;
  searchModeEl.value = config.search_mode;
  searchDepthEl.value = String(config.search_depth);
  engineTimeLimitEl.value = String(Math.round((config.engine_time_limit ?? 0.001) * 1000));
  updateFieldVisibility();
}

function currentConfigPayload() {
  return {
    white_control: whiteControlEl.value,
    black_control: blackControlEl.value,
    search_mode: searchModeEl.value,
    search_depth: Number.parseInt(searchDepthEl.value || "2", 10),
    engine_time_limit: Number.parseFloat(engineTimeLimitEl.value || "1") / 1000,
  };
}

function updateFieldVisibility() {
  const isDepth = searchModeEl.value === "depth";
  depthFieldEl.hidden = !isDepth;
  timeFieldEl.hidden = isDepth;
}

function legalTargetsFrom(squareName) {
  return state.data?.legal_moves?.[squareName] || [];
}

function isLegalTarget(squareName) {
  if (!state.selected) {
    return false;
  }
  return legalTargetsFrom(state.selected).some((move) => move.to === squareName);
}

function isLegalDropTarget(squareName) {
  if (!state.selectedDrop) {
    return false;
  }
  return legalTargetsFrom(`drop:${state.selectedDrop}`).some((move) => move.to === squareName);
}

function handleDropSelection(piece) {
  if (state.data?.awaiting_human !== true || state.data?.turn !== "white") {
    return;
  }
  state.selected = null;
  state.selectedDrop = state.selectedDrop === piece ? null : piece;
  render();
}

function findSquareData(squareName) {
  for (const board of state.data?.board?.boards || []) {
    const square = board.squares.find((entry) => entry.name === squareName);
    if (square) {
      return square;
    }
  }
  return null;
}

function optimisticTurnAfterHumanMove() {
  return state.data?.turn === "white" ? "black" : "white";
}

function applyOptimisticMove(uci, { fromSquare = null, toSquare, dropPiece = null } = {}) {
  if (!state.data) {
    return;
  }
  let movingPiece = dropPiece;
  if (fromSquare) {
    const fromData = findSquareData(fromSquare);
    if (!fromData) {
      return;
    }
    movingPiece = fromData.piece;
    fromData.piece = null;
  }
  const toData = findSquareData(toSquare);
  if (!toData || !movingPiece) {
    return;
  }
  toData.piece = movingPiece;
  state.data.moves = [...(state.data.moves || []), optimisticNotation(uci, movingPiece, fromSquare, toSquare, dropPiece)];
  state.data.turn = optimisticTurnAfterHumanMove();
  state.data.awaiting_human = false;
  state.data.result = null;
  state.data.status = "Applying move...";
}

function optimisticNotation(uci, piece, fromSquare, toSquare, dropPiece) {
  if (dropPiece) {
    return `${dropPiece}@${toSquare}`;
  }
  return `${piece.toUpperCase()}${fromSquare}-${toSquare}`;
}

async function maybeAutoplay() {
  if (state.autoplaying || !state.data || state.data.result || state.data.awaiting_human) {
    return;
  }
  const engineColor = state.data.turn;
  const isHydroTurn = state.data.engine_control === "hydro";
  state.autoplaying = true;
  statusEl.textContent = `Engine thinking: ${state.data.engine_control}`;
  if (isHydroTurn) {
    startHydroStopwatch(engineColor);
  }
  try {
    state.data = await request("/api/engine-turn", {
      method: "POST",
      body: JSON.stringify({}),
    });
    if (isHydroTurn) {
      const elapsedSeconds = stopHydroStopwatch();
      if (typeof elapsedSeconds === "number" && Number.isFinite(elapsedSeconds)) {
        state.data.hydro_turn_timers = state.data.hydro_turn_timers || {};
        const serverSeconds = state.data.hydro_turn_timers[engineColor];
        state.data.hydro_turn_timers[engineColor] = Math.max(
          elapsedSeconds,
          typeof serverSeconds === "number" && Number.isFinite(serverSeconds) ? serverSeconds : 0,
        );
      }
    }
    syncControlsFromState();
    render();
  } catch (error) {
    if (isHydroTurn) {
      stopHydroStopwatch();
    }
    statusEl.textContent = error.message;
    return;
  } finally {
    state.autoplaying = false;
  }
  if (!state.data?.result && state.data?.awaiting_human !== true) {
    window.setTimeout(() => {
      maybeAutoplay().catch((error) => {
        statusEl.textContent = error.message;
      });
    }, 0);
  }
}

async function handleSquareClick(squareName) {
  if (state.suppressClick) {
    state.suppressClick = false;
    return;
  }
  if (state.data?.awaiting_human !== true) {
    return;
  }
  if (state.selectedDrop) {
    const chosenDrop = legalTargetsFrom(`drop:${state.selectedDrop}`).find((move) => move.to === squareName);
    if (chosenDrop) {
      const dropPiece = state.selectedDrop;
      applyOptimisticMove(chosenDrop.uci, { toSquare: squareName, dropPiece });
      state.selected = null;
      state.selectedDrop = null;
      render();
      try {
        state.data = await request("/api/move", {
          method: "POST",
          body: JSON.stringify({ uci: chosenDrop.uci }),
        });
        render();
        await maybeAutoplay();
      } catch (error) {
        state.data = await request("/api/state");
        render();
        alert(error.message);
      }
      return;
    }
    state.selectedDrop = null;
    render();
    return;
  }
  if (state.selected === squareName) {
    state.selected = null;
    renderBoards();
    return;
  }
  const selectedTargets = state.selected ? legalTargetsFrom(state.selected) : [];
  const chosenMove = selectedTargets.find((move) => move.to === squareName);
  if (chosenMove) {
    const fromSquare = state.selected;
    applyOptimisticMove(chosenMove.uci, { fromSquare, toSquare: squareName });
    state.selected = null;
    state.selectedDrop = null;
    render();
    try {
      state.data = await request("/api/move", {
        method: "POST",
        body: JSON.stringify({ uci: chosenMove.uci }),
      });
      render();
      await maybeAutoplay();
    } catch (error) {
      state.data = await request("/api/state");
      render();
      alert(error.message);
    }
    return;
  }

  if (legalTargetsFrom(squareName).length > 0) {
    state.selected = squareName;
    state.selectedDrop = null;
    renderBoards();
    return;
  }

  state.selected = null;
  state.selectedDrop = null;
  renderBoards();
}

function centerViewport() {
  viewportEl.scrollLeft = Math.max(0, (boardsEl.offsetWidth - viewportEl.clientWidth) / 2);
  viewportEl.scrollTop = Math.max(0, (boardsEl.offsetHeight - viewportEl.clientHeight) / 2);
}

function fittedZoomForBoards() {
  const boards = state.data?.board?.boards || [];
  if (boards.length === 0) {
    return 1;
  }

  const boardXs = boards.map((board) => board.squares[0]?.board_x ?? 0);
  const boardYs = boards.map((board) => board.squares[0]?.board_y ?? 0);
  const minBoardX = Math.min(...boardXs);
  const maxBoardX = Math.max(...boardXs);
  const minBoardY = Math.min(...boardYs);
  const maxBoardY = Math.max(...boardYs);
  const widthPx = (maxBoardX - minBoardX + 1) * BOARD_SIZE * BASE_SQUARE_PX;
  const heightPx = (maxBoardY - minBoardY + 1) * BOARD_SIZE * BASE_SQUARE_PX;
  const availableWidth = Math.max(viewportEl.clientWidth - FIT_PADDING_PX * 2, BASE_SQUARE_PX);
  const availableHeight = Math.max(viewportEl.clientHeight - FIT_PADDING_PX * 2, BASE_SQUARE_PX);
  const fittedZoom = Math.min(availableWidth / widthPx, availableHeight / heightPx);
  return Math.max(MIN_ZOOM, fittedZoom);
}

function enableFitMode() {
  state.fitMode = true;
  render();
}

async function enterFullscreenFitMode() {
  state.fitMode = true;
  if (document.fullscreenElement !== boardPanelEl) {
    await boardPanelEl.requestFullscreen();
  }
  render();
}

function pieceCode(piece) {
  return `${piece === piece.toUpperCase() ? "w" : "b"}${piece.toUpperCase()}`;
}

function applyZoom(nextZoom, clientX = null, clientY = null) {
  if (!(nextZoom > MIN_ZOOM)) {
    return;
  }
  state.fitMode = false;
  const prevZoom = state.zoom;
  const anchorX = clientX === null ? viewportEl.clientWidth / 2 : clientX - viewportEl.getBoundingClientRect().left;
  const anchorY = clientY === null ? viewportEl.clientHeight / 2 : clientY - viewportEl.getBoundingClientRect().top;
  const worldX = (viewportEl.scrollLeft + anchorX) / prevZoom;
  const worldY = (viewportEl.scrollTop + anchorY) / prevZoom;

  state.zoom = nextZoom;
  renderBoards();

  viewportEl.scrollLeft = worldX * state.zoom - anchorX;
  viewportEl.scrollTop = worldY * state.zoom - anchorY;
  renderZoom();
}

function startDrag(event) {
  if (event.button !== 0 || state.selected) {
    return;
  }
  state.drag.active = true;
  state.drag.moved = false;
  state.drag.startX = event.clientX;
  state.drag.startY = event.clientY;
  state.drag.scrollLeft = viewportEl.scrollLeft;
  state.drag.scrollTop = viewportEl.scrollTop;
  viewportEl.classList.add("dragging");
}

function moveDrag(event) {
  if (!state.drag.active) {
    return;
  }
  const dx = event.clientX - state.drag.startX;
  const dy = event.clientY - state.drag.startY;
  if (!state.drag.moved && Math.hypot(dx, dy) > 4) {
    state.drag.moved = true;
    state.suppressClick = true;
    state.fitMode = false;
  }
  viewportEl.scrollLeft = state.drag.scrollLeft - dx;
  viewportEl.scrollTop = state.drag.scrollTop - dy;
}

function endDrag() {
  state.drag.active = false;
  state.drag.moved = false;
  viewportEl.classList.remove("dragging");
}

zoomInEl.addEventListener("click", () => applyZoom(state.zoom * 1.2));
zoomOutEl.addEventListener("click", () => applyZoom(state.zoom / 1.2));
searchModeEl.addEventListener("change", updateFieldVisibility);

viewportEl.addEventListener("wheel", (event) => {
  event.preventDefault();
  const factor = event.deltaY < 0 ? 1.1 : 1 / 1.1;
  applyZoom(state.zoom * factor, event.clientX, event.clientY);
}, { passive: false });

viewportEl.addEventListener("mousedown", startDrag);
viewportEl.addEventListener("dblclick", () => {
  enterFullscreenFitMode().catch(() => {
    enableFitMode();
  });
});
window.addEventListener("mousemove", moveDrag);
window.addEventListener("mouseup", endDrag);
viewportEl.addEventListener("mouseleave", endDrag);
window.addEventListener("resize", () => {
  if (state.fitMode) {
    render();
  }
});
document.addEventListener("fullscreenchange", () => {
  if (document.fullscreenElement !== boardPanelEl) {
    state.fitMode = false;
  }
  render();
});
window.addEventListener("keydown", (event) => {
  if (event.defaultPrevented || event.repeat || event.ctrlKey || event.metaKey || event.altKey) {
    return;
  }
  const target = event.target;
  if (
    target instanceof HTMLElement
    && (target.tagName === "INPUT" || target.tagName === "TEXTAREA" || target.tagName === "SELECT")
  ) {
    return;
  }
  if (event.key.toLowerCase() !== "f") {
    return;
  }
  event.preventDefault();
  enterFullscreenFitMode().catch(() => {
    enableFitMode();
  });
});

async function startGame() {
  try {
    state.data = await request("/api/new-game", {
      method: "POST",
      body: JSON.stringify(currentConfigPayload()),
    });
    state.selected = null;
    state.selectedDrop = null;
    state.centered = false;
    render();
    await maybeAutoplay();
  } catch (error) {
    alert(error.message);
  }
}

newGameEl.addEventListener("click", startGame);
resetGameEl.addEventListener("click", startGame);

undoMoveEl.addEventListener("click", async () => {
  try {
    state.data = await request("/api/undo", {
      method: "POST",
      body: JSON.stringify({}),
    });
    state.selected = null;
    state.selectedDrop = null;
    render();
  } catch (error) {
    alert(error.message);
  }
});

loadState().catch((error) => {
  document.querySelector(".startup-progress")?.setAttribute("hidden", "");
  statusEl.textContent = error.message;
});
