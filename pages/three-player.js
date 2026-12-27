import { callRules } from "./rules-client.js";
import { connectRoom, readRoomCode, roomCode, roomInvite } from "./three-player-room.js?v=survivor-turn";

const byId = id => document.getElementById(`three-${id}`);
const status = byId("status");
const lobby = byId("lobby");
const session = byId("session");
const boards = byId("boards");
const codeInput = byId("code");
const invite = byId("invite");
const promotion = byId("promotion");
const pairs = [[0, 1], [1, 2], [2, 0]];
const pieceNames = {k: "king", q: "queen", r: "rook", b: "bishop", n: "knight", p: "pawn"};
const files = "abcdefgh";
let match;
const onlineAvailable = typeof window.RTCPeerConnection === "function";
const unavailable = "Online rooms require WebRTC. You can play locally on this device.";

function player(seat) {
  return `Player ${seat + 1}`;
}

function visibleSnapshot(snapshot, seat) {
  return {
    ...snapshot,
    boards: snapshot.boards.map((fen, index) => pairs[index].includes(seat) ? fen : null),
    moves: snapshot.turn === seat ? snapshot.moves : {},
  };
}

function lockLobby(disabled) {
  for (const control of lobby.querySelectorAll("button, input")) {
    if (control !== byId("cancel")) {
      control.disabled = disabled || (!onlineAvailable && control !== byId("local"));
    }
  }
  byId("cancel").hidden = !disabled;
}

function close(message) {
  match = null;
  if (promotion.open) promotion.close();
  boards.replaceChildren();
  boards.hidden = true;
  boards.style.removeProperty("display");
  session.hidden = true;
  lobby.hidden = false;
  lockLobby(false);
  status.textContent = message;
}

function showSession(room) {
  lobby.hidden = true;
  session.hidden = false;
  invite.hidden = room.local;
  byId("copy").hidden = room.local || room.seat === undefined;
  invite.value = room.code || "";
  byId("seat").textContent = room.local ? "Local game"
    : room.seat === undefined ? "Joining room" : `You are ${player(room.seat)}`;
}

function render() {
  const room = match;
  if (!room?.snapshot) return;
  const game = room.snapshot;
  const seat = room.local ? game.turn : room.seat;
  const waiting = !room.local && room.count < game.active.length;
  const canMove = !waiting && !room.pending && game.winner == null && seat === game.turn;
  const eliminated = [0, 1, 2].filter(index => !game.active.includes(index)).map(player);
  status.textContent = game.winner != null ? `${player(game.winner)} wins`
    : waiting ? `Waiting for players (${room.count}/${game.active.length})`
    : `${player(game.turn)} to move${eliminated.length ? ` · ${eliminated.join(", ")} eliminated` : ""}`;

  boards.replaceChildren();
  boards.hidden = false;
  boards.style.display = "grid";
  boards.style.gridTemplateColumns = "repeat(2, minmax(0, 1fr))";
  for (const [index, pair] of pairs.entries()) {
    const fen = game.boards[index];
    if (!pair.includes(seat) || !fen) continue;
    const [white, black] = pair;
    const section = document.createElement("section");
    section.className = "three-board-card card";
    const heading = document.createElement("h2");
    heading.textContent = `${player(white)} vs ${player(black)}`;
    const grid = document.createElement("table");
    const body = grid.createTBody();
    grid.style.cssText = "width:100%;table-layout:fixed;border-spacing:0";
    grid.className = "three-grid";
    grid.setAttribute("aria-label", heading.textContent);
    const position = fen.split(" ")[0].replaceAll("/", "").replace(/[1-8]/g, size => ".".repeat(Number(size)));
    const flipped = seat === black;
    const legal = canMove ? game.moves[index] || [] : [];
    const selected = room.selected?.board === index ? room.selected.square : null;
    let rank;
    for (let offset = 0; offset < 64; offset++) {
      if (offset % 8 === 0) rank = body.insertRow();
      const cell = rank.insertCell();
      cell.style.cssText = "width:12.5%;padding:0";
      const physical = flipped ? 63 - offset : offset;
      const row = Math.floor(physical / 8);
      const column = physical % 8;
      const square = files[column] + (8 - row);
      const piece = position[physical];
      const whitePiece = piece !== "." && piece === piece.toUpperCase();
      const button = document.createElement("button");
      button.type = "button";
      // Keep square geometry even if a browser cached the older site styles.
      button.style.cssText = "position:relative;display:block;width:100%;aspect-ratio:1;padding:0;border:0";
      button.style.background = (row + column) % 2 ? "var(--board-dark, #a57149)" : "var(--board-light, #f0d8b5)";
      button.className = (row + column) % 2 ? "three-square dark" : "three-square light";
      const target = legal.some(move => move.from === selected && move.to === square);
      const source = legal.some(move => move.from === square);
      button.disabled = !source && !target;
      button.classList.toggle("selected", square === selected);
      button.classList.toggle("target", target);
      button.setAttribute("aria-label", piece === "." ? square :
        `${square}, ${player(whitePiece ? white : black)} ${pieceNames[piece.toLowerCase()]}`);
      if (piece !== ".") {
        const id = (whitePiece ? "w" : "b") + piece.toUpperCase();
        button.innerHTML = `<svg style="position:absolute;inset:0;width:100%;height:100%" viewBox="0 0 45 45" aria-hidden="true"><use href="#opening-${id}"/></svg>`;
      }
      button.addEventListener("click", () => select(index, square, legal));
      cell.append(button);
    }
    section.append(heading, grid);
    boards.append(section);
  }
}

function select(board, square, legal) {
  const room = match;
  if (!room || room.pending || promotion.open) return;
  const selected = room.selected;
  if (selected?.board === board && selected.square === square) {
    room.selected = null;
    render();
    return;
  }
  const choices = selected?.board === board
    ? legal.filter(move => move.from === selected.square && move.to === square)
    : [];
  if (choices.length === 1) {
    void play(board, choices[0]);
    return;
  }
  if (choices.length > 1) {
    promotion.returnValue = "";
    byId("promotion-choices").replaceChildren(...choices.map(choice => {
      const button = document.createElement("button");
      button.value = choice.move;
      button.textContent = choice.promotion;
      return button;
    }));
    promotion.addEventListener("close", () => {
      const chosen = choices.find(move => move.move === promotion.returnValue);
      if (chosen && match === room) void play(board, chosen);
    }, {once: true});
    promotion.showModal();
    return;
  }
  if (legal.some(move => move.from === square)) {
    room.selected = {board, square};
    render();
  }
}

async function apply(room, seat, action) {
  if (match !== room || (!room.local && room.count < room.snapshot.active.length)) {
    throw new Error("Waiting for players.");
  }
  if (!action || !Number.isInteger(action.index) || typeof action.uci !== "string" ||
      action.uci.length > 5 || !Number.isInteger(action.revision)) throw new Error("Invalid move.");
  const snapshot = room.localRules
    ? room.localRules.play(seat, action.index, action.uci, action.revision)
    : await callRules("three:move", {
      seat, index: action.index, uci: action.uci, revision: action.revision,
    });
  if (match !== room) return;
  if (room.local) receive(room, snapshot, 3);
  else room.link.update(snapshot);
}

async function play(index, move) {
  const room = match;
  room.selected = null;
  room.pending = true;
  render();
  const action = {index, uci: move.move, revision: room.snapshot.revision};
  try {
    if (room.local || room.hosting) {
      await apply(room, room.local ? room.snapshot.turn : room.seat, action);
    } else {
      room.link.move(action);
    }
  } catch (error) {
    if (match === room) {
      room.pending = false;
      render();
      status.textContent = error.message;
    }
  }
}

function receive(room, snapshot, count) {
  if (match !== room || !snapshot) return;
  room.snapshot = snapshot;
  room.count = count;
  room.pending = false;
  room.selected = null;
  render();
}

async function open({local = false, hosting = false, code = ""}) {
  if (match) return;
  if (!local && !onlineAvailable) {
    status.textContent = unavailable;
    return;
  }
  const room = {local, hosting, code};
  match = room;
  lockLobby(true);
  status.textContent = local || hosting ? "Preparing boards..." : "Connecting to room...";
  if (!local && !hosting) showSession(room);
  try {
    if (local) {
      const { LocalThreePlayerGame } = await import("./three-player-local.js?v=survivor-turn");
      room.localRules = new LocalThreePlayerGame();
    }
    const snapshot = local ? room.localRules.snapshot()
      : hosting ? await callRules("three:new", null) : null;
    if (match !== room) return;
    if (local) {
      showSession(room);
      receive(room, snapshot, 3);
      return;
    }
    room.link = connectRoom({
      code, hosting, visibleSnapshot,
      onWelcome(seat) {
        room.seat = seat;
        showSession(room);
      },
      onState(snapshot, count) {
        receive(room, snapshot, count);
      },
      onAction(seat, action) {
        return apply(room, seat, action);
      },
      onStatus(message) {
        room.pending = false;
        render();
        status.textContent = message;
      },
      onClose(message) {
        if (match === room) close(message);
      },
    });
    if (hosting) room.link.update(snapshot);
  } catch (error) {
    if (match === room) close(error.message);
  }
}

byId("local").addEventListener("click", () => open({local: true}));
byId("create").addEventListener("click", () => open({hosting: true, code: roomCode()}));
function joinRoom() {
  const code = readRoomCode(codeInput.value);
  if (!code) {
    status.textContent = "Enter the full 10-character room code or paste the invite link.";
    codeInput.focus();
    return;
  }
  codeInput.value = code;
  open({code});
}
byId("join-button").addEventListener("click", joinRoom);
codeInput.addEventListener("keydown", event => {
  if (event.key !== "Enter") return;
  event.preventDefault();
  joinRoom();
});
byId("copy").addEventListener("click", async () => {
  try {
    await navigator.clipboard.writeText(roomInvite(match.code));
    status.textContent = "Invite link copied.";
  } catch {
    invite.select();
    status.textContent = "Copy the selected room code.";
  }
});
byId("cancel").addEventListener("click", () => {
  if (match?.link) match.link.close("Connection canceled.");
  else close("Connection canceled.");
});
byId("leave").addEventListener("click", () => {
  if (match?.link) match.link.close("You left the room.");
  else close(onlineAvailable ? "Create or join a room" : unavailable);
});
function readInvite() {
  const code = readRoomCode();
  if (!code || match) return;
  codeInput.value = code;
  open({code});
}
window.addEventListener("hashchange", readInvite);
lockLobby(false);
status.textContent = onlineAvailable ? "Create or join a room" : unavailable;
readInvite();
