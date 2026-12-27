import { connectRoom, readRoomCode, roomCode, roomInvite } from "./three-player-room.js?v=mental-rooms";

const byId = name => document.querySelector(`#mental-${name}`);
const form = byId("form");
const status = byId("status");
const input = byId("move");
const play = byId("play");
const restart = byId("restart");
const lobby = byId("room");
const online = byId("online");
const invite = byId("invite");
const copy = byId("copy");
const color = seat => seat === 0 ? "White" : "Black";
const seatOf = side => side === "w" ? 0 : 1;

async function start() {
  const { Chess } = await import("./chess-1.4.0.js");
  const local = new Chess();
  const onlineAvailable = typeof window.RTCPeerConnection === "function" && window.isSecureContext && window.Peer;
  let room;

  function snapshot(game, lastMove) {
    return {
      active: [0, 1],
      turn: seatOf(game.turn()),
      revision: game.moveNumber() * 2 + seatOf(game.turn()),
      lastMove: lastMove?.san ?? null,
      result: game.isCheckmate() ? `${color(seatOf(lastMove.color))} wins by checkmate.`
        : game.isDraw() ? "Draw." : "",
      check: game.isCheck(),
    };
  }

  let localState = snapshot(local);

  function render(message) {
    const state = room ? room.state : localState;
    const waiting = room && room.count !== 2;
    const canMove = state && !waiting && !state.result && (!room || (!room.pending && room.seat === state.turn));
    const prefix = room?.seat !== undefined ? `You play ${color(room.seat)}. ` : "";
    const last = state?.lastMove ? `${color(1 - state.turn)} played ${state.lastMove}. ` : "";
    status.textContent = message || (waiting ? prefix + (room.seat === undefined ? "Connecting…" : "Waiting for a player…")
      : prefix + last + (state.result || `${color(state.turn)} to move${state.check ? " · Check" : ""}.`));
    lobby.hidden = !onlineAvailable || Boolean(room);
    online.hidden = !room;
    invite.hidden = copy.hidden = !room?.hosting;
    input.disabled = play.disabled = !canMove;
    play.hidden = Boolean(state?.result);
    restart.hidden = Boolean(room) || !state?.result;
  }

  function makeMove(game, entered) {
    const squares = /^([a-h][1-8])([a-h][1-8])([qrbn])?$/i.exec(entered);
    const move = squares ? {
      from: squares[1].toLowerCase(),
      to: squares[2].toLowerCase(),
      promotion: squares[3]?.toLowerCase(),
    } : entered;
    try {
      return snapshot(game, game.move(move));
    } catch {
      throw new Error(`Invalid move. ${color(seatOf(game.turn()))} to move.`);
    }
  }

  function apply(current, seat, action) {
    if (room !== current || current.count !== 2 || !current.state || current.state.result ||
        current.state.turn !== seat || action?.revision !== current.state.revision) {
      throw new Error("That turn is no longer available.");
    }
    if (typeof action.move !== "string" || action.move.length > 24) throw new Error("Invalid move.");
    current.link.update(makeMove(current.game, action.move));
  }

  function open(code, hosting) {
    if (room) return;
    if (!onlineAvailable) {
      render("Online rooms need WebRTC. You can still play on this device.");
      return;
    }
    const current = {hosting, count: 0, game: hosting ? new Chess() : null};
    room = current;
    input.value = "";
    invite.value = hosting ? roomInvite(code, "./mental.html", "rooms") : "";
    render();
    current.link = connectRoom({
      code, hosting, protocol: "mental-chess-v1", guestSeats: [1],
      visibleSnapshot: state => state,
      validSnapshot: state => state && [0, 1].includes(state.turn) && Number.isInteger(state.revision),
      onWelcome(seat) {
        current.seat = seat;
        render();
      },
      onState(state, count) {
        current.state = state;
        current.count = count;
        if (current.pending && state.revision !== current.pendingRevision) input.value = "";
        current.pending = false;
        render();
      },
      onAction(seat, action) {
        // The room adapter handles rejected promises and sends the error to the guest.
        return Promise.resolve().then(() => apply(current, seat, action));
      },
      onStatus(message) {
        current.pending = false;
        render(message);
        if (!input.disabled) {
          input.focus();
          input.select();
        }
      },
      onClose(message) {
        if (room !== current) return;
        room = null;
        input.value = "";
        render(message);
      },
    });
    if (hosting) current.link.update(snapshot(current.game));
  }

  form.addEventListener("submit", event => {
    event.preventDefault();
    if (input.disabled) return;
    const entered = input.value.trim();
    try {
      if (!room) {
        localState = makeMove(local, entered);
      } else {
        const action = {move: entered, revision: room.state.revision};
        if (room.hosting) {
          apply(room, room.seat, action);
        } else {
          room.pending = true;
          room.pendingRevision = action.revision;
          room.link.move(action);
          render();
          return;
        }
      }
    } catch (error) {
      render(error.message);
      input.focus();
      input.select();
      return;
    }
    input.value = "";
    render();
    if (!input.disabled) input.focus();
    else if (!restart.hidden) restart.focus();
  });

  restart.addEventListener("click", () => {
    local.reset();
    localState = snapshot(local);
    render();
    input.focus();
  });
  byId("host").addEventListener("click", () => open(roomCode(), true));
  lobby.addEventListener("submit", event => {
    event.preventDefault();
    const code = readRoomCode(byId("code").value);
    if (code) open(code, false);
    else render("Enter a room code or paste an invite link.");
  });
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(invite.value);
    } catch {
      invite.select();
    }
  });
  byId("leave").addEventListener("click", () => room?.link.close("You left the room."));
  render();
  const code = readRoomCode();
  if (code) open(code, false);
}

start().catch(() => {
  status.textContent = "Could not load the chess rules. Reload the page to try again.";
});
