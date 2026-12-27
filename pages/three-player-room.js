const defaultProtocol = "three-player-chess-v1";
const alphabet = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const codePattern = new RegExp(`^[${alphabet}]{10}$`);
const timeoutMs = 25000;

// Set to an HTTPS endpoint returning {iceServers} to enable a TURN relay.
const iceEndpoint = "";

export function readRoomCode(value = location.href) {
  let candidate = value.trim();
  if (candidate.includes("#")) {
    candidate = new URLSearchParams(candidate.slice(candidate.indexOf("#") + 1)).get("room") || "";
  }
  const code = candidate.toUpperCase().replace(/[\s-]/g, "");
  return codePattern.test(code) ? code : "";
}

export function roomCode() {
  return Array.from(crypto.getRandomValues(new Uint8Array(10)), byte => alphabet[byte % 32]).join("");
}

export function roomInvite(code, page = "./three-player.html", version = "survivor-turn") {
  const url = new URL(page, location.href);
  url.searchParams.set("v", version);
  url.hash = new URLSearchParams({room: code});
  return url.href;
}

export function connectRoom({code, hosting, onWelcome, onState, onAction, onStatus, onClose, visibleSnapshot,
  protocol = defaultProtocol, guestSeats = [1, 2],
  validSnapshot = state => Array.isArray(state?.boards) && state.boards.length === 3,
}) {
  let peer, host, closed = false, joined = false, reconnect;
  const guests = new Map();
  const timer = setTimeout(() => close("Connection timed out. Some networks require a TURN relay."), timeoutMs);

  function close(message) {
    if (closed) return;
    closed = true;
    clearTimeout(timer);
    clearTimeout(reconnect);
    peer?.destroy();
    onClose(message);
  }

  function send(link, message) {
    if (link?.open) link.send(message);
  }

  function connectedPlayers(snapshot) {
    return snapshot.active.filter(seat => seat === 0 || guests.has(seat)).length;
  }

  function publish(snapshot) {
    if (!snapshot) return;
    const count = connectedPlayers(snapshot);
    onState(visibleSnapshot(snapshot, 0), count);
    for (const [seat, link] of guests) {
      send(link, {type: "state", snapshot: visibleSnapshot(snapshot, seat), count});
    }
  }

  function acceptGuest(link) {
    let seat;
    const wait = setTimeout(() => link.close(), timeoutMs);
    link.on("open", () => {
      clearTimeout(wait);
      if (closed || link.label !== protocol) return link.close();
      seat = guestSeats.find(index => !guests.has(index));
      if (seat === undefined) {
        send(link, {type: "rejected", message: "Room is full."});
        setTimeout(() => link.close(), 500);
        return;
      }
      guests.set(seat, link);
      send(link, {type: "welcome", seat});
      publish(latest());
    });
    link.on("data", message => {
      if (guests.get(seat) !== link || closed || message?.type !== "action") return;
      if (!snapshot || connectedPlayers(snapshot) < snapshot.active.length) {
        send(link, {type: "error", message: "Waiting for players."});
        return;
      }
      Promise.resolve(onAction(seat, message.action)).catch(error => {
        send(link, {type: "error", message: error.message});
      });
    });
    link.on("error", () => link.close());
    link.on("close", () => {
      clearTimeout(wait);
      if (guests.get(seat) !== link) return;
      guests.delete(seat);
      if (!closed) publish(latest());
    });
  }

  let snapshot;
  const latest = () => snapshot;

  function joinHost() {
    host = peer.connect(`${protocol}-${code}`, {label: protocol, reliable: true});
    host.on("data", message => {
      if (closed) return;
      if (message?.type === "rejected") return close(message.message);
      if (message?.type === "welcome" && !joined && guestSeats.includes(message.seat)) {
        joined = true;
        clearTimeout(timer);
        onWelcome(message.seat);
      }
      if (!joined) return;
      if (message?.type === "state" && validSnapshot(message.snapshot) && Number.isInteger(message.count)) {
        onState(message.snapshot, message.count);
      }
      if (message?.type === "error") onStatus(message.message);
    });
    host.on("error", () => close("Could not connect to the host."));
    host.on("close", () => close("The host disconnected."));
  }

  async function start() {
    const Peer = window.Peer;
    if (!Peer || !window.RTCPeerConnection || !window.isSecureContext) {
      throw new Error("Online rooms require HTTPS or localhost and access to PeerJS.");
    }
    const options = {secure: true, config: {iceServers: [{urls: "stun:stun.l.google.com:19302"}]}};
    if (iceEndpoint) {
      const response = await fetch(iceEndpoint, {signal: AbortSignal.timeout(8000)});
      if (!response.ok) throw new Error("Could not load relay settings.");
      const {iceServers} = await response.json();
      if (!Array.isArray(iceServers) || !iceServers.length) throw new Error("Missing relay settings.");
      options.config.iceServers = iceServers;
    }
    if (closed) return;
    peer = hosting ? new Peer(`${protocol}-${code}`, options) : new Peer(options);
    peer.on("open", () => {
      clearTimeout(reconnect);
      if (closed || joined) return;
      if (!hosting) return joinHost();
      joined = true;
      clearTimeout(timer);
      onWelcome(0);
      publish(latest());
    });
    peer.on("connection", link => {
      if (hosting && !closed) acceptGuest(link);
      else link.close();
    });
    peer.on("error", error => {
      if (!joined || peer.destroyed) {
        close(error.type === "peer-unavailable" ? "Room not found. Check the code and host." : "Room connection failed.");
      }
    });
    peer.on("disconnected", () => {
      if (!joined || closed) return;
      reconnect = setTimeout(() => {
        if (!closed && peer.disconnected && !peer.destroyed) peer.reconnect();
      }, 2000);
    });
  }

  start().catch(error => close(error.message));
  return {
    close,
    update(next) {
      snapshot = next;
      if (hosting && joined && !closed) publish(next);
    },
    move(action) {
      send(host, {type: "action", action});
    },
  };
}
