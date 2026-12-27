import { Chess } from "./chess-1.4.0.js";

const pairs = [[0, 1], [1, 2], [2, 0]];
const opening = "rnbkqbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
const files = "abcdefgh";
const promotions = {q: "queen", r: "rook", b: "bishop", n: "knight"};
const rotatedRights = {K: "q", Q: "k", k: "Q", q: "K"};

function rotateSquare(square) {
  return files[7 - files.indexOf(square[0])] + (9 - Number(square[1]));
}

function rotateFen(fen) {
  const [pieces, turn, rights, ep, half, full] = fen.split(" ");
  const position = Array.from(pieces, char => char === char.toUpperCase() ?
    char.toLowerCase() : char.toUpperCase()).reverse().join("");
  const mapped = Array.from(rights, right => rotatedRights[right]);
  const castles = [..."KQkq"].filter(right => mapped.includes(right)).join("") || "-";
  return [position, turn === "w" ? "b" : "w", castles, ep === "-" ? ep : rotateSquare(ep), half, full].join(" ");
}

function viewOf(fen, white) {
  const fields = (white ? fen : rotateFen(fen)).split(" ");
  fields[1] = "w";
  if (!fields[3].endsWith("6")) fields[3] = "-";
  return new Chess(fields.join(" "));
}

function notation(move) {
  const target = move.flags.includes("k") ? "h1" : move.flags.includes("q") ? "a1" : move.to;
  return move.from + target + (move.promotion || "");
}

export class LocalThreePlayerGame {
  constructor() {
    this.boards = pairs.map(() => opening);
    this.active = [0, 1, 2];
    this.turn = 0;
    this.revision = 0;
    this.moves = this.legalMoves();
  }

  views() {
    const views = [];
    for (const [index, pair] of pairs.entries()) {
      if (!pair.includes(this.turn) || !pair.every(seat => this.active.includes(seat))) continue;
      const white = pair[0] === this.turn;
      views.push({index, white, board: viewOf(this.boards[index], white)});
    }
    return views;
  }

  legalMoves() {
    if (this.active.length < 2) return {};
    const views = this.views();
    for (const view of views) {
      view.moves = new Map(view.board.moves({verbose: true})
        .filter(move => move.captured !== "k").map(move => [notation(move), move]));
    }
    const legal = {};
    for (const {index, white, moves} of views) {
      const other = views.find(view => view.index !== index);
      const otherInCheck = other?.board.isCheck();
      for (const [uci, move] of moves) {
        const match = other?.board.get(move.from);
        const paired = match?.color === "w" && match.type === move.piece;
        if (paired ? !other.moves.has(uci) : otherInCheck) continue;
        (legal[index] ??= []).push({
          move: uci,
          from: white ? move.from : rotateSquare(move.from),
          to: white ? move.to : rotateSquare(move.to),
          promotion: promotions[move.promotion] || null,
          boards: paired ? [index, other.index] : [index],
        });
      }
    }
    return legal;
  }

  play(seat, index, uci, revision) {
    if (seat !== this.turn || revision !== this.revision || this.active.length < 2) {
      throw new Error("That turn has already changed.");
    }
    const selected = this.moves[index]?.find(move => move.move === uci);
    if (!selected) throw new Error("That move is not legal across both boards.");
    const checkmated = new Set();
    for (const view of this.views()) {
      let fen;
      if (selected.boards.includes(view.index)) {
        const move = view.board.moves({verbose: true}).find(candidate => notation(candidate) === uci);
        view.board.move(move);
        if (view.board.isCheckmate()) {
          checkmated.add(pairs[view.index][view.white ? 1 : 0]);
        }
        fen = view.board.fen();
      } else {
        const [pieces, , rights, , half, full] = view.board.fen().split(" ");
        fen = [pieces, "b", rights, "-", Number(half) + 1, full].join(" ");
      }
      this.boards[view.index] = view.white ? fen : rotateFen(fen);
    }
    this.active = this.active.filter(seat => !checkmated.has(seat));
    this.revision++;
    this.advance();
    while (this.active.length > 1 && !Object.keys(this.moves).length) {
      this.active = this.active.filter(seat => seat !== this.turn);
      this.advance();
    }
    return this.snapshot();
  }

  advance() {
    do {
      this.turn = (this.turn + 1) % 3;
    } while (!this.active.includes(this.turn));
    this.moves = this.legalMoves();
  }

  snapshot() {
    return {
      boards: [...this.boards], active: [...this.active], turn: this.turn,
      revision: this.revision, moves: this.moves,
      winner: this.active.length === 1 ? this.active[0] : null,
    };
  }
}
