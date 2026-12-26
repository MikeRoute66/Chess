const PIECE_SYMBOLS = {
  wP: "\u2659\uFE0E",
  wN: "♞",
  wB: "♝",
  wR: "♜",
  wQ: "♛",
  wK: "♚",
  bP: "\u265F\uFE0E",
  bN: "♞",
  bB: "♝",
  bR: "♜",
  bQ: "♛",
  bK: "♚",
};

export function renderPiece(pieceCode, host) {
  const symbol = PIECE_SYMBOLS[pieceCode];
  if (!symbol || !host) {
    return;
  }
  const isWhite = pieceCode.startsWith("w");
  host.innerHTML = `
    <svg viewBox="0 0 100 100" aria-hidden="true" focusable="false">
      <text
        x="50"
        y="77"
        text-anchor="middle"
        font-size="68"
        font-family="'Segoe UI Symbol', Georgia, 'Times New Roman', serif"
        fill="${isWhite ? "#1f4fcf" : "#171717"}"
        stroke="${isWhite ? "#081126" : "#f3efe7"}"
        stroke-width="${isWhite ? "1.5" : "1.0"}"
        fill-opacity="1"
        opacity="1"
        paint-order="stroke"
      >${symbol}</text>
    </svg>
  `;
}
