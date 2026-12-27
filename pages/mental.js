const form = document.querySelector("#mental-form");
const status = document.querySelector("#mental-status");
const input = document.querySelector("#mental-move");
const play = document.querySelector("#mental-play");
const restart = document.querySelector("#mental-restart");
const color = side => side === "w" ? "White" : "Black";

async function start() {
  const { Chess } = await import("./chess-1.4.0.js");
  const game = new Chess();

  function update(lastMove) {
    const finished = game.isGameOver();
    const player = color(game.turn());
    const result = game.isCheckmate() ? `${color(lastMove.color)} wins by checkmate.`
      : finished ? "Draw."
      : `${player} to move${game.isCheck() ? " · Check" : ""}.`;
    status.textContent = lastMove ? `${color(lastMove.color)} played ${lastMove.san}. ${result}` : result;
    input.disabled = finished;
    play.hidden = finished;
    play.disabled = finished;
    restart.hidden = !finished;
  }

  form.addEventListener("submit", event => {
    event.preventDefault();
    if (game.isGameOver()) return;

    const entered = input.value.trim();
    const squares = /^([a-h][1-8])([a-h][1-8])([qrbn])?$/i.exec(entered);
    const move = squares ? {
      from: squares[1].toLowerCase(),
      to: squares[2].toLowerCase(),
      promotion: squares[3]?.toLowerCase(),
    } : entered;

    let lastMove;
    try {
      lastMove = game.move(move);
    } catch {
      status.textContent = `Invalid move. ${color(game.turn())} to move.`;
      input.focus();
      input.select();
      return;
    }

    input.value = "";
    update(lastMove);
    if (input.disabled) restart.focus();
    else input.focus();
  });

  restart.addEventListener("click", () => {
    game.reset();
    update();
    input.focus();
  });

  update();
}

start().catch(() => {
  status.textContent = "Could not load the chess rules. Reload the page to try again.";
});
