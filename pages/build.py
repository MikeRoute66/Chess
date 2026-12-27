"""Build the standalone browser edition for GitHub Pages."""

import argparse
import json
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen, urlretrieve
import zipfile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "dist"
STOCKFISH_RELEASE = "https://github.com/nmrugg/stockfish.js/releases/download/v19.0.1"
PYODIDE_RELEASE = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full"


def build(hydrochess: Path | None = None) -> None:
    OUTPUT.mkdir(exist_ok=True)
    static = ROOT / "chessbots" / "static"
    for name in ("app.js", "styles.css"):
        shutil.copy2(static / name, OUTPUT / name)
    for name in ("index.html", "mental.html", "mental.js", "mental.css"):
        shutil.copy2(ROOT / "pages" / name, OUTPUT / name)
    peerjs = "https://unpkg.com/peerjs@1.5.5/dist/peerjs.min.js"
    download(peerjs, OUTPUT / "peerjs-1.5.5.min.js")
    download("https://unpkg.com/peerjs@1.5.5/LICENSE", OUTPUT / "peerjs-license.txt")
    chessjs = "https://unpkg.com/chess.js@1.4.0"
    download(f"{chessjs}/dist/esm/chess.js", OUTPUT / "chess-1.4.0.js")
    download(f"{chessjs}/LICENSE", OUTPUT / "chess-js-license.txt")
    for name in ("three-player.js", "three-player-room.js", "three-player-local.js"):
        shutil.copy2(ROOT / "pages" / name, OUTPUT / name)
    definitions, opening = standard_opening()
    three = (ROOT / "pages" / "three-player.html").read_text(encoding="utf-8")
    three_styles = (ROOT / "pages" / "three-player.css").read_text(encoding="utf-8")
    three = three.replace("<!-- three-player-styles -->", f"<style>{three_styles}</style>")
    three = three.replace("<!-- three-player-sprites -->", definitions)
    (OUTPUT / "three-player.html").write_text(three, encoding="utf-8")
    standard = (ROOT / "pages" / "standard.html").read_text(encoding="utf-8")
    (OUTPUT / "standard.html").write_text(
        standard.replace("<!-- standard-opening -->", definitions + opening), encoding="utf-8"
    )
    (OUTPUT / ".nojekyll").touch()
    shutil.copy2(ROOT / "pages" / "pages.css", OUTPUT / "pages.css")

    civ = (static / "chess_civ.html").read_text(encoding="utf-8")
    civ = civ.replace('<html lang="en">', '<html lang="en" data-pages>')
    civ = civ.replace(
        '      <section class="layout">',
        '      <div class="startup-progress" role="progressbar" aria-label="Loading Alexandria rules"></div>\n'
        '      <section class="layout">',
    )
    civ = civ.replace('href="/chess_civ.css"', 'href="./chess_civ.css"')
    civ = civ.replace('src="/chess_civ.js"', 'src="./chess_civ.js"')
    civ = civ.replace('<h1>Alexandria</h1>', '<h1>Alexandria</h1><a class="site-switch" href="./index.html">ChessBots</a>')
    civ = civ.replace('          <p class="eyebrow">Expanding Prototype</p>\n', '')
    civ = civ.replace('          <p class="subtitle">Boards now spawn wherever a piece could theoretically move. Navigate the signed world with scroll, drag, and free zoom.</p>\n', '')
    civ = civ.replace('<h2>Game Setup</h2>', '<h2>Players</h2>')
    civ = civ.replace('              <label>\n                <span>Search Mode</span>', '              <details class="game-details"><summary>Options</summary>\n              <label>\n                <span>Search Mode</span>')
    civ = civ.replace('            </div>\n            <button id="new-game"', '              </details>\n            </div>\n            <button id="new-game"')
    civ = civ.replace('<section class="card">\n            <h2>State</h2>', '<section class="card">')
    civ = civ.replace('<p id="turn">Turn: -</p>\n            <p id="position">Position: -</p>', '<details class="game-details"><summary>Position</summary><p id="turn">Turn: -</p><p id="position">Position: -</p></details>')
    civ = civ.replace('<section class="card">\n            <h2>Moves</h2>\n            <ol id="move-list" class="move-list"></ol>\n          </section>', '<details class="card game-details"><summary>Moves</summary><ol id="move-list" class="move-list"></ol></details>')
    civ = civ.replace('<section class="card">\n            <h2>Notes</h2>', '<details class="card game-details"><summary>How to play</summary>')
    civ = civ.replace('</section>\n        </aside>', '</details>\n        </aside>')
    civ = civ.replace('                  <option value="hydro">HydroChess</option>\n', '')
    if hydrochess is None:
        civ = civ.replace('<option value="local">Local Engine</option>\n                  <option value="hydro" selected>HydroChess</option>', '<option value="local" selected>Local Engine</option>')
        civ = civ.replace('class="turn-timers"', 'class="turn-timers" hidden')
    else:
        civ = civ.replace("data-pages>", "data-pages data-hydrochess>")
        civ = civ.replace(
            '<summary>How to play</summary>',
            '<summary>How to play</summary><p class="muted">Move a piece onto a neighboring board to reveal Black pieces. '
            'HydroChess takes over when Black has a move.</p>',
        )
        civ = civ.replace(
            '<summary>How to play</summary>',
            '<summary>How to play</summary><p><a class="site-switch" href="./hydrochess/source.zip">HydroChess source</a></p>',
        )
        target = OUTPUT / "hydrochess"
        target.mkdir(exist_ok=True)
        for name in ("hydrochess_wasm.js", "hydrochess_wasm_bg.wasm", "source.zip"):
            shutil.copy2(hydrochess / name, target / name)
    # Embed the same initial board the Python worker will create.
    sys.path.insert(0, str(ROOT))
    from chessbots.chess_civ import ChessCivController

    opening = ChessCivController().new_game({"black_control": "hydro" if hydrochess else "local"})
    opening["awaiting_human"] = False
    opening["status"] = "Loading rules..."
    opening["legal_moves"] = {}
    preview = json.dumps(opening, separators=(",", ":")).replace("<", "\\u003c")
    civ = civ.replace("</body>", f'<script id="alexandria-opening" type="application/json">{preview}</script>\n  </body>')
    (OUTPUT / "alexandria.html").write_text(add_styles(civ), encoding="utf-8")
    for name in ("chess_civ.js", "chess_civ.css", "local-pieces.js"):
        shutil.copy2(static / name, OUTPUT / name)

    for name in ("pages-api.js", "rules-client.js", "rules-worker.js"):
        shutil.copy2(ROOT / "pages" / name, OUTPUT / name)
    for name in ("stockfish-19-lite-single.js", "stockfish-19-lite-single.wasm"):
        download(f"{STOCKFISH_RELEASE}/{name}", OUTPUT / name)

    download("https://raw.githubusercontent.com/nmrugg/stockfish.js/v19.0.1/Copying.txt", OUTPUT / "stockfish-license.txt")

    with tempfile.TemporaryDirectory() as temp:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "--quiet", "--target", temp, "chess==1.11.2"],
            check=True,
        )
        with zipfile.ZipFile(OUTPUT / "rules.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in Path(temp, "chess").glob("*.py"):
                archive.write(path, "chess/" + path.name)
            for path in Path(temp).glob("chess-*.dist-info/licenses/*"):
                archive.write(path, "python-chess-license/" + path.name)
            archive.write(ROOT / "chessbots" / "chatgpt_mcp.py", "chatgpt_rules.py")
            for name in ("__init__.py", "chess_civ.py", "hydrochess_bridge.py", "three_player.py"):
                archive.write(ROOT / "chessbots" / name, "chessbots/" + name)

    pyodide = OUTPUT / "pyodide"
    pyodide.mkdir(exist_ok=True)
    for name in ("pyodide.js", "pyodide.asm.js", "pyodide.asm.wasm", "pyodide-lock.json", "python_stdlib.zip"):
        download(f"{PYODIDE_RELEASE}/{name}", pyodide / name)


def standard_opening() -> tuple[str, str]:
    sprite_module = "https://unpkg.com/chessboard-element@1.2.0/lib/wikipedia-pieces-svg.js"
    with urlopen(sprite_module, timeout=30) as response:
        source = response.read().decode("utf-8")
    sprites = dict(re.findall(r"([wb][KQRBNP]): svg `([^`]+)`", source))
    if len(sprites) != 12:
        raise ValueError("Could not find all twelve Standard chessboard sprites.")
    symbols = "".join(
        f'<symbol id="opening-{name}" viewBox="0 0 45 45">{graphic}</symbol>'
        for name, graphic in sprites.items()
    )
    ranks = ("rnbqkbnr", "pppppppp", "........", "........", "........", "........", "PPPPPPPP", "RNBQKBNR")
    squares = []
    for row, rank in enumerate(ranks):
        for col, piece in enumerate(rank):
            shade = "dark" if (row + col) % 2 else "light"
            content = ""
            if piece != ".":
                name = ("w" if piece.isupper() else "b") + piece.upper()
                content = f'<svg class="opening-piece" viewBox="0 0 45 45"><use href="#opening-{name}"/></svg>'
            if col == 0:
                content += f'<span class="opening-rank">{8 - row}</span>'
            if row == 7:
                content += f'<span class="opening-file">{"abcdefgh"[col]}</span>'
            squares.append(f'<div class="{shade}">{content}</div>')
    definitions = f'<svg class="opening-definitions" width="0" height="0" aria-hidden="true"><defs>{symbols}</defs></svg>'
    return definitions, '<div id="standard-opening" class="standard-opening" aria-hidden="true">' + "".join(squares) + "</div>"


def add_styles(html: str) -> str:
    return html.replace("  </head>", '    <link rel="stylesheet" href="./pages.css">\n  </head>')


def download(url: str, target: Path) -> None:
    temporary = target.with_suffix(target.suffix + ".download")
    urlretrieve(url, temporary)
    temporary.replace(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hydrochess", type=Path, help="Directory produced by pages/build_hydrochess.py")
    build(parser.parse_args().hydrochess)
