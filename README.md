# ChessBots

An evolutionary chess experiment built on `python-chess` and `numpy`.

The project trains a population of small neural networks by having them play:

- against each other
- against a UCI engine such as Stockfish
- against a human through the terminal

The networks are not gradient-trained. Instead, weights mutate across generations,
and the stronger candidates survive tournament play.

## Features

- Fixed-topology neural network with `numpy`
- Board encoder for chess positions
- Move selection using one-ply search over legal moves
- Evolutionary training loop with elitism and mutation
- Support for self-play tournaments
- Optional evaluation against a UCI engine
- Human vs bot terminal play
- Saved population checkpoints

## GitHub Pages

The browser edition opens with two modes, Standard and Alexandria. In Standard,
each color can be Human, AI (enter a model's move), or Engine (browser
Stockfish). Completed games support replay with evaluations. The Pages build
defaults Alexandria's Black side to the modified HydroChess engine, running
in a browser worker. The desktop launcher supports the native HydroChess CLI,
the GGUF models in `C:\llama`, MCP, and training.

Build and preview locally from the project directory:

```powershell
python pages/build.py
python -m http.server 8080 --directory dist
```

Open `http://127.0.0.1:8080`. The build downloads pinned versions of
Stockfish.js and Pyodide. The arena loads its board component from a CDN.

To deploy, push the project source to a GitHub repository, then set
**Settings ? Pages ? Source** to **GitHub Actions**. Run **Deploy ChessBots
to Pages** in the **Actions** tab. The workflow builds and uploads `dist`.
See [GitHub Pages custom workflows](https://docs.github.com/en/pages/getting-started-with-github-pages/using-custom-workflows-with-github-pages).

The basic preview uses the local Python engine in Alexandria. To preview
the HydroChess build, put `wasm-bindgen` 0.2.126 on PATH and run:

```powershell
python pages/build_hydrochess.py --output dist-hydro
python pages/build.py --hydrochess dist-hydro
python -m http.server 8080 --directory dist
```

The HydroChess build applies `pages/hydrochess.patch` to the pinned upstream
revision. To build from your locally modified checkout, pass
`--source vendor/hydrochess` to `pages/build_hydrochess.py`. The deployed
Alexandria page links to the corresponding engine source archive.

## Requirements

- Python 3.11+
- `numpy`
- `python-chess`

## Install

```bash
python3 -m pip install --user -r requirements.txt
```

## Friendly Launcher

```bash
chess
```

This opens a browser launcher with a dropdown for the main interface you want:
play, training dashboard, modern training dashboard, engine-match dashboard, ChatGPT, or StockGPT.

The selected page then exposes its own dropdown controls in the browser.

On Windows, double-click `chess.cmd` or run `.\chess.cmd` from PowerShell.
For a fresh Windows setup, run these commands from the project directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\chess.cmd
```

The launcher uses the project's `.venv` when present and forwards any
arguments to the ChessBots CLI, for example `.\chess.cmd --help`.

## HydroChess on Windows

Alexandria uses `vendor/hydrochess/target/release/chess_civ_cli.exe` on Windows.
If that executable is missing, ChessBots uses Cargo to build it from the vendored
source. Building requires Rust installed through rustup and a linker for your
Windows Rust toolchain. To build manually from the project directory:

```powershell
Push-Location vendor/hydrochess
cargo build --release --bin chess_civ_cli
Pop-Location
```

## Play Against ChatGPT

```bash
chess
```

Choose `ChatGPT` to start the local bridge.

In **StockGPT**, select a **Model** and **Model Color**, then click **Start Game**.
StockGPT lists the GGUF models installed in `C:\llama` and runs both sides of
the match automatically for local models. Select **ChatGPT (clipboard)** for
the manual workflow.

## Play Against Local AI

Open **ChatGPT** from the launcher. In the **Opponent** dropdown, choose
**Local AI (SmolLM2-360M)** and click **Start Game**. ChessBots starts
`C:\llama\llama-server.exe` with `SmolLM2-360M-Instruct-Q4_K_M.gguf` from the
same folder and plays the model's moves automatically. Local AI uses the same
move rules as ChatGPT mode, including how it handles illegal moves.

## Train By Self-Play

```bash
python3 -m chessbots evolve --generations 10 --population 24 --rounds 2
```

This writes checkpoints under `checkpoints/`.
If `checkpoints/latest.pkl` already exists, training resumes from that saved
population by default instead of starting over.

## Train With A Live Dashboard

```bash
python3 -m chessbots train-web \
  --generations 10 \
  --population 24 \
  --rounds 2 \
  --port 8010
```

Then open `http://127.0.0.1:8010/training.html`.

The training page shows the current batch of active games on a grid of tiny
boards and lets you click any one to inspect it full-size.

## Resume And Fresh Runs

- Standard training now resumes automatically from `latest.pkl` in the chosen
  checkpoint directory.
- Use `--fresh` to force a brand-new population.
- Use `--resume-from path/to/checkpoint.pkl` to resume from a specific save.

## Train With A UCI Engine

```bash
python3 -m chessbots evolve \
  --generations 5 \
  --population 16 \
  --engine vendor/stockfish/stockfish \
  --engine-games 4
```

Engine games are mixed into the normal self-play tournament. If the engine path is
missing, engine evaluation is skipped.

## Play Against The Best Saved Bot

```bash
python3 -m chessbots play-human --checkpoint checkpoints/latest.pkl --color white
```

## Play In A Browser

```bash
python3 -m chessbots play-web --checkpoint checkpoints/latest.pkl --color white
```

Then open `http://127.0.0.1:8000`.

Inside the browser UI you can:

- play against the saved bot or Stockfish
- play against ChatGPT with the clipboard bridge or select a model for StockGPT when the page is launched with the bridge enabled
- choose Stockfish difficulty presets
- choose a short, blitz, or rapid time control

The board itself is rendered with the free MIT-licensed `chessboard-element`
web component loaded from the internet, so browser play needs network access.

To enable the ChatGPT bridge directly from the command line:

```bash
python3 -m chessbots play-web --enable-chatgpt-bridge
```

Then choose `ChatGPT` or `StockGPT` in the opponent dropdown.

## Let Human Games Influence The Next Generation

```bash
python3 -m chessbots learn-human \
  --checkpoint checkpoints/latest.pkl \
  --games 4 \
  --color alternate
```

This loads the saved population, has you play a sequence of games against top
candidates, scores those results, breeds a new generation, and saves it back into
the checkpoint directory.

## Run A Bot Against A UCI Engine

```bash
python3 -m chessbots play-engine \
  --checkpoint checkpoints/latest.pkl \
  --engine vendor/stockfish/stockfish \
  --games 4
```

## Notes

- This is an evolutionary baseline, not a strong chess engine.
- Learning quality depends heavily on population size and generations.
- For better play, increase `--population`, `--generations`, and `--search-top-k`.
- Fitness is outcome-first: wins score above draws, and draws score above any loss.
- Losses are still ranked by "quality of loss" using survival length, final material,
  and a penalty for repetition-heavy stalling.
