"""Build the modified HydroChess WebAssembly module and its corresponding source."""

import argparse
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlretrieve
import zipfile

PAGES = Path(__file__).resolve().parent
REVISION = "8b2f305a4ee199e1c25e89ec4ebb92409aab273b"
UPSTREAM = "https://codeload.github.com/Infinite-Chess/hydrochess/tar.gz"


def prepare_source(work: Path) -> Path:
    archive = work / "upstream.tar.gz"
    urlretrieve(f"{UPSTREAM}/{REVISION}", archive)
    with tarfile.open(archive) as tar:
        root = tar.getmembers()[0].name
        tar.extractall(work, filter="data")
    source = work / root
    subprocess.run(["git", "apply", "--whitespace=nowarn", str(PAGES / "hydrochess.patch")], cwd=source, check=True)
    shutil.copyfile(PAGES / "hydrochess.Cargo.lock", source / "Cargo.lock")
    return source


def build(source: Path, output: Path, bindgen: str) -> None:
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    subprocess.run(
        [cargo, "build", "--locked", "--release", "--lib", "--target", "wasm32-unknown-unknown"],
        cwd=source,
        check=True,
    )
    engine = source / "target" / "wasm32-unknown-unknown" / "release" / "hydrochess_wasm.wasm"
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([bindgen, "--target", "web", "--out-dir", str(output), str(engine)], check=True)
    with zipfile.ZipFile(output / "source.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for name in ("Cargo.toml", "Cargo.lock", "build.rs", "rust-toolchain.toml", "LICENSE", "README.md"):
            archive.write(source / name, f"hydrochess/{name}")
        for directory in ("src", ".cargo"):
            for path in (source / directory).rglob("*"):
                if path.is_file():
                    archive.write(path, "hydrochess/" + path.relative_to(source).as_posix())
        archive.write(__file__, "build_hydrochess.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use an existing modified checkout")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bindgen", default="wasm-bindgen", help="Path to wasm-bindgen 0.2.126")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="chessbots-hydro-") as work:
        source = args.source.resolve() if args.source else prepare_source(Path(work))
        build(source, args.output.resolve(), args.bindgen)


if __name__ == "__main__":
    main()
