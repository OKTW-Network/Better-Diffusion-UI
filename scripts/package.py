"""Build Windows x64 and Linux x86_64 portable release packages for Better Diffusion UI.

Usage:
    uv run --no-project scripts/package.py [--target windows-x64|linux-x64]

Each package bundles the latest official uv release for its platform (SHA-256 verified).
"""

import argparse
import hashlib
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tomllib
import urllib.request
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_FILES = (".python-version", "pyproject.toml", "uv.lock", "install_torch.py")
TARGETS = ("windows-x64", "linux-x64")
LAUNCHER_FILES = {
    "windows-x64": ("setup.bat", "start.bat", "start-lan.bat"),
    "linux-x64": ("setup.sh", "start.sh", "start-lan.sh"),
}
LICENSE_FILES = ("LICENSE", "THIRD_PARTY_NOTICES.md")
GEIST_LICENSE = Path("frontend/node_modules/@fontsource-variable/geist/LICENSE")
UV_RELEASES = "https://github.com/astral-sh/uv/releases"
# target -> (release asset, path of the uv binary inside it, bundled file name)
UV_ASSETS = {
    "windows-x64": ("uv-x86_64-pc-windows-msvc.zip", "uv.exe", "uv.exe"),
    "linux-x64": ("uv-x86_64-unknown-linux-gnu.tar.gz", "uv-x86_64-unknown-linux-gnu/uv", "uv"),
}

def read_version(pyproject_path: Path) -> str:
    """Read [project].version from pyproject.toml."""
    with pyproject_path.open("rb") as f:
        data = tomllib.load(f)
    version = data.get("project", {}).get("version")
    if not isinstance(version, str) or not version.strip():
        raise ValueError(f"Missing [project].version in {pyproject_path}")
    return version.strip()


def latest_uv_version() -> str:
    """Resolve the latest uv release tag from GitHub's /releases/latest redirect."""
    with urllib.request.urlopen(urllib.request.Request(f"{UV_RELEASES}/latest", method="HEAD")) as r:
        version = r.geturl().rstrip("/").rsplit("/", 1)[1]
    if not re.fullmatch(r"\d+(\.\d+)+", version):
        raise ValueError(f"Unexpected uv release redirect: {r.geturl()}")
    return version


def download_uv(version: str, target: str, bin_dir: Path, cache_dir: Path) -> None:
    """Extract target's official uv binary into bin_dir, reusing cache_dir/<version>/ when its SHA-256 matches."""
    asset, member, name = UV_ASSETS[target]
    url = f"{UV_RELEASES}/download/{version}/{asset}"
    with urllib.request.urlopen(url + ".sha256") as r:
        expected = r.read().decode().split()[0]
    cached = cache_dir / version / asset
    data = cached.read_bytes() if cached.is_file() else b""
    if hashlib.sha256(data).hexdigest() == expected:
        print(f"> cached {cached}", flush=True)
    else:
        print(f"> download {url}", flush=True)
        with urllib.request.urlopen(url) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {url}")
        cached.parent.mkdir(parents=True, exist_ok=True)
        tmp = cached.with_name(cached.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, cached)
        for old in cache_dir.iterdir():
            if old.name != version:
                shutil.rmtree(old)
    if asset.endswith(".zip"):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            content = zf.read(member)
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tf:
            f = tf.extractfile(member)
            if f is None:
                raise ValueError(f"{member} is not a file in {url}")
            content = f.read()
    (bin_dir / name).write_bytes(content)


def build_frontend(frontend_dir: Path) -> None:
    """Run `pnpm build` inside frontend_dir."""
    pnpm = shutil.which("pnpm") or shutil.which("pnpm.cmd")
    if not pnpm:
        raise FileNotFoundError("Could not find 'pnpm' on PATH to build the frontend.")

    cmd = [pnpm, "build"]
    if sys.platform == "win32" and Path(pnpm).suffix.lower() in {".cmd", ".bat"}:
        comspec = os.environ.get("ComSpec", "cmd.exe")
        cmd = [comspec, "/c", pnpm, "build"]

    print(f"> {' '.join(cmd)} (cwd={frontend_dir})", flush=True)
    subprocess.run(cmd, cwd=frontend_dir, check=True)


def write_text(path: Path, content: str, newline: str) -> None:
    """Write UTF-8 text without BOM, normalizing every line ending to newline."""
    with path.open("w", encoding="utf-8", newline=newline) as f:
        f.write(content.replace("\r\n", "\n").replace("\r", "\n"))


def _create_tar_gz(stage_dir: Path, tar_path: Path) -> None:
    """Create a .tar.gz containing stage_dir; modes are set explicitly since Windows has no exec bits."""

    def normalize(info: tarfile.TarInfo) -> tarfile.TarInfo:
        executable = info.isdir() or info.name.endswith((".sh", "/bin/uv"))
        info.mode = 0o755 if executable else 0o644
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        return info

    tmp_tar = tar_path.with_name(tar_path.name + ".tmp")
    with tarfile.open(tmp_tar, "w:gz", compresslevel=6) as tf:
        tf.add(stage_dir, arcname=stage_dir.name, filter=normalize)
    os.replace(tmp_tar, tar_path)


def _create_zip(stage_dir: Path, zip_path: Path) -> None:
    """Create a ZIP archive containing stage_dir under its directory name."""
    tmp_zip = zip_path.with_suffix(".zip.tmp")
    if tmp_zip.exists():
        tmp_zip.unlink()
    if zip_path.exists():
        zip_path.unlink()

    base_parent = stage_dir.parent
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(stage_dir.rglob("*")):
            if path.is_file():
                zf.write(path, arcname=path.relative_to(base_parent).as_posix())
    os.replace(tmp_zip, zip_path)


def package_release(
    repo_root: Path = REPO_ROOT,
    output_dir: Path = REPO_ROOT / "build",
    targets: tuple[str, ...] = TARGETS,
) -> list[tuple[Path, Path]]:
    """Assemble each target's portable release directory and archive; returns (stage_dir, archive) pairs."""
    backend_dir = repo_root / "backend"
    frontend_dir = repo_root / "frontend"

    version = read_version(backend_dir / "pyproject.toml")
    uv_version = latest_uv_version()
    print(f"Bundling uv {uv_version}", flush=True)
    build_frontend(frontend_dir)

    frontend_dist = frontend_dir / "dist"
    if not (frontend_dist / "index.html").is_file():
        raise FileNotFoundError(f"Built frontend not found at {frontend_dist / 'index.html'}.")

    return [_package_target(repo_root, output_dir, target, version, uv_version) for target in targets]


def _package_target(
    repo_root: Path, output_dir: Path, target: str, version: str, uv_version: str
) -> tuple[Path, Path]:
    backend_dir = repo_root / "backend"
    frontend_dist = repo_root / "frontend" / "dist"
    release_dir = repo_root / "scripts" / "release"
    windows = target == "windows-x64"

    (output_dir / target).mkdir(parents=True, exist_ok=True)
    package_name = f"better-diffusion-ui-{version}-{target}"
    stage_dir = output_dir / target / "Better Diffusion UI"
    if stage_dir.exists():
        shutil.rmtree(stage_dir)
    stage_dir.mkdir(parents=True)

    app_dir = stage_dir / "app"
    app_dir.mkdir()

    bin_dir = app_dir / "bin"
    bin_dir.mkdir()
    download_uv(uv_version, target, bin_dir, output_dir / "cache" / "uv")

    # Copy backend manifests, installer, and package source (no .venv, no __pycache__)
    stage_backend = app_dir / "backend"
    stage_backend.mkdir()
    for filename in BACKEND_FILES:
        src = backend_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"Required backend file not found: {src}")
        shutil.copy2(src, stage_backend / filename)

    shutil.copytree(
        backend_dir / "better_diffusion_ui",
        stage_backend / "better_diffusion_ui",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo"),
    )

    # Copy built frontend static assets
    shutil.copytree(frontend_dist, app_dir / "frontend" / "dist")

    for filename in LICENSE_FILES:
        shutil.copy2(repo_root / filename, app_dir / filename)
    shutil.copy2(repo_root / GEIST_LICENSE, app_dir / "Geist-OFL.txt")

    # Copy launcher scripts and write end-user README (UTF-8 without BOM, CRLF on Windows / LF on Linux)
    newline = "\r\n" if windows else "\n"
    for filename in LAUNCHER_FILES[target]:
        src = release_dir / filename
        if not src.is_file():
            raise FileNotFoundError(f"Required launcher script not found: {src}")
        write_text(stage_dir / filename, src.read_text(encoding="utf-8-sig"), newline)
    readme = release_dir / f"README-{target}.txt"
    write_text(stage_dir / "README.txt", readme.read_text(encoding="utf-8-sig"), newline)

    if windows:
        archive = output_dir / f"{package_name}.zip"
        _create_zip(stage_dir, archive)
    else:
        archive = output_dir / f"{package_name}.tar.gz"
        _create_tar_gz(stage_dir, archive)
    return stage_dir, archive


def main() -> None:
    parser = argparse.ArgumentParser(description="Build portable release packages.")
    parser.add_argument("--target", choices=TARGETS, action="append", help="repeatable; default: all targets")
    args = parser.parse_args()
    for stage_dir, archive in package_release(targets=tuple(args.target or TARGETS)):
        size_mb = archive.stat().st_size / (1024 * 1024)
        print(f"Staged directory: {stage_dir}")
        print(f"Archive:          {archive} ({size_mb:.2f} MB)")


if __name__ == "__main__":
    main()
