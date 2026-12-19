import hashlib
import io
import itertools
import sys
import tarfile
import zipfile
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
import package


def _make_fake_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    backend = repo / "backend"
    pkg = backend / "better_diffusion_ui"
    pycache = pkg / "__pycache__"
    venv = backend / ".venv" / "Scripts"
    frontend_dist = repo / "frontend" / "dist"
    data_dir = repo / "data" / "models"
    release = repo / "scripts" / "release"

    for directory in (pycache, venv, frontend_dist, data_dir, release):
        directory.mkdir(parents=True)

    (backend / "pyproject.toml").write_text(
        '[project]\nname = "better-diffusion-ui"\nversion = "0.2.3"\n',
        encoding="utf-8",
    )
    (backend / ".python-version").write_text("3.14\n", encoding="utf-8")
    (backend / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (backend / "install_torch.py").write_text("print('ok')\n", encoding="utf-8")
    (pkg / "__init__.py").write_text("# init\n", encoding="utf-8")
    (pycache / "__init__.cpython-314.pyc").write_bytes(b"pyc-bytes")
    (venv / "python.exe").write_bytes(b"venv-python")
    (data_dir / "secret.safetensors").write_bytes(b"model-data")
    (frontend_dist / "index.html").write_text("<html></html>\n", encoding="utf-8")
    (release / "setup.bat").write_text("\ufeff@echo off\necho setup\n", encoding="utf-8", newline="\n")
    (release / "start.bat").write_text("@echo off\necho start\n", encoding="utf-8", newline="\n")
    (release / "start-lan.bat").write_text("@echo off\necho lan\n", encoding="utf-8", newline="\n")
    for name in ("setup.sh", "start.sh", "start-lan.sh"):
        (release / name).write_text("#!/bin/sh\necho hi\n", encoding="utf-8", newline="\r\n")
    for target in package.TARGETS:
        (release / f"README-{target}.txt").write_text(f"{target}\nreadme\n", encoding="utf-8", newline="\n")

    (repo / "LICENSE").write_text("Apache\n", encoding="utf-8")
    (repo / "THIRD_PARTY_NOTICES.md").write_text("# Notices\n", encoding="utf-8")
    geist = repo / package.GEIST_LICENSE
    geist.parent.mkdir(parents=True)
    geist.write_text("OFL\n", encoding="utf-8")
    return repo


def test_package_release_layout_and_zip(tmp_path, monkeypatch):
    repo = _make_fake_repo(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(package, "build_frontend", lambda _frontend_dir: None)
    monkeypatch.setattr(
        package,
        "download_uv",
        lambda _version, target, bin_dir, _cache: (bin_dir / package.UV_ASSETS[target][2]).write_bytes(b"fake-uv"),
    )

    (stage_dir, zip_path), (linux_stage, tar_path), (arm64_stage, arm64_tar_path) = package.package_release(
        repo_root=repo, output_dir=out_dir
    )

    assert stage_dir == out_dir / "windows-x64" / "Better Diffusion UI"
    assert zip_path == out_dir / "better-diffusion-ui-0.2.3-windows-x64.zip"
    assert linux_stage == out_dir / "linux-x64" / "Better Diffusion UI"
    assert tar_path == out_dir / "better-diffusion-ui-0.2.3-linux-x64.tar.gz"
    assert arm64_stage == out_dir / "linux-arm64" / "Better Diffusion UI"
    assert arm64_tar_path == out_dir / "better-diffusion-ui-0.2.3-linux-arm64.tar.gz"
    assert stage_dir.is_dir()
    assert zip_path.is_file()

    expected_rel = {
        "app/bin/uv.exe",
        "app/backend/.python-version",
        "app/backend/pyproject.toml",
        "app/backend/uv.lock",
        "app/backend/install_torch.py",
        "app/backend/better_diffusion_ui/__init__.py",
        "app/frontend/dist/index.html",
        "app/LICENSE",
        "app/THIRD_PARTY_NOTICES.md",
        "app/Geist-OFL.txt",
        "setup.bat",
        "start.bat",
        "start-lan.bat",
        "README.txt",
    }
    actual_rel = {p.relative_to(stage_dir).as_posix() for p in stage_dir.rglob("*") if p.is_file()}
    assert actual_rel == expected_rel

    with zipfile.ZipFile(zip_path, "r") as zf:
        assert zf.testzip() is None
        names = set(zf.namelist())

    prefix = f"{stage_dir.name}/"
    assert names == {prefix + rel for rel in expected_rel}
    assert not any("__pycache__" in n or n.endswith(".pyc") for n in names)
    assert not any("/.venv/" in n or "/data/" in n for n in names)

    for bat_name in ("setup.bat", "start.bat", "start-lan.bat"):
        raw = (stage_dir / bat_name).read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf"), f"{bat_name} must not have UTF-8 BOM"
        assert b"\r\n" in raw, f"{bat_name} must use CRLF"
        assert b"\n" not in raw.replace(b"\r\n", b""), f"{bat_name} has lone LF"
    assert (stage_dir / "README.txt").read_bytes() == b"windows-x64\r\nreadme\r\n"

    linux_rel = {rel.replace("uv.exe", "uv").replace(".bat", ".sh") for rel in expected_rel}
    for archive_target, archive_path in (("linux-x64", tar_path), ("linux-arm64", arm64_tar_path)):
        with tarfile.open(archive_path, "r:gz") as tf:
            members = {m.name.removeprefix(prefix): m for m in tf.getmembers() if m.isfile()}
            assert set(members) == linux_rel
            for rel, member in members.items():
                executable = rel.endswith(".sh") or rel == "app/bin/uv"
                assert member.mode == (0o755 if executable else 0o644), rel
            start = tf.extractfile(prefix + "start.sh").read()
            readme = tf.extractfile(prefix + "README.txt").read()
        assert b"\r" not in start and start.startswith(b"#!/bin/sh\n")
        assert readme == f"{archive_target}\nreadme\n".encode()


def test_bat_launchers_separate_non_ascii_lines():
    # cmd.exe misreads a non-ASCII line that follows another one under chcp 65001
    for path in (SCRIPTS_DIR / "release").glob("*.bat"):
        lines = path.read_text(encoding="utf-8").splitlines()
        for number, (line, following) in enumerate(itertools.pairwise(lines), 1):
            assert line.isascii() or following.isascii(), f"{path.name}:{number}"


@pytest.mark.parametrize("target", package.TARGETS)
def test_download_uv_verifies_sha256(tmp_path, monkeypatch, target):
    asset, member, name = package.UV_ASSETS[target]
    buf = io.BytesIO()
    if asset.endswith(".zip"):
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr(member, b"uv-bin!")
    else:
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            info = tarfile.TarInfo(member)
            info.size = 7
            tf.addfile(info, io.BytesIO(b"uv-bin!"))
    archive = buf.getvalue()
    sha = hashlib.sha256(archive).hexdigest()

    downloads = []

    def fake_urlopen(url):
        assert f"/download/0.13.10/{asset}" in url
        if url.endswith(".sha256"):
            return io.BytesIO(f"{sha}  {asset}\n".encode())
        downloads.append(url)
        return io.BytesIO(archive)

    monkeypatch.setattr(package.urllib.request, "urlopen", fake_urlopen)
    cache = tmp_path / "cache"
    (cache / "0.13.9").mkdir(parents=True)
    (cache / "0.13.9" / asset).write_bytes(b"old")

    for bin_dir in (tmp_path / "a", tmp_path / "b"):
        bin_dir.mkdir()
        package.download_uv("0.13.10", target, bin_dir, cache)
        assert (bin_dir / name).read_bytes() == b"uv-bin!"
    assert len(downloads) == 1
    assert [p.name for p in cache.iterdir()] == ["0.13.10"]

    (cache / "0.13.10" / asset).write_bytes(b"corrupt")
    package.download_uv("0.13.10", target, tmp_path / "b", cache)
    assert len(downloads) == 2

    bad = tmp_path / "bad"
    bad.mkdir()
    sha = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        package.download_uv("0.13.10", target, bad, cache)
    assert not any(bad.iterdir())
    assert (cache / "0.13.10" / asset).read_bytes() == archive
