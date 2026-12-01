import sys
import zipfile
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS_DIR))
import package  # noqa: E402


def _make_fake_repo(tmp_path: Path) -> tuple[Path, Path]:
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

    (repo / "LICENSE").write_text("Apache\n", encoding="utf-8")
    (repo / "THIRD_PARTY_NOTICES.md").write_text("# Notices\n", encoding="utf-8")
    geist = repo / package.GEIST_LICENSE
    geist.parent.mkdir(parents=True)
    geist.write_text("OFL\n", encoding="utf-8")

    uv_exe = tmp_path / "tools" / "uv.exe"
    uv_exe.parent.mkdir(parents=True)
    uv_exe.write_bytes(b"MZ-fake-uv")
    return repo, uv_exe


def test_package_release_layout_and_zip(tmp_path, monkeypatch):
    repo, uv_exe = _make_fake_repo(tmp_path)
    out_dir = tmp_path / "out"
    monkeypatch.setattr(package, "find_uv_exe", lambda: uv_exe)
    monkeypatch.setattr(package, "build_frontend", lambda _frontend_dir: None)

    stage_dir, zip_path = package.package_release(repo_root=repo, output_dir=out_dir)

    assert stage_dir == out_dir / "Better Diffusion UI"
    assert zip_path == out_dir / "better-diffusion-ui-0.2.3-windows-x64.zip"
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
    actual_rel = {
        p.relative_to(stage_dir).as_posix() for p in stage_dir.rglob("*") if p.is_file()
    }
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
