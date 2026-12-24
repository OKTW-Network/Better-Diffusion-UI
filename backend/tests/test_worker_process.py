import asyncio
import logging
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from huggingface_hub.utils import _xet
from PIL import Image

from better_diffusion_ui import jobs, settings, store, worker_process
from better_diffusion_ui.models import GenerateParams
from better_diffusion_ui.schemas import DeviceInfo, GpuInfo


def _info(index, triton=True):
    gpus = [GpuInfo(index=i, name=f"gpu{i}", memory=8 << 30, integrated=False) for i in range(2)]
    return DeviceInfo(
        torch="2",
        cuda=None,
        hip=None,
        xpu=None,
        gpu=f"gpu{index}",
        device_index=index,
        gpus=gpus,
        triton=triton,
        fused_matmul=False,
        int8_attention=False,
    )


def _fake_child(conn, cancel, s):
    conn.send(("ready", {0: _info(0)}))
    while True:
        kind, arg = conn.recv()[:2]
        if kind == "info":
            conn.send(("info", _info(arg, triton=False)))
            continue
        p = arg
        if p.prompt == "crash":
            os._exit(3)
        record = logging.makeLogRecord({"name": "better_diffusion_ui.child", "msg": "from child", "levelno": 20})
        conn.send(("log", record))
        conn.send(("status", "loading_model", {"name": "SDXL"}))
        if p.prompt == "wait":
            conn.send(("error", InterruptedError("cancelled" if cancel.wait(10) else "never cancelled"), "tb"))
        else:
            conn.send(("step", 1))
            conn.send(("done", "image", {"prediction": "v_prediction"}))


@pytest.fixture
def fake_child(monkeypatch):
    monkeypatch.setattr(worker_process, "_child", _fake_child)
    for name in ("_proc", "_conn", "_cancel", "_infos", "_starting"):
        monkeypatch.setattr(worker_process, name, getattr(worker_process, name))
    yield
    if worker_process._proc is not None:
        worker_process._proc.kill()
        worker_process._proc.join()


def _generate(prompt, events, cancelled=lambda: False):
    reporter = SimpleNamespace(
        step=lambda s: events.append(("step", s)),
        cancelled=cancelled,
        status=lambda phase, /, **args: events.append((phase, args)),
        total_steps=lambda n: None,
        preview=lambda url: None,
        progress=lambda p: None,
    )
    return worker_process.generate(GenerateParams(prompt=prompt), reporter)


def test_job_runs_in_child_and_survives_a_crash(fake_child, caplog):
    events = []
    with caplog.at_level(logging.INFO, "better_diffusion_ui"):
        assert _generate("cat", events) == ("image", {"prediction": "v_prediction"})
    assert events == [("loading_model", {"name": "SDXL"}), ("step", 1)]
    assert "from child" in caplog.text

    with pytest.raises(InterruptedError, match="^cancelled\n"):
        _generate("wait", [], cancelled=lambda: True)

    with pytest.raises(RuntimeError, match=r"exited \(code 3\)"):
        _generate("crash", [])
    assert _generate("cat", []) == ("image", {"prediction": "v_prediction"})  # restarted


def test_device_info_probes_other_gpu_only_when_child_is_free(fake_child, monkeypatch):
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(device_index=1))
    with worker_process._lock:  # a running job: answer without the child
        worker_process._ready()
        busy = worker_process.device_info()
    assert (busy.device_index, busy.gpu, busy.triton) == (1, "gpu1", True)

    assert worker_process.device_info() == _info(1, triton=False)


def test_cancel_aborts_xet_download_only_when_cancelled(monkeypatch):
    aborted = threading.Event()
    monkeypatch.setattr(_xet, "abort_xet_session", aborted.set)

    def generate(p, _reporter, _settings):
        if p.prompt == "cancel":
            cancel.set()
            aborted.wait(5)
            raise InterruptedError("cancelled")
        return "image", {}

    fake_engine = SimpleNamespace(generate=generate, free_memory=lambda: None)
    sent: list[tuple] = []
    cancel = threading.Event()

    worker_process._run(fake_engine, GenerateParams(prompt="ok"), settings.SystemSettings(), sent.append, cancel)
    assert sent == [("done", "image", {})] and not aborted.is_set()

    worker_process._run(fake_engine, GenerateParams(prompt="cancel"), settings.SystemSettings(), sent.append, cancel)
    assert aborted.is_set() and isinstance(sent[-1][1], InterruptedError)


def _tuning_child(conn, cancel, s):
    conn.send(("ready", {0: _info(0)}))
    log_file = Path(os.environ["PYTORCH_TUNABLEOP_VERBOSE_FILENAME"])
    while True:
        try:
            conn.recv()
        except EOFError:
            return
        conn.send(("status", "compiling", {"graphs": 1}))
        time.sleep(0.2)
        with log_file.open("ab") as f:
            f.write(b"finding fastest for Gemm_1(1) out of 3032 candidates\n")
        time.sleep(0.4)
        with log_file.open("ab") as f:
            f.write(
                "└──found fastest for Gemm_1(1) Default\n".encode()
                + b"finding fastest for Gemm_2(2) out of 3032 candidates\n"
            )
        time.sleep(0.4)
        with log_file.open("ab") as f:
            f.write("└──found fastest for Gemm_2(2) Default\n".encode())
        time.sleep(0.4)
        conn.send(("compile_end",))
        conn.send(("done", "image", {}))


def test_worker_process_tails_tunable_log_while_child_is_blocked(fake_child, monkeypatch, tmp_path):
    log_file = tmp_path / "tunableop.log"
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE", "2")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", str(log_file))
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(tunable_op=True))
    monkeypatch.setattr(worker_process, "_child", _tuning_child)

    events: list[tuple] = []
    assert _generate("cat", events) == ("image", {})
    assert events == [
        ("compiling", {"graphs": 1}),
        ("tuning", {"tuned": 0}),
        ("tuning", {"tuned": 1}),
        ("compiling", {"graphs": 1}),
    ]


def _prompt_echo_child(conn, cancel, s):
    conn.send(("ready", {0: _info(0)}))
    while True:
        try:
            _, p, _ = conn.recv()
        except EOFError:
            return
        conn.send(("done", f"image of {p.prompt}", {}))


def test_worker_process_ignores_unopenable_tunable_log(fake_child, monkeypatch, tmp_path):
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE", "2")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", str(tmp_path))
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(tunable_op=True))
    monkeypatch.setattr(worker_process, "_child", _prompt_echo_child)

    assert _generate("cat", []) == ("image of cat", {})
    assert _generate("dog", []) == ("image of dog", {})


def _tuning_then_step_child(conn, cancel, s):
    conn.send(("ready", {0: _info(0)}))
    log_file = Path(os.environ["PYTORCH_TUNABLEOP_VERBOSE_FILENAME"])
    while True:
        try:
            conn.recv()
        except EOFError:
            return
        with log_file.open("ab") as f:
            f.write(b"finding fastest for Gemm_1(1) out of 12 candidates\n")
        time.sleep(0.25)
        with log_file.open("ab") as f:
            f.write("└──found fastest for Gemm_1(1) Default\n".encode())
        conn.send(("step", 1))
        time.sleep(0.25)
        conn.send(("step", 2))
        conn.send(("done", "image", {}))


def test_worker_process_drains_tunable_log_before_step(fake_child, monkeypatch, tmp_path):
    log_file = tmp_path / "tunableop.log"
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE", "2")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", str(log_file))
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(tunable_op=True))
    monkeypatch.setattr(worker_process, "_child", _tuning_then_step_child)

    events: list[tuple] = []
    assert _generate("cat", events) == ("image", {})
    assert events == [
        ("tuning", {"tuned": 0}),
        ("tuning", {"tuned": 1}),
        ("step", 1),
        ("step", 2),
    ]


def test_run_job_persists_resolved_prediction_from_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    monkeypatch.setattr(
        worker_process,
        "generate",
        lambda *_a, **_k: (Image.new("RGB", (8, 8)), {"prediction": "v_prediction"}),
    )
    job = jobs.Job(
        id="j-vpred",
        params=GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1, prediction="auto"),
    )

    asyncio.run(jobs._run_job(job))

    assert job.status == "done"
    assert job.image is not None and job.image.prediction == "v_prediction"
    saved = store.read(store.path_of(job.image.id))
    assert saved is not None and saved.prediction == "v_prediction"
