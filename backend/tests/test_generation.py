import logging
import os
import threading
from types import SimpleNamespace

import pytest
from huggingface_hub.utils import _xet

from better_diffusion_ui import generation, settings
from better_diffusion_ui.models import DeviceInfo, GenerateParams, GpuInfo


def _info(index, triton=True):
    gpus = [GpuInfo(index=i, name=f"gpu{i}", memory=8 << 30, integrated=False, bf16=True) for i in range(2)]
    return DeviceInfo(
        torch="2", cuda=None, hip=None, xpu=None, gpu=f"gpu{index}", device_index=index, gpus=gpus, triton=triton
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
            conn.send(("done", "image", "Euler"))


@pytest.fixture
def fake_child(monkeypatch):
    monkeypatch.setattr(generation, "_child", _fake_child)
    for name in ("_proc", "_conn", "_cancel", "_infos", "_starting"):
        monkeypatch.setattr(generation, name, getattr(generation, name))
    yield
    if generation._proc is not None:
        generation._proc.kill()
        generation._proc.join()


def _generate(prompt, events, cancelled=lambda: False):
    return generation.generate(
        GenerateParams(prompt=prompt),
        lambda s: events.append(("step", s)),
        cancelled,
        lambda phase, /, **args: events.append((phase, args)),
        lambda n: None,
        lambda url: None,
        lambda p: None,
    )


def test_job_runs_in_child_and_survives_a_crash(fake_child, caplog):
    events = []
    with caplog.at_level(logging.INFO, "better_diffusion_ui"):
        assert _generate("cat", events) == ("image", "Euler")
    assert events == [("loading_model", {"name": "SDXL"}), ("step", 1)]
    assert "from child" in caplog.text

    with pytest.raises(InterruptedError, match="^cancelled\n"):
        _generate("wait", [], cancelled=lambda: True)

    with pytest.raises(RuntimeError, match=r"exited \(code 3\)"):
        _generate("crash", [])
    assert _generate("cat", []) == ("image", "Euler")  # restarted


def test_device_info_probes_other_gpu_only_when_child_is_free(fake_child, monkeypatch):
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(device_index=1))
    with generation._lock:  # a running job: answer without the child
        generation._ready()
        busy = generation.device_info()
    assert (busy.device_index, busy.gpu, busy.triton) == (1, "gpu1", True)

    assert generation.device_info() == _info(1, triton=False)


def test_cancel_aborts_xet_download_only_when_cancelled(monkeypatch):
    aborted = threading.Event()
    monkeypatch.setattr(_xet, "abort_xet_session", aborted.set)

    def generate(p, on_step, cancelled, *callbacks):
        if p.prompt == "cancel":
            cancel.set()
            aborted.wait(5)
            raise InterruptedError("cancelled")
        return "image", "Euler"

    fake_engine = SimpleNamespace(generate=generate, free_memory=lambda: None)
    sent: list[tuple] = []
    cancel = threading.Event()

    generation._run(fake_engine, GenerateParams(prompt="ok"), sent.append, cancel)
    assert sent == [("done", "image", "Euler")] and not aborted.is_set()

    generation._run(fake_engine, GenerateParams(prompt="cancel"), sent.append, cancel)
    assert aborted.is_set() and isinstance(sent[-1][1], InterruptedError)
