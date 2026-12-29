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

from better_diffusion_ui import jobs, library, models, settings, store, worker_process
from better_diffusion_ui.models import GenerateParams
from better_diffusion_ui.schemas import CacheCalibration, DeviceInfo, GpuInfo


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
            conn.send(("timing", "offload", 1.25))
            conn.send(("step", 1))
            conn.send(("done", ["image"], {"prediction": "v_prediction"}))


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
        previews=lambda urls: None,
        progress=lambda p: None,
        timing=lambda key, sec: events.append(("timing", key, sec)),
    )
    return worker_process.generate(GenerateParams(prompt=prompt), reporter)


def test_job_runs_in_child_and_survives_a_crash(fake_child, caplog):
    events = []
    with caplog.at_level(logging.INFO, "better_diffusion_ui"):
        assert _generate("cat", events) == (["image"], {"prediction": "v_prediction"})
    assert events == [("loading_model", {"name": "SDXL"}), ("timing", "offload", 1.25), ("step", 1)]
    assert "from child" in caplog.text

    with pytest.raises(InterruptedError, match="^cancelled\n"):
        _generate("wait", [], cancelled=lambda: True)

    with pytest.raises(RuntimeError, match=r"exited \(code 3\)"):
        _generate("crash", [])
    assert _generate("cat", []) == (["image"], {"prediction": "v_prediction"})  # restarted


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

    def generate(p, _reporter, _settings, seeds=None):
        if p.prompt == "cancel":
            cancel.set()
            aborted.wait(5)
            raise InterruptedError("cancelled")
        return ["image"], {}

    fake_engine = SimpleNamespace(generate=generate, free_memory=lambda: None)
    sent: list[tuple] = []
    cancel = threading.Event()

    worker_process._run(fake_engine, GenerateParams(prompt="ok"), settings.SystemSettings(), [1], sent.append, cancel)
    assert sent == [("done", ["image"], {})] and not aborted.is_set()

    worker_process._run(
        fake_engine, GenerateParams(prompt="cancel"), settings.SystemSettings(), [1], sent.append, cancel
    )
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
        conn.send(("timing", "compile", 1.5))
        conn.send(("done", ["image"], {}))


def test_worker_process_tails_tunable_log_while_child_is_blocked(fake_child, monkeypatch, tmp_path):
    log_file = tmp_path / "tunableop.log"
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE", "2")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", str(log_file))
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(tunable_op=True))
    monkeypatch.setattr(worker_process, "_child", _tuning_child)

    events: list[tuple] = []
    assert _generate("cat", events) == (["image"], {})
    assert [e for e in events if e[0] != "timing"] == [
        ("compiling", {"graphs": 1}),
        ("tuning", {"tuned": 0}),
        ("tuning", {"tuned": 1}),
        ("compiling", {"graphs": 1}),
    ]
    tunable_timings = [e[2] for e in events if e[0] == "timing" and e[1] == "tunable_op"]
    compile_timings = [e[2] for e in events if e[0] == "timing" and e[1] == "compile"]
    assert tunable_timings and tunable_timings[-1] > 0
    assert len(compile_timings) == 1 and 0 <= compile_timings[0] < 1.5


def _prompt_echo_child(conn, cancel, s):
    conn.send(("ready", {0: _info(0)}))
    while True:
        try:
            _, p = conn.recv()[:2]
        except EOFError:
            return
        conn.send(("done", [f"image of {p.prompt}"], {}))


def test_worker_process_ignores_unopenable_tunable_log(fake_child, monkeypatch, tmp_path):
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE", "2")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", str(tmp_path))
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(tunable_op=True))
    monkeypatch.setattr(worker_process, "_child", _prompt_echo_child)

    assert _generate("cat", []) == (["image of cat"], {})
    assert _generate("dog", []) == (["image of dog"], {})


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
        conn.send(("done", ["image"], {}))


def test_worker_process_drains_tunable_log_before_step(fake_child, monkeypatch, tmp_path):
    log_file = tmp_path / "tunableop.log"
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE", "2")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", str(log_file))
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(tunable_op=True))
    monkeypatch.setattr(worker_process, "_child", _tuning_then_step_child)

    events: list[tuple] = []
    assert _generate("cat", events) == (["image"], {})
    assert [e for e in events if e[0] != "timing"] == [
        ("tuning", {"tuned": 0}),
        ("tuning", {"tuned": 1}),
        ("step", 1),
        ("step", 2),
    ]
    tunable_timings = [e[2] for e in events if e[0] == "timing" and e[1] == "tunable_op"]
    assert tunable_timings and tunable_timings[-1] > 0


def _calibration_child(conn, cancel, s):
    conn.send(("ready", {0: _info(0)}))
    log_file = Path(os.environ["PYTORCH_TUNABLEOP_VERBOSE_FILENAME"])
    while True:
        try:
            conn.recv()
        except EOFError:
            return
        conn.send(("start_batch", 0))
        conn.send(("status", "compiling", {"graphs": 1}))
        time.sleep(0.1)
        with log_file.open("ab") as f:
            f.write(b"finding fastest for Gemm_1(1) out of 12 candidates\n")
        time.sleep(0.3)
        with log_file.open("ab") as f:
            f.write("└──found fastest for Gemm_1(1) Default\n".encode())
        time.sleep(0.1)
        conn.send(("compile_end",))
        conn.send(("timing", "compile", 1.0))
        conn.send(("start_batch", 1))
        conn.send(("status", "compiling", {"graphs": 1}))
        conn.send(("compile_end",))
        conn.send(("timing", "compile", 2.0))
        conn.send(("done", ["image"], {}))


def test_worker_process_resets_tunable_timings_on_start_batch(fake_child, monkeypatch, tmp_path):
    log_file = tmp_path / "tunableop.log"
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE", "2")
    monkeypatch.setenv("PYTORCH_TUNABLEOP_VERBOSE_FILENAME", str(log_file))
    monkeypatch.setattr(settings, "load", lambda: settings.SystemSettings(tunable_op=True))
    monkeypatch.setattr(worker_process, "_child", _calibration_child)

    events: list[tuple] = []
    reporter = SimpleNamespace(
        step=lambda s: events.append(("step", s)),
        cancelled=lambda: False,
        status=lambda phase, /, **args: events.append((phase, args)),
        total_steps=lambda n: None,
        previews=lambda urls: None,
        progress=lambda p: None,
        timing=lambda key, sec: events.append(("timing", key, sec)),
        start_batch=lambda i: events.append(("start_batch", i)),
    )
    assert worker_process.generate(GenerateParams(prompt="cat"), reporter) == (["image"], {})

    split = events.index(("start_batch", 1))
    round0, round1 = events[:split], events[split + 1 :]
    assert any(e[0] == "timing" and e[1] == "tunable_op" and e[2] > 0 for e in round0)
    assert next(e[2] for e in round0 if e[0] == "timing" and e[1] == "compile") < 1.0
    assert [e for e in round1 if e[0] == "timing"] == [("timing", "compile", 2.0)]


def test_run_job_persists_resolved_prediction_from_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    monkeypatch.setattr(
        worker_process,
        "generate",
        lambda *_a, **_k: ([Image.new("RGB", (8, 8))], {"prediction": "v_prediction"}),
    )
    job = jobs.Job(
        id="j-vpred",
        params=GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=1, prediction="auto"),
    )

    asyncio.run(jobs._run_job(job))

    assert job.status == "done"
    assert len(job.images) == 1 and job.images[0].prediction == "v_prediction"
    saved = store.read(store.path_of(job.images[0].id))
    assert saved is not None and saved.prediction == "v_prediction"


def test_calibration_job_saves_to_the_model_and_keeps_its_notes(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "MODELS", tmp_path)
    monkeypatch.setattr(jobs, "jobs", {})
    monkeypatch.setattr(jobs, "_queue", asyncio.Queue())
    (tmp_path / "sdxl/checkpoint").mkdir(parents=True)
    params = GenerateParams(
        components={"checkpoint": "a.safetensors"},
        loras=[{"file": "fast.safetensors"}],
        prompt="cat",
        negative_prompt="dog",
        sampler="Euler a",
        cache={"method": "teacache"},
    )
    target = library.denoiser(params)
    library.update_meta(target, notes="mine")
    fitted = CacheCalibration(steps=25, poly=[1.0], reach=[0.0, 1.0], power=[1.0], drift=[[1.0]])

    def calibrate(p, _reporter):
        assert (p.sampler, p.cache, p.loras, p.negative_prompt) == ("Euler", None, [], "")
        job.cancel = cancelled
        return fitted

    monkeypatch.setattr(worker_process, "calibrate", calibrate)
    for cancelled, status, saved in ((True, "cancelled", None), (False, "done", fitted)):
        job = jobs.submit(params, calibrate=True)
        asyncio.run(jobs._run_job(job))
        meta = library.read_meta(target)
        assert (job.status, job.images, meta.notes, meta.calibration) == (status, [], "mine", saved)


def test_run_job_batch_saves_each_round_and_preserves_completed_on_cancel(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(store, "OUTPUTS", tmp_path)
    seen_rounds: list[list[int]] = []
    round_states: list[tuple[int, str | None, int]] = []

    def fake_batch(_p, r, seeds):
        seen_rounds.append(list(seeds))
        r.status("preparing")
        r.step(1)
        round_states.append((job.batch_index, job.stage, job.step))
        r.status("decoding")
        return [Image.new("RGB", (8, 8)) for _ in seeds], {}

    monkeypatch.setattr(worker_process, "generate", fake_batch)
    job = jobs.Job(
        id="j-batch",
        params=GenerateParams(
            architecture="sdxl",
            prompt="cat",
            steps=1,
            seed=100,
            batch_size=2,
            batch_count=2,
            batch_seed_mode="increment",
        ),
    )

    with caplog.at_level("INFO", logger=jobs.log.name):
        asyncio.run(jobs._run_job(job))

    assert job.status == "done"
    messages = "\n".join(r.getMessage() for r in caplog.records)
    assert "batch=2x2" in messages
    assert "Batch 1/2 (seeds=100, 101)" in messages
    assert "Batch 2/2 (seeds=102, 103)" in messages
    assert "[Batch 2/2]" in messages
    assert seen_rounds == [[100, 101], [102, 103]]
    assert round_states == [(0, "generating", 1), (1, "generating", 1)]
    assert [m.seed for m in job.images] == [100, 101, 102, 103]
    assert [m.batch_pos for m in job.images] == [0, 1, 2, 3]
    assert all(m.batch_id == "j-batch" and m.batch_size == 2 and m.batch_count == 2 for m in job.images)

    # Cancel during round 2 preserves round 1's saved images
    job2 = jobs.Job(
        id="j-cancel",
        params=GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=200, batch_size=2, batch_count=2),
    )
    calls = 0

    def cancel_on_second(_p, _r, seeds):
        nonlocal calls
        calls += 1
        if calls == 2:
            job2.cancel = True
        return [Image.new("RGB", (8, 8)) for _ in seeds], {}

    monkeypatch.setattr(worker_process, "generate", cancel_on_second)
    asyncio.run(jobs._run_job(job2))

    assert job2.status == "cancelled"
    assert [m.seed for m in job2.images] == [200, 201]

    # Error during round 2 preserves round 1's saved images and records the error
    job3 = jobs.Job(
        id="j-error",
        params=GenerateParams(architecture="sdxl", prompt="cat", steps=1, seed=300, batch_size=2, batch_count=2),
    )
    err_calls = 0

    def fail_on_second(_p, _r, seeds):
        nonlocal err_calls
        err_calls += 1
        if err_calls == 2:
            raise RuntimeError("oom")
        return [Image.new("RGB", (8, 8)) for _ in seeds], {}

    monkeypatch.setattr(worker_process, "generate", fail_on_second)
    asyncio.run(jobs._run_job(job3))

    assert job3.status == "error" and job3.error and "oom" in job3.error
    assert [m.seed for m in job3.images] == [300, 301]
