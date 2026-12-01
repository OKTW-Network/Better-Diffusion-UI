from better_diffusion_ui.main import rotate_log


def test_rotate_log_keeps_only_previous_run(tmp_path):
    log = tmp_path / "logs" / "latest.log"
    rotate_log(log)
    log.write_text("run 1")
    rotate_log(log)
    log.write_text("run 2")
    rotate_log(log)

    assert not log.exists()
    assert sorted(p.name for p in log.parent.iterdir()) == ["previous.log"]
    assert (log.parent / "previous.log").read_text() == "run 2"
