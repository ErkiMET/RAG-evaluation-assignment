"""run-all: one command that runs every stage in order, skipping stages that already have results."""
import pytest

from le_eval.pipeline import Step, run_all


def make_steps(tmp_path, calls, fail_on=None):
    def step(name, optional=False, always=False):
        out = tmp_path / f"{name}.json"

        def run():
            calls.append(name)
            if name == fail_on:
                raise RuntimeError("boom")
            out.write_text("{}")
        return Step(name, out, run, optional=optional, always=always)
    return [step("testset"), step("collect"), step("cold-start", optional=True), step("report", always=True)]


def test_run_all_runs_stages_in_order_and_skips_optional(tmp_path):
    calls = []
    run_all(steps=make_steps(tmp_path, calls), log=lambda *_: None)
    assert calls == ["testset", "collect", "report"]


def test_run_all_skips_stages_that_already_have_results(tmp_path):
    calls = []
    (tmp_path / "testset.json").write_text("{}")
    run_all(steps=make_steps(tmp_path, calls), log=lambda *_: None)
    assert calls == ["collect", "report"]


def test_run_all_force_reruns_everything(tmp_path):
    calls = []
    (tmp_path / "testset.json").write_text("{}")
    run_all(steps=make_steps(tmp_path, calls), force=True, log=lambda *_: None)
    assert calls == ["testset", "collect", "report"]


def test_run_all_includes_cold_start_when_asked(tmp_path):
    calls = []
    run_all(steps=make_steps(tmp_path, calls), cold_start=True, log=lambda *_: None)
    assert "cold-start" in calls


def test_run_all_stops_at_first_failure(tmp_path):
    calls = []
    with pytest.raises(RuntimeError):
        run_all(steps=make_steps(tmp_path, calls, fail_on="collect"), log=lambda *_: None)
    assert calls == ["testset", "collect"]
