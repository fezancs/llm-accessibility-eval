"""The evaluation pool (common.evaluate_all): jobs that share a cache key must not collide.

Two artifacts with the same content have the same key. Both used to be evaluated at once and to
write one temporary file, so the second rename could fail and a good page got an eval_error.
"""
import json
import threading

from harness import common


def counted_job(renderer, log, value):
    with open(log, "a", encoding="utf-8") as f:
        f.write("run\n")
    return {"value": value}


def failing_job(renderer):
    raise ValueError("broken artifact")


def test_jobs_with_the_same_key_are_evaluated_once(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "_init_worker", lambda: None)            # no browser needed here
    log, cache = tmp_path / "log", tmp_path / "evalcache"
    fn = f"{__name__}.counted_job"
    jobs = [("same", fn, (str(log), 1)), ("other", fn, (str(log), 2)), ("same", fn, (str(log), 1))]
    expected = {"same": {"value": 1}, "other": {"value": 2}}
    assert common.evaluate_all(jobs, cache, 2) == expected
    assert log.read_text().count("run") == 2
    assert sorted(p.name for p in cache.iterdir()) == ["other.json", "same.json"]
    assert common.evaluate_all(jobs, cache, 2) == expected               # now from the cache
    assert log.read_text().count("run") == 2


def test_a_failing_job_is_still_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(common, "_init_worker", lambda: None)
    out = common.evaluate_all([("bad", f"{__name__}.failing_job", ())] * 2, tmp_path, 2)
    assert out == {"bad": {"eval_error": "ValueError: broken artifact"}}


def test_two_writers_of_one_cache_file_do_not_collide(tmp_path, monkeypatch):
    """Two processes of separate invocations can still evaluate the same key at the same time."""
    both_written = threading.Barrier(2, timeout=10)
    replace = common.os.replace

    def replace_when_both_wrote(src, dst):
        both_written.wait()
        replace(src, dst)
    monkeypatch.setattr(common.os, "replace", replace_when_both_wrote)
    target, errors = tmp_path / "same.json", []

    def write():
        try:
            common._run_job((f"{__name__}.counted_job", target, (str(tmp_path / "log"), 1)))
        except Exception as exc:        # noqa: BLE001 - collected for the assertion below
            errors.append(exc)
    threads = [threading.Thread(target=write) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert json.loads(target.read_text()) == {"value": 1}
    assert sorted(p.name for p in tmp_path.iterdir()) == ["log", "same.json"]
