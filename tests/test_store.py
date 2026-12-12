from pathlib import Path
from lab.env_fingerprint import collect_env_fingerprint
from lab.spec import SweepPoint, WorkloadSpec
from lab.store import RequestRecord, RunStatus, RunStore


def _dummy_point(run_id: str = "p00_abc123") -> SweepPoint:
    return SweepPoint(
        run_id=run_id,
        index=0,
        params={},
        merged_engine_args={},
        merged_workload=WorkloadSpec(prompt_len=128, output_len=64, num_requests=1, concurrency=1),
        model="Qwen/Qwen2.5-7B-Instruct-AWQ",
    )


def test_store_roundtrip_and_resume_rules(tmp_path: Path) -> None:
    store = RunStore(tmp_path / "results")
    env = collect_env_fingerprint(allow_missing_gpu=True)
    req = RequestRecord(
        request_id="r0",
        repeat_idx=0,
        prompt_tokens=128,
        output_tokens=64,
        start_mono_ns=100,
        first_token_mono_ns=200,
        end_mono_ns=500,
        ttft_ms=12.5,
        tpot_ms=5.8,
        e2e_ms=377.9,
    )

    # 1. Partial directory without status.json (e.g. SSH disconnect) -> must NOT skip
    partial = store.run_dir("B1", "p_partial")
    partial.mkdir(parents=True)
    (partial / "env.json").write_text("{}", encoding="utf-8")
    assert not store.should_skip_on_resume("B1", "p_partial")

    # 2. Throttled invalid run -> must NOT skip on resume
    store.write_run(
        "id: B1\n",
        "B1",
        _dummy_point("p_throttled"),
        env,
        [req],
        [],
        RunStatus(run_id="p_throttled", status="throttled", valid=False, throttled=True, error_message="thermal", repeats_completed=1),
    )
    assert not store.should_skip_on_resume("B1", "p_throttled")

    # 3. Valid "ok" run -> skipped on resume and Parquet readable
    ok_dir = store.write_run(
        "id: B1\n",
        "B1",
        _dummy_point("p_ok"),
        env,
        [req],
        [],
        RunStatus(run_id="p_ok", status="ok", valid=True, throttled=False, error_message=None, repeats_completed=1),
    )
    assert store.should_skip_on_resume("B1", "p_ok")
    assert store.read_requests_table(ok_dir).num_rows == 1

    # 4. Recorded "oom" boundary point -> treated as terminal observation and skipped on resume
    store.write_run(
        "id: A1\n",
        "A1",
        _dummy_point("p_oom"),
        env,
        [],
        [],
        RunStatus(run_id="p_oom", status="oom", valid=False, throttled=False, error_message="CUDA out of memory", repeats_completed=0),
    )
    assert store.should_skip_on_resume("A1", "p_oom")

    # 5. Recorded "error" run, missing Parquet artifact, or corrupt status.json -> must NOT skip
    store.write_run(
        "id: B1\n",
        "B1",
        _dummy_point("p_err"),
        env,
        [],
        [],
        RunStatus(run_id="p_err", status="error", valid=False, throttled=False, error_message="boom", repeats_completed=0),
    )
    assert not store.should_skip_on_resume("B1", "p_err")

    ok_missing = store.write_run(
        "id: B1\n",
        "B1",
        _dummy_point("p_missing_pq"),
        env,
        [req],
        [],
        RunStatus(run_id="p_missing_pq", status="ok", valid=True, throttled=False, error_message=None, repeats_completed=1),
    )
    (ok_missing / "requests.parquet").unlink()
    assert not store.should_skip_on_resume("B1", "p_missing_pq")

    corrupt_dir = store.run_dir("B1", "p_corrupt")
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "status.json").write_text("{not-json", encoding="utf-8")
    assert not store.should_skip_on_resume("B1", "p_corrupt")
