"""Hermetic self-tests for required CI verification gates.

The workflows are parsed with PyYAML rather than pattern-matched as text.
Text matching had made three guards in this file structurally incapable of
failing: an artifact-name regex that could only capture names it was meant to
reject, a ``-rs`` flag satisfied by a comment inside the same job, and a
check invocation that is a strict prefix of the ``--self-test`` line asserted
directly above it.

Parsing fixes two of those three classes:

* **Comment subsumption.** "This command is present" was satisfied by the
  prose explaining the command. Comments never reach an assertion now —
  neither YAML comments (the parser drops them) nor ``#`` lines inside a
  ``run:`` script (:func:`_step_commands` drops them).
* **Scope.** ``steps``/``uses``/``with``/``if``/``env``/``needs`` are read as
  structured values instead of being guessed at with a regex over a text
  block, so an assertion about one step can no longer be satisfied by an
  unrelated step that happens to share the job.

Parsing does **not** fix substring subsumption. After parsing, a step's
``run:`` is still a string, so ``assert "cmd" in run`` still matches any
longer line that merely contains ``cmd`` — which is exactly how deleting the
real ``check_source_quality.py`` invocation stayed green. Every command
assertion here therefore compares whole stripped logical lines for equality
(:func:`_assert_runs`, :func:`_step_running`) or exact argument tokens
(:func:`_tokens`), never ``in`` against a raw script.

PyYAML maps the YAML 1.1 key ``on`` to the boolean ``True``; the trigger table
is read as ``workflow[True]`` rather than avoiding the parser over it.

Every assertion in this module is only as good as the helper that derived what
it inspects: a helper that silently returns an empty list leaves each test
built on it green having examined nothing — the exact shape of the artifact
guard that died. The final section therefore self-tests the derivation helpers
against synthetic workflow text, in both directions (the shape is extracted
when present, and *not* extracted when absent or only mentioned in a comment),
following ``scripts/check_source_quality.py::_self_test``.

``import yaml`` below is deliberately unguarded. ``pytest.importorskip`` would
turn a missing dependency into a skip, and a skip counts as a pass both to
pytest and to the ``ci-success`` aggregate job — reintroducing the precise
failure mode this module exists to prevent. A missing PyYAML must be a hard
collection error. It is declared in the ``python-tests`` install step of
``.github/workflows/ci.yml``.
"""

from __future__ import annotations

from collections.abc import Iterator
import json
from pathlib import Path, PurePosixPath
import re
import shlex

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
CI_PATH = WORKFLOWS / "ci.yml"
#: The whole release pipeline — crates.io, both PyPI distributions, and the
#: tag — merged out of publish_crates.yml + build_wheels.yml +
#: build_cli_wheels.yml (2026-08-30). Those three carried three copies of the
#: version read, the already-published decision and the ci.yml poll; the guards
#: below now check one of each, and several of them exist specifically to keep
#: it that way.
RELEASE_PATH = WORKFLOWS / "release.yml"
SCHEDULED_PATH = WORKFLOWS / "scheduled.yml"

#: Jobs whose *existence* is a guarantee in its own right.
#:
#: This is deliberately not the aggregate-gate list — that one is derived (see
#: :func:`test_ci_success_needs_every_job_defined_in_ci_yml`), because a
#: hand-maintained copy of it reproduces the exact failure the `ci-success` job
#: was created to abolish. What a derivation *cannot* notice is a job deleted
#: from `ci.yml` outright: `ci-success` still needs every job that remains, so
#: the gate is truthfully complete while a specific guarantee has silently
#: disappeared. These names are the ones whose loss would be that.
REQUIRED_JOBS = {
    "docs",
    "rust-core-coverage",
    "source-quality",
    "rustsec-audit",
    "storage-parity",
    "disk-concurrency",
    "loom-session",
    "miri-loaders",
    "address-sanitizer",
    "dependency-maintenance",
    "scheduled-concurrency-stress",
    # Builds the published crates against fresh dependency resolves; the only
    # check that sees what a consumer without our lockfile gets.
    "fresh-resolve-build",
    "bolt-driver-conformance",
    "perf-regression",
    # The JVM binding's only CI home, and the only gate pinning the numeric
    # C-ABI status discriminants (AbiContractTest) — the cbindgen drift check
    # regenerates both sides, so a renumber slips past it. Its loss would be
    # exactly the silent guarantee-disappearance this set guards against.
    "kglite-java",
    # The Node addon's only CI home on push/PR (debug build, test-hooks suite).
    "kglite-node",
}


def _load_workflow(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"{path} did not parse as a YAML mapping"
    return data


CI = _load_workflow(CI_PATH)
#: The three heavy jobs (thread sanitizer, dependency maintenance, concurrency
#: stress) live in scheduled.yml, whose only triggers are the weekly cron and
#: manual dispatch — off every push and PR, but reachable on demand: a
#: schedule-only job that breaks is invisible until the next Monday, which is
#: how the thread sanitizer stayed red for five consecutive scheduled runs.
RELEASE = _load_workflow(RELEASE_PATH)
SCHEDULED = _load_workflow(SCHEDULED_PATH)


class _Job(dict):
    """A parsed workflow job that remembers what to call itself in a failure."""

    def __init__(self, label: str, data: dict) -> None:
        super().__init__(data)
        self.label = label


def _job(workflow: dict, workflow_name: str, name: str) -> _Job:
    jobs = workflow.get("jobs") or {}
    data = jobs.get(name)
    assert isinstance(data, dict), f"missing required job in {workflow_name}: {name}"
    return _Job(f"{workflow_name} `{name}`", data)


def _ci_job(name: str) -> _Job:
    return _job(CI, "ci.yml", name)


def _scheduled_job(name: str) -> _Job:
    return _job(SCHEDULED, "scheduled.yml", name)


def _release_job(name: str) -> _Job:
    return _job(RELEASE, "release.yml", name)


def _steps(job: dict) -> list[dict]:
    steps = job.get("steps") or []
    assert isinstance(steps, list), "job `steps` is not a list"
    return [step for step in steps if isinstance(step, dict)]


def _steps_using(job: dict, action_prefix: str) -> list[dict]:
    """Every step whose ``uses:`` starts with ``action_prefix``.

    Action versions are matched by prefix on purpose (``actions/setup-node@``,
    not ``@v7``): what these tests guard is that an action runs at all, and
    pinning the major here turned routine action bumps into failures with
    nothing wrong behind them.
    """
    return [step for step in _steps(job) if str(step.get("uses", "")).startswith(action_prefix)]


def _logical_lines(script: str) -> Iterator[str]:
    """Yield whole shell commands from a ``run:`` script.

    Comment lines are dropped, backslash continuations are joined, and runs of
    whitespace collapse to a single space — so a command wrapped across four
    lines compares as the one command it is, and the prose above a command can
    never stand in for the command itself.
    """
    buffered = ""
    for raw in script.splitlines():
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.endswith("\\"):
            buffered += stripped[:-1] + " "
            continue
        yield " ".join((buffered + stripped).split())
        buffered = ""
    if buffered.strip():
        yield " ".join(buffered.split())


def _step_commands(step: dict) -> list[str]:
    run = step.get("run")
    if not isinstance(run, str):
        return []
    return list(_logical_lines(run))


def _command_lines(job: dict) -> list[str]:
    return [line for step in _steps(job) for line in _step_commands(step)]


def _assert_runs(job: _Job, command: str) -> None:
    """Assert the job runs ``command`` as a command of its own.

    Whole-line equality, never containment: a substring check is satisfied by
    any longer line that merely contains the command, which is how
    ``python scripts/check_source_quality.py`` was "verified" by the
    ``--self-test`` line above it while the real check could be deleted.
    """
    lines = _command_lines(job)
    assert command in lines, (
        f"{job.label} does not run `{command}` as a command of its own.\nCommands it does run:\n  " + "\n  ".join(lines)
    )


def _step_running(job: _Job, command: str) -> dict:
    """The single step whose script contains ``command`` as a whole line."""
    matches = [step for step in _steps(job) if command in _step_commands(step)]
    assert len(matches) == 1, f"{job.label} runs `{command}` in {len(matches)} steps, expected exactly 1"
    return matches[0]


def _tokens(line: str) -> list[str]:
    """Shell-split a command line into exact argument tokens.

    Token equality is what makes flag and path assertions honest: ``-rs`` as a
    token cannot be satisfied by ``-rs`` inside a longer word, and
    ``tests/test_stress.py`` cannot be satisfied by
    ``tests/test_session_stress.py``.
    """
    try:
        return shlex.split(line, comments=False)
    except ValueError:
        return line.split()


def _command_tokens(job: dict) -> list[str]:
    return [token for line in _command_lines(job) for token in _tokens(line)]


_ENV_ASSIGNMENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")


def _pytest_invocations(job: dict) -> list[list[str]]:
    """Argument tokens for every pytest invocation among the job's commands.

    Covers `pytest …`, `.venv/bin/pytest …`, `python -m pytest …`, and any of
    those behind leading `VAR=value` environment assignments.
    """
    invocations: list[list[str]] = []
    for line in _command_lines(job):
        tokens = _tokens(line)
        while tokens and _ENV_ASSIGNMENT.match(tokens[0]):
            tokens = tokens[1:]
        if not tokens:
            continue
        if PurePosixPath(tokens[0]).name in {"pytest", "pytest.exe"}:
            invocations.append(tokens[1:])
        elif tokens[1:3] == ["-m", "pytest"]:
            invocations.append(tokens[3:])
    return invocations


def _markers(args: list[str]) -> list[str]:
    """The marker expressions a pytest invocation selects with ``-m``."""
    return [args[index + 1] for index, arg in enumerate(args[:-1]) if arg == "-m"]


def test_ci_success_needs_every_job_defined_in_ci_yml() -> None:
    """`ci-success` must depend on every job the workflow defines.

    Derived from `ci.yml`, never listed here. `ci-success` exists precisely
    because a hand-maintained allowlist of jobs let 0.11.6 ship while the
    free-threading job was red — and its own `needs:` is hand-maintained, so
    guarding it with a second hand-maintained list in this file reproduced the
    same shape one layer up: a job added to `ci.yml` and forgotten in `needs`
    was gated by nothing, and nothing noticed.

    `skipped` stays a pass in the aggregate's shell on purpose — the
    dedup-gated jobs skip when the exact SHA is already PR-green (see
    test_dedup_gates_are_consistent). That is a recorded trade-off, not
    something this test may tighten.
    """
    jobs = set(CI["jobs"])
    assert len(jobs) > 1, "ci.yml defines no jobs — the derivation is broken"

    ci_success = _ci_job("ci-success")
    needs = set(ci_success["needs"])

    missing = jobs - needs - {"ci-success"}
    assert not missing, (
        f"ci.yml job(s) {sorted(missing)} are not in ci-success.needs, so nothing gates them. "
        "Every job in the file must be aggregated — add them to `needs:`."
    )

    unknown = needs - jobs
    assert not unknown, f"ci-success needs job(s) that ci.yml does not define: {sorted(unknown)}"
    assert "ci-success" not in needs, "ci-success cannot depend on itself"


def test_required_verification_jobs_still_exist() -> None:
    """Deleting a job outright leaves the derivation above green.

    `ci-success` needing every *remaining* job stays true when a job is removed
    from `ci.yml`, so the aggregate gate reports honestly while the guarantee
    is gone. These names are checked for existence for that reason only — their
    aggregation is the derivation's job, not this one's.
    """
    scheduled_owned = {"dependency-maintenance", "scheduled-concurrency-stress", "fresh-resolve-build"}
    for name in sorted(REQUIRED_JOBS):
        (_scheduled_job if name in scheduled_owned else _ci_job)(name)


def test_ci_success_actually_fails_when_a_dependency_does() -> None:
    """The aggregate gate's own body must be able to go red.

    It is the single check both publish workflows wait on, and it runs under
    `if: always()` — so if its script stopped reading `needs.*.result`, or
    stopped exiting non-zero, every downstream release gate would pass on a
    workflow full of failures without anything else changing.
    """
    ci_success = _ci_job("ci-success")
    assert ci_success["if"] == "always()", (
        "ci-success must run under `always()`; otherwise a failed dependency skips it "
        "and there is no definitive check for the publish workflows to wait on"
    )
    _assert_runs(ci_success, "results=\"${{ join(needs.*.result, ',') }}\"")
    _assert_runs(ci_success, "*,failure,* | *,cancelled,*)")
    _assert_runs(ci_success, "exit 1")


def test_storage_and_disk_jobs_run_bounded_regression_targets() -> None:
    parity = _ci_job("storage-parity")
    parity_runs = _pytest_invocations(parity)
    assert len(parity_runs) == 1, "storage-parity should run exactly one pytest invocation"
    parity_args = parity_runs[0]
    assert _markers(parity_args) == ["parity"]
    assert parity_args[parity_args.index("-p") + 1] == "scripts.parity_ownership"
    assert parity_args[parity_args.index("--parity-owner") + 1] == "storage-parity"
    for target in (
        "tests/test_community_detection.py",
        "tests/test_cypher_scalar_storage_golden.py",
        "tests/test_edge_cases_parity.py",
        "tests/test_storage_parity.py",
        "tests/test_phase1_parity.py",
        "tests/test_phase2_parity.py",
        "tests/test_phase3_parity.py",
        "tests/test_phase4_parity.py",
        "tests/test_phase5_parity.py::test_graph_copy_cow_correctness_memory",
        "tests/test_phase5_parity.py::test_graph_copy_cow_correctness_mapped",
        "tests/test_valid_time_oracle.py",
    ):
        assert target in parity_args, f"storage-parity does not run {target}"

    disk = _ci_job("disk-concurrency")
    disk_args = [arg for invocation in _pytest_invocations(disk) for arg in invocation]
    assert disk_args, "disk-concurrency runs no pytest invocation"
    for node_id in (
        "tests/test_concurrency.py::TestConcurrentReads::test_concurrent_disk_reads_keep_materialized_nodes_alive",
        "tests/test_disk_mutation_roundtrip.py::test_disk_writer_lease_is_enforced_across_processes",
        "tests/test_session.py::test_disk_session_reuses_writer_lineage_and_composes",
    ):
        assert node_id in disk_args, f"disk-concurrency does not run {node_id}"


def test_python_job_builds_the_measured_release_extension() -> None:
    python_tests = _ci_job("python-tests")
    _assert_runs(python_tests, "maturin build --release --out /tmp/kglite-binary-size-wheel")
    _assert_runs(python_tests, "cargo build --release -p kglite-mcp-server -p kglite-bolt-server")


def test_free_threading_uses_the_pyo3_supported_python() -> None:
    free_threading = _ci_job("free-threading")
    versions = [
        step.get("with", {}).get("python-version") for step in _steps_using(free_threading, "actions/setup-python@")
    ]
    assert versions == ["${{ matrix.python-version }}"], versions
    matrix = free_threading["strategy"]["matrix"]["python-version"]
    assert matrix == ["3.14t", "3.15t"], f"free-threading covers {matrix}, expected the PyO3-supported 3.14t and 3.15t"


def test_linux_perf_gate_uses_isolated_released_wheel_reference() -> None:
    perf = _ci_job("perf-regression")
    tokens = _command_tokens(perf)

    # The reference is a published wheel installed by version — never a source
    # build of another revision. `--only-binary=:all:` is what enforces that.
    _assert_runs(
        perf,
        'python -m pip download --only-binary=:all: --no-deps "kglite==$REFERENCE_VERSION" '
        '--dest "$RUNNER_TEMP/reference-wheel"',
    )
    assert perf["env"]["REFERENCE_VERSION"] == "0.13.2"

    # Reference, candidate, and the single retry recapture — each on the frozen
    # core harness, each selecting the benchmark marker, each writing its own
    # JSON so the evidence artifact can carry all of them.
    # The fourth invocation is the relationship-embedding ratio step, guarded
    # by test_perf_gate_runs_the_relationship_embedding_ratio_guards.
    # The fifth is the Bolt server ratio step, guarded by
    # test_perf_gate_runs_the_bolt_server_ratio_guards.
    benchmark_runs = [
        args
        for args in _pytest_invocations(perf)
        if "test_bench_edge_embeddings.py" not in args
        and "test_bench_bolt_gate.py" not in args
        and "test_bench_write_path_guards.py" not in args
    ]
    assert len(benchmark_runs) == 3, f"perf-regression runs {len(benchmark_runs)} core captures, expected 3"
    for args in benchmark_runs:
        assert "test_bench_core.py" in args
        assert _markers(args) == ["benchmark"]
        assert [arg for arg in args if arg.startswith("--benchmark-json=")], f"capture without --benchmark-json: {args}"

    _assert_runs(perf, "sleep 30")
    # Leg 1 is the only verdict: the candidate against the 0.13.2 wheel
    # benchmarked in this same job. Leg 2 (`current.linux.json`, 0.13.2
    # captures promoted from other runners) measures runner-to-runner spread,
    # not the code; it caused 6 of 14 red verdicts over 90 replayed artifacts,
    # all runner effects, so it is printed and must never decide the job.
    gate = (
        'python scripts/compare_bench.py .bench-reference-0.13.2.json "$1" '
        "--metric min --threshold 20 --require-exact-set "
        "--threshold-overrides scripts/perf_threshold_overrides.json"
    )
    record = (
        'python scripts/compare_bench.py tests/benchmarks/baselines/current.linux.json "$1" '
        "--metric min --threshold 30 --require-exact-set "
        '|| echo "::notice::The non-gating comparison against current.linux.json flagged cells; '
        'leg 1 decides the job."'
    )
    _assert_runs(perf, gate)
    _assert_runs(perf, record)
    step = _step_running(perf, gate)
    commands = _step_commands(step)
    # The only comparison against the committed record is the `||`-guarded
    # line, so no other line can turn it back into a verdict.
    record_lines = [line for line in commands if "compare_bench.py" in line and "current.linux.json" in line]
    assert record_lines == [record], record_lines
    assert sum("compare_bench.py" in line for line in _command_lines(perf)) == 2
    assert tokens.count("--require-exact-set") == 2
    assert tokens.count("--threshold") == 2

    # Retry-once contract: a first-capture regression verdict triggers exactly
    # one recapture; only a repeated leg-1 failure is red, so the step's last
    # command is the leg-1 gate on the recapture.
    _assert_runs(perf, "if gate .bench-candidate.json; then")
    assert commands[-1] == "gate .bench-candidate-retry.json", commands[-1]
    assert "continue-on-error" not in step

    assert "scripts/benchmark_provenance.py" in tokens

    # Evidence upload. `include-hidden-files` is the load-bearing setting (the
    # captures are dotfiles and would silently not upload without it) and
    # `if: always()` is what makes the evidence survive a failed verdict — both
    # asserted on the upload step itself, not merely somewhere in the job.
    uploads = _steps_using(perf, "actions/upload-artifact@")
    assert len(uploads) == 1, "perf-regression should upload exactly one evidence artifact"
    upload = uploads[0]
    assert upload["with"]["include-hidden-files"] is True
    assert upload["if"] == "always()"


EDGE_RATIO_COMMAND = '"$GITHUB_WORKSPACE/.venv/bin/python" -m pytest test_bench_edge_embeddings.py -m benchmark'


def test_perf_gate_runs_the_relationship_embedding_ratio_guards() -> None:
    """The relationship-embedding cells must run, blocking, on the candidate.

    They cannot join the core harness (the 0.13.2 reference has no
    `db.relationship_embeddings.*`), so their own ratio guards against
    same-process node twins are the only gate they have. A step that is
    absent, tolerated, or run from inside the checkout (where the repo's
    `kglite/` package shadows the installed candidate) gates nothing.
    """
    perf = _ci_job("perf-regression")
    assert "continue-on-error" not in perf, "a job-level continue-on-error makes every step here decorative"
    _assert_runs(
        perf,
        "cp tests/benchmarks/test_bench_edge_embeddings.py "
        '"$RUNNER_TEMP/kglite-edge-harness/test_bench_edge_embeddings.py"',
    )
    step = _step_running(perf, EDGE_RATIO_COMMAND)
    assert "continue-on-error" not in step, "the ratio step must be able to fail the job"
    assert "if" not in step, f"the ratio step runs conditionally: {step.get('if')!r}"
    assert step.get("working-directory") == "${{ runner.temp }}/kglite-edge-harness"
    assert (step.get("env") or {}).get("PYTHONPATH") == ""
    edge_runs = [args for args in _pytest_invocations(perf) if "test_bench_edge_embeddings.py" in args]
    assert len(edge_runs) == 1, f"expected exactly one relationship-embedding run, found {len(edge_runs)}"


WRITE_RATIO_COMMAND = '"$GITHUB_WORKSPACE/.venv/bin/python" -m pytest test_bench_write_path_guards.py -m benchmark -s'


def test_perf_gate_runs_the_write_path_ratio_guards() -> None:
    """The write-path guards must run, blocking, on the candidate wheel.

    They compare against same-process controls because the 0.13.2 reference
    predates the wins they guard. A step that is absent, tolerated, or run from
    inside the checkout gates nothing.
    """
    perf = _ci_job("perf-regression")
    assert "continue-on-error" not in perf
    _assert_runs(
        perf,
        "cp tests/benchmarks/test_bench_write_path_guards.py "
        '"$RUNNER_TEMP/kglite-write-harness/test_bench_write_path_guards.py"',
    )
    step = _step_running(perf, WRITE_RATIO_COMMAND)
    assert "continue-on-error" not in step
    assert "if" not in step, f"the write-path step runs conditionally: {step.get('if')!r}"
    assert step.get("working-directory") == "${{ runner.temp }}/kglite-write-harness"
    assert (step.get("env") or {}).get("PYTHONPATH") == ""
    runs = [args for args in _pytest_invocations(perf) if "test_bench_write_path_guards.py" in args]
    assert len(runs) == 1, f"expected exactly one write-path run, found {len(runs)}"
    assert _markers(runs[0]) == ["benchmark"]


BOLT_RATIO_COMMAND = '"$GITHUB_WORKSPACE/.venv/bin/python" -m pytest test_bench_bolt_gate.py -m benchmark -s'


def test_perf_gate_runs_the_bolt_server_ratio_guards() -> None:
    """The Bolt server cells must run, blocking, on a release-built server.

    The server has no reference wheel, so its ratio guards against same-process
    controls are the only gate it has. The step must run from outside the
    checkout (the repo's `kglite/` would shadow the candidate wheel), against a
    server built in release mode, and must be able to fail the job.
    """
    perf = _ci_job("perf-regression")
    assert "continue-on-error" not in perf, "a job-level continue-on-error makes every step here decorative"
    _assert_runs(perf, "cargo build --release -p kglite-bolt-server")
    for source in (
        "tests/benchmarks/test_bench_bolt_gate.py",
        "tests/benchmarks/bolt_rawclient.rs",
        "tests/bolt_raw.py",
    ):
        _assert_runs(perf, f'cp {source} "$RUNNER_TEMP/kglite-bolt-harness/"')
    step = _step_running(perf, BOLT_RATIO_COMMAND)
    assert "continue-on-error" not in step, "the Bolt ratio step must be able to fail the job"
    assert "if" not in step, f"the Bolt ratio step runs conditionally: {step.get('if')!r}"
    assert step.get("working-directory") == "${{ runner.temp }}/kglite-bolt-harness"
    env = step.get("env") or {}
    assert env.get("PYTHONPATH") == ""
    assert env.get("KGLITE_BOLT_SERVER") == "${{ github.workspace }}/target/release/kglite-bolt-server"
    runs = [args for args in _pytest_invocations(perf) if "test_bench_bolt_gate.py" in args]
    assert len(runs) == 1, f"expected exactly one Bolt ratio run, found {len(runs)}"
    assert _markers(runs[0]) == ["benchmark"]


def test_loom_and_unsafe_jobs_use_the_intended_commands() -> None:
    loom = _ci_job("loom-session")
    _assert_runs(loom, 'RUSTFLAGS="--cfg loom" cargo test -p kglite --test loom_session')

    miri_filters = (
        "packed_primitives_decode_from_misaligned_little_endian_bytes",
        "parse_line_borrowed_uri_boundaries_are_valid",
        "parse_line_preserves_utf8_literal_boundaries",
        "graph::storage::record_ref",
    )
    miri = _ci_job("miri-loaders")
    for test_name in miri_filters:
        _assert_runs(miri, f"cargo miri test -p kglite --lib {test_name}")

    asan_filters = (
        "packed_primitives_decode_from_misaligned_little_endian_bytes",
        "a_disk_node_record_survives_later_reads_and_queries",
    )
    asan = _ci_job("address-sanitizer")
    for test_name in asan_filters:
        asan_step = _step_running(
            asan,
            f"cargo test -p kglite --lib --target x86_64-unknown-linux-gnu {test_name}",
        )
        assert asan_step["env"]["RUSTFLAGS"] == "-Zsanitizer=address"

    # A name filter that matches nothing passes with "running 0 tests": the
    # ASan job ran its arena test that way after the test was deleted.
    for test_name in {*miri_filters, *asan_filters}:
        assert _kglite_test_filter_matches(test_name), f"no kglite test or module matches `{test_name}`"


def _kglite_test_filter_matches(test_filter: str) -> bool:
    """Whether a `cargo test` name filter selects something in the kglite crate:
    a module path (`a::b`) that exists as a source file, or a test fn name."""
    src = REPO_ROOT / "crates/kglite/src"
    if "::" in test_filter:
        module = src.joinpath(*test_filter.split("::"))
        return module.with_suffix(".rs").is_file() or (module / "mod.rs").is_file()
    fn_def = re.compile(rf"\bfn {re.escape(test_filter)}\s*\(")
    return any(fn_def.search(path.read_text(encoding="utf-8")) for path in src.rglob("*.rs"))


def test_heavy_thread_sanitizer_is_scheduled_only() -> None:
    scheduled = _scheduled_job("scheduled-thread-sanitizer")
    tsan_steps = [step for step in _steps(scheduled) if step.get("env", {}).get("RUSTFLAGS") == "-Zsanitizer=thread"]
    assert tsan_steps, "scheduled-thread-sanitizer runs no step under -Zsanitizer=thread"
    # PyYAML resolves the YAML 1.1 key `on` to the boolean True.
    triggers = set(SCHEDULED[True])
    assert "schedule" in triggers, "scheduled.yml has no schedule trigger, so the heavy jobs never run"
    assert "workflow_dispatch" in triggers, (
        "scheduled.yml has no workflow_dispatch trigger, so a fix to a heavy job cannot be verified "
        "until the next scheduled run"
    )
    assert triggers <= {"schedule", "workflow_dispatch"}, (
        "scheduled.yml gained a push/PR trigger — the heavy jobs belong off the per-PR critical path"
    )


def test_thread_sanitizer_covers_the_parallel_runtime():
    """TSan's selection is substring filters, and the parallel Cypher runtime's
    tests do not live under `graph::session`.

    The parallel runtime fans a shared `&DirGraph` across rayon workers, so its
    tests are precisely the ones a thread sanitizer exists to run. A filter
    that silently misses them leaves the job green while checking none of it.
    """
    tsan = _scheduled_job("scheduled-thread-sanitizer")
    runs = " ".join(step.get("run", "") for step in tsan["steps"])
    for module_filter in ("graph::session", "graph::parallel", "executor::tests::parallel"):
        assert module_filter in runs, (
            f"ThreadSanitizer does not run `{module_filter}` — its `cargo test` "
            "filters are substrings of the full test path, so a module it does "
            "not name is not covered."
        )


def test_thread_sanitizer_builds_the_standard_library_from_source() -> None:
    """TSan is ABI-changing, so a precompiled std makes the job un-compilable.

    Without `-Zbuild-std` (and the `rust-src` component it needs) rustc rejects
    the build outright — "mixing `-Zsanitizer` will cause an ABI mismatch" —
    which is how this job managed to be red on every scheduled run from the day
    it was added. `-Cunsafe-allow-abi-mismatch` would make it compile again
    against an uninstrumented std, i.e. green without observing the
    synchronisation it exists to check, so it is rejected here too.
    """
    scheduled = _scheduled_job("scheduled-thread-sanitizer")
    toolchains = _steps_using(scheduled, "dtolnay/rust-toolchain@")
    assert toolchains, "scheduled-thread-sanitizer installs no toolchain"
    components = {c.strip() for step in toolchains for c in step.get("with", {}).get("components", "").split(",")}
    assert "rust-src" in components, "-Zbuild-std needs the rust-src component"

    tsan_steps = [step for step in _steps(scheduled) if step.get("env", {}).get("RUSTFLAGS") == "-Zsanitizer=thread"]
    for step in tsan_steps:
        assert "-Zbuild-std" in step["run"], f"TSan step does not rebuild std: {step['run']!r}"
    job_text = json.dumps(scheduled)
    assert "unsafe-allow-abi-mismatch" not in job_text, "the ABI-mismatch error must be fixed, not silenced"


def test_live_github_smoke_requires_explicit_opt_in() -> None:
    smoke = (REPO_ROOT / "tests" / "test_mcp_server_smoke.py").read_text(encoding="utf-8")
    assert 'os.environ.get("KGLITE_GITHUB_INTEGRATION") == "1"' in smoke
    assert "and GITHUB_TOKEN is not None" in smoke
    assert smoke.count("not _github_live_enabled()") == 2


def test_docs_job_checks_generated_facts_and_warnings() -> None:
    docs = _ci_job("docs")
    _assert_runs(docs, "python scripts/render_docs_facts.py --check")
    _assert_runs(docs, "sphinx-build -W --keep-going -b html docs docs/_build/html")
    assert "myst.xref_missing" not in (REPO_ROOT / "docs" / "conf.py").read_text(encoding="utf-8")


def test_source_quality_runs_once_in_its_own_required_job() -> None:
    source_quality = _ci_job("source-quality")
    # The self-test line and the real check differ only by a suffix, so these
    # must be whole-line matches: under containment, deleting the real check
    # left this test green on the `--self-test` line above it.
    for command in (
        "python scripts/check_source_quality.py --self-test",
        "python scripts/check_source_quality.py",
        "python scripts/check_lint_allowances.py --self-test",
        "python scripts/check_lint_allowances.py",
        "python scripts/check_rustsec_advisories.py --policy-only",
    ):
        _assert_runs(source_quality, command)

    python_commands = _command_lines(_ci_job("python-tests"))
    for script in ("check_source_quality.py", "check_lint_allowances.py"):
        duplicated = [line for line in python_commands if script in line]
        assert not duplicated, f"python-tests re-runs {script}: {duplicated}"


def test_rustsec_audit_is_required_and_pinned() -> None:
    audit = _ci_job("rustsec-audit")
    assert "if" not in audit, "the required RustSec audit must run on every event, not behind a condition"
    tools = [step.get("with", {}).get("tool") for step in _steps_using(audit, "taiki-e/install-action@")]
    assert tools == ["cargo-audit@0.22.2"], f"rustsec-audit installs {tools}, expected the pinned cargo-audit"
    _assert_runs(audit, "python scripts/check_rustsec_advisories.py")
    assert "--policy-only" not in _command_tokens(audit), "the required audit must not run in policy-only mode"
    assert "rustsec-audit" in _ci_job("ci-success")["needs"]


def test_every_ci_job_has_a_wall_clock_timeout() -> None:
    jobs = CI["jobs"]
    assert jobs
    for name, job in jobs.items():
        if "uses" in job:
            # A job that calls a reusable workflow cannot carry a timeout of its
            # own; the called workflow's jobs must.
            called = yaml.safe_load((REPO_ROOT / job["uses"]).read_text(encoding="utf-8"))
            for called_name, called_job in called["jobs"].items():
                assert "timeout-minutes" in called_job, f"{job['uses']} job has no timeout: {called_name}"
            continue
        assert "timeout-minutes" in job, f"CI job has no timeout: {name}"


def test_scheduled_dependency_maintenance_is_report_first() -> None:
    dependabot = yaml.safe_load((REPO_ROOT / ".github" / "dependabot.yml").read_text(encoding="utf-8"))
    cargo = [update for update in dependabot["updates"] if update.get("package-ecosystem") == "cargo"]
    assert len(cargo) == 1, "expected exactly one cargo dependabot policy"
    cargo_policy = cargo[0]
    assert "ignore" not in cargo_policy, "the cargo policy silences updates with an `ignore` list"
    groups = cargo_policy["groups"]
    assert len(groups) == 1
    (group,) = groups.values()
    assert "ignore" not in group
    assert group["update-types"] == ["minor", "patch"], "grouped cargo updates must exclude majors"

    maintenance = _scheduled_job("dependency-maintenance")
    tools = [step.get("with", {}).get("tool") for step in _steps_using(maintenance, "taiki-e/install-action@")]
    assert tools == ["cargo-audit@0.22.2"]
    # Report-first: the two report steps tolerate failure, the policy check does
    # not — asserted per step rather than by counting the flag across the job.
    assert _step_running(maintenance, "cargo update --dry-run").get("continue-on-error") is True
    assert _step_running(maintenance, "python scripts/check_rustsec_advisories.py").get("continue-on-error") is True
    assert (
        _step_running(maintenance, "python scripts/check_rustsec_advisories.py --policy-only").get("continue-on-error")
        is None
    )
    tolerated = [step for step in _steps(maintenance) if step.get("continue-on-error") is True]
    assert len(tolerated) == 2, "only the two report steps may tolerate failure"


def test_scheduled_stress_is_bounded_and_excludes_large_runner_case() -> None:
    stress = _scheduled_job("scheduled-concurrency-stress")
    invocations = _pytest_invocations(stress)
    assert len(invocations) == 2, f"scheduled stress runs {len(invocations)} pytest invocations, expected 2"
    for target, marker in (
        ("tests/test_session_stress.py", "stress"),
        ("tests/test_bolt_server_concurrency.py", "bolt_stress"),
    ):
        matching = [args for args in invocations if target in args]
        assert len(matching) == 1, f"scheduled stress does not run {target} exactly once"
        assert _markers(matching[0]) == [marker], f"{target} is not bounded to the {marker} marker"
    assert "tests/test_stress.py" not in _command_tokens(stress), "the large-runner suite must stay out of CI"
    large = (REPO_ROOT / "tests" / "test_stress.py").read_text(encoding="utf-8")
    assert "manual/large-runner" in large


def test_python_matrix_leaves_external_drivers_to_the_conformance_job() -> None:
    invocations = [
        args for args in _pytest_invocations(_ci_job("python-tests")) if _markers(args) == ["bolt and not benchmark"]
    ]
    assert len(invocations) == 1, "the Python matrix must retain its Bolt behavior suite"
    assert "--ignore=tests/test_bolt_driver_conformance.py" in invocations[0], (
        "external driver downloads must run only in their dedicated, cached conformance job"
    )


def test_bolt_driver_conformance_installs_both_toolchains() -> None:
    """The suites skip when their toolchain is missing, which is right locally
    and useless in CI — a runner without a JDK would report green while never
    executing the Java driver at all. So CI must install both, and `-rs` must
    stay on the conformance invocation so any skip is visible in the log rather
    than silent."""
    job = _ci_job("bolt-driver-conformance")
    java = _steps_using(job, "actions/setup-java@")
    assert len(java) == 1, "bolt-driver-conformance does not set up a JDK"
    assert java[0]["with"]["distribution"] == "temurin"
    assert _steps_using(job, "actions/setup-node@"), "bolt-driver-conformance does not set up Node"
    _assert_runs(job, "cargo build --release -p kglite-bolt-server")

    conformance = [args for args in _pytest_invocations(job) if "tests/test_bolt_driver_conformance.py" in args]
    assert len(conformance) == 1, "expected exactly one conformance pytest invocation"
    args = conformance[0]
    assert _markers(args) == ["bolt"]
    # Asserted as a token of the invocation itself. As a substring of the job
    # text this passed on the `-rs` in the comment above the command, so the
    # flag could be dropped and a silent all-skipped run would read as green.
    assert "-rs" in args, "the conformance run does not pass -rs, so skips would be invisible"


def test_bolt_conformance_outage_classification_cannot_be_swallowed() -> None:
    """`assert_conformance_ran.py` distinguishes an infrastructure outage (exit
    2) from a product failure (exit 1) — both red, and neither may be tolerated
    into green.

    The distinction is only safe while the step that reports it can still fail
    the job. `continue-on-error` at either the step or the *job* level would
    make it decorative: the annotation would still print and the run would go
    green having tested no driver at all. That is the shape this whole job
    exists to prevent, so it is asserted rather than assumed.
    """
    job = _ci_job("bolt-driver-conformance")
    command = "python scripts/assert_conformance_ran.py conformance.xml"
    _assert_runs(job, command)
    assert _step_running(job, command).get("continue-on-error") is None, (
        "the conformance assertion tolerates failure — an outage or a skipped suite would read as green"
    )
    assert job.get("continue-on-error") is None, (
        "bolt-driver-conformance tolerates failure at the job level, which makes every gate inside it decorative"
    )
    tolerated = [step for step in _steps(job) if step.get("continue-on-error") is True]
    assert tolerated == [], "no step in the conformance job may tolerate failure"


def test_kglite_java_leg_is_a_blocking_gate() -> None:
    """The JVM binding leg must build both bindings and run its suites as a gate.

    This job is the only CI home of the Java wrapper, and its
    AbiContractTest is the only gate pinning the numeric C-ABI status
    discriminants (the cbindgen drift check regenerates both sides, so a
    renumber passes it). The cross-binding parity suite additionally proves a
    store written by one binding scores identically through the other, which
    needs both bindings live in the one job. If any of that stopped running —
    or the job were made unable to fail — a discriminant renumber or an
    encoding divergence would ship green.
    """
    job = _ci_job("kglite-java")

    # Both toolchains are set up: a JDK for the JVM suite, Gradle to build it,
    # and Python for the parity leg's other binding.
    assert _steps_using(job, "actions/setup-java@"), "kglite-java sets up no JDK"
    assert _steps_using(job, "gradle/actions/setup-gradle@"), "kglite-java sets up no Gradle"
    assert _steps_using(job, "actions/setup-python@"), "kglite-java sets up no Python"

    # The native library both bindings load, then the JVM suite (which includes
    # AbiContractTest and compiles the parity harness classes).
    _assert_runs(job, "cargo build -p kglite-c --features rdf")
    jvm_step = _step_running(job, "gradle -p kglite-java build")
    assert jvm_step.get("env", {}).get("KGLITE_JAVA_REQUIRE_RDF") == "1", (
        "the JVM suite does not require RDF — a native built without `rdf` would skip its RDF tests"
    )

    # The cross-binding parity pytest, run as a required leg (KGLITE_JAVA_PARITY
    # turns a missing toolchain into a failure, not a silent skip).
    parity = [args for args in _pytest_invocations(job) if "tests/test_java_python_embedding_parity.py" in args]
    assert len(parity) == 1, "kglite-java does not run the cross-binding parity suite exactly once"
    parity_step = _step_running(job, ".venv/bin/pytest tests/test_java_python_embedding_parity.py -v --tb=short")
    assert parity_step.get("env", {}).get("KGLITE_JAVA_PARITY") == "1", (
        "the parity suite is not marked required — without KGLITE_JAVA_PARITY=1 a missing "
        "toolchain would skip it, and a skip is a pass"
    )

    # A gate that cannot fail is not a gate: neither the job nor any step may
    # tolerate failure.
    assert job.get("continue-on-error") is None, (
        "kglite-java tolerates failure at the job level, making every gate inside it decorative"
    )
    tolerated = [step for step in _steps(job) if step.get("continue-on-error") is True]
    assert tolerated == [], "no step in the kglite-java job may tolerate failure"

    # And it is aggregated into the single gate the publish workflows wait on.
    assert "kglite-java" in _ci_job("ci-success")["needs"]


# --- the publish workflows --------------------------------------------------
# This file guarded ci.yml only, so the publish workflows — the ones that
# actually decide what reaches PyPI and crates.io — had no local gate at all.
# That is the same shape as the gap that let an action-major bump fail the
# whole Python matrix: `make gate` runs no Python tests, so a workflow edit is
# unverified until CI.
#
# Everything guarded below is a property whose failure is *silent*: the run
# still goes green, and what is missing is an artifact, a wheel, or a publish
# that simply never happened. Loud failures (a build that errors, a `cargo
# publish` that rejects a duplicate) need no guard here — they announce
# themselves.

#: The two PyPI publish legs: `(publish job, the artifact-name prefix it
#: downloads, the producers it is allowed to lose)`. The producer *set* is
#: derived from the prefix rather than listed here on purpose — a build job
#: whose wheels the publish would collect must be gated on it, and a
#: hand-written list is exactly the thing that stops noticing a new one.
PYPI_LEGS = [
    pytest.param("publish-pypi", "wheels-", {"wheels-linux-arm"}, id="kglite_wheels"),
    pytest.param("publish-pypi-cli", "cli-wheels-", {"cli-linux-arm"}, id="cli_wheels"),
]

#: Every job that ships something irreversible. `tag-release` is deliberately
#: not in here: it is the job that must not run unless all of these did.
PUBLISH_JOBS = ("publish-crates", "publish-pypi", "publish-pypi-cli")

#: Artifact producers a `publish` job deliberately does NOT require to
#: succeed. Each is a conscious "this platform may silently not ship"
#: decision, not an oversight — cross-compiled aarch64 wheels are fragile and
#: were judged not worth blocking a release over. Both are marked
#: `continue-on-error` at *job* level, which makes them structurally unable to
#: fail; the reason and the compensating check are recorded in
#: `.github/workflows/doctrine-allowlist.txt`.
BEST_EFFORT_PRODUCERS = {leg.values[0]: leg.values[2] for leg in PYPI_LEGS}


def _upload_steps(workflow: dict) -> list[tuple[str, dict]]:
    """``(job name, step)`` for every ``upload-artifact`` step in ``workflow``."""
    return [
        (job_name, step)
        for job_name, job in (workflow.get("jobs") or {}).items()
        for step in _steps_using(job, "actions/upload-artifact@")
    ]


def _uploaded_artifacts(workflow: dict) -> list[tuple[str, str | None]]:
    """``(job name, declared artifact name)`` for every upload step in ``workflow``.

    The name is returned exactly as declared, including the two shapes the
    regex this replaced could not see: a ``${{ }}`` template (which may contain
    spaces), and ``None`` when the step omits ``name:`` altogether — that
    upload lands under the default name ``artifact``, which no ``wheels-*``
    pattern matches. Both are *found* here and judged by the caller; a
    derivation that silently skipped them is how the old guard came to inspect
    nothing.
    """
    return [(job_name, (step.get("with") or {}).get("name")) for job_name, step in _upload_steps(workflow)]


def _artifact_producers(workflow: dict) -> set[str]:
    producers = {job_name for job_name, _ in _uploaded_artifacts(workflow)}
    assert producers, "no artifact-producing jobs found — the scan is broken"
    return producers


def _producers_for(prefix: str) -> set[str]:
    """Jobs uploading an artifact whose name a leg's download pattern collects."""
    producers = {job for job, name in _uploaded_artifacts(RELEASE) if name and name.startswith(prefix)}
    assert producers, f"no job uploads an artifact named {prefix}* — the scan is broken"
    return producers


def _gated_successes(job: dict) -> set[str]:
    """Jobs whose ``success`` result the ``if:`` condition explicitly requires."""
    return set(re.findall(r"needs\.([a-zA-Z0-9_-]+)\.result\s*==\s*'success'", str(job.get("if", ""))))


@pytest.mark.parametrize("publish_job, prefix, best_effort", PYPI_LEGS)
def test_publish_gates_on_every_artifact_producer(publish_job: str, prefix: str, best_effort: set[str]) -> None:
    """`publish` must require every producer it collects to have SUCCEEDED.

    Listing a job in `needs` is not enough, and that distinction is the point.
    Both PyPI publish jobs are guarded by `if: always() && ...`, and `always()`
    neutralises the implicit needs-succeeded gate — so what actually decides
    is the chain of `needs.<job>.result == 'success'` terms in that condition.
    A producer present in `needs` but absent from the `if:` can fail while
    publish proceeds: the wheels ship and its artifact silently does not.

    Not hypothetical. The sdist job was added to `needs` only, and its commit
    message claimed publish gated on it. It did not. Caught in review, which is
    why this reads the `if:` rather than `needs`.
    """
    publish = _release_job(publish_job)

    downloads = _steps_using(publish, "actions/download-artifact@")
    assert len(downloads) == 1, f"{publish.label} should download artifacts in exactly one step"
    assert downloads[0]["with"]["pattern"] == f"{prefix}*", (
        f"{publish.label} does not download {prefix}* — this test derives its producer set from "
        "that pattern, so it would now be gating on the wrong set of jobs"
    )

    declared = set(publish["needs"])
    assert declared, f"{publish.label} declares no `needs`"

    assert "always()" in publish["if"], (
        f"{publish.label} no longer uses `always()`, so `needs` gates it directly — "
        "this test reads the `if:` chain and would now be checking the wrong thing"
    )
    gated = _gated_successes(publish)
    producers = _producers_for(prefix)

    missing_needs = producers - declared
    assert not missing_needs, f"{publish.label} does not `needs` producer(s): {sorted(missing_needs)}"

    ungated = producers - gated - best_effort
    assert not ungated, (
        f"{publish.label} does not require producer(s) {sorted(ungated)} to succeed — add "
        "`needs.<job>.result == 'success'` to its `if:`, or record the job in "
        "BEST_EFFORT_PRODUCERS with the reason it may silently not ship"
    )


def test_every_uploaded_artifact_reaches_a_publish_leg() -> None:
    """Every upload must match the pattern one of the publish jobs downloads.

    `download-artifact` silently returns nothing for a non-matching name, so
    an artifact named outside both patterns is dropped without an error. The
    sdist is deliberately named `wheels-sdist` for this reason, and every CLI
    upload carries the `cli-wheels-` prefix. With both wheel families in one
    workflow the failure is now also *cross-family*: a `kglite` producer named
    `cli-wheels-…` would be published to the wrong PyPI project.

    The names are read from the parsed `with.name` of each upload step. The
    regex this replaced scanned for `^\\s+name:\\s*(wheels…)$`, which could not
    see the three real wheel producers (their names contain spaces, inside
    `${{ }}`) and — because the capture group itself began with `wheels` —
    could not express the stray name it existed to reject.
    """
    uploaded = _uploaded_artifacts(RELEASE)
    assert uploaded, "no uploaded artifact names found — the scan is broken"
    unnamed = [job_name for job_name, name in uploaded if name is None]
    assert not unnamed, (
        f"{unnamed} upload an artifact with no `name` — it defaults to `artifact`, "
        "which neither publish job's pattern ever matches"
    )

    claimed: set[str] = set()
    for leg in PYPI_LEGS:
        producers = _producers_for(leg.values[1])
        overlap = claimed & producers
        assert not overlap, f"{sorted(overlap)} upload artifacts both publish legs collect: {overlap}"
        claimed |= producers

    # The bolt-server binaries are not PyPI artifacts: `tag-release` collects
    # them for the GitHub Release (see the server-bins tests below).
    claimed |= _producers_for("server-bin-")

    stray = _artifact_producers(RELEASE) - claimed
    assert not stray, (
        f"job(s) {sorted(stray)} upload an artifact no publish leg's pattern collects — the "
        "wheels build, the run stays green, and nothing is published from them"
    )


def test_no_upload_can_contribute_an_empty_artifact() -> None:
    """Every upload must set `if-no-files-found: error`.

    The action's default is `warn`. A build job that exits 0 without producing
    a wheel therefore uploads an empty artifact and stays green; publish then
    ships whatever it collected, and a platform is missing from the release
    with nothing in any log marked as a failure.
    """
    uploads = _upload_steps(RELEASE)
    assert uploads, "no upload steps found in release.yml — the scan is broken"
    lax = [
        (job_name, (step.get("with") or {}).get("name"))
        for job_name, step in uploads
        if (step.get("with") or {}).get("if-no-files-found") != "error"
    ]
    assert not lax, (
        f"release.yml upload(s) {lax} do not set `if-no-files-found: error`, so an "
        "empty artifact uploads silently and the release ships without that platform"
    )


def test_sdist_is_built_and_proven_usable() -> None:
    """The sdist job must verify the artifact resolves, not just that it built.

    A source fallback that cannot build is worse than none: it turns a clear
    "no matching distribution" into a compile error inside a stranger's
    install log. Producing a tarball proves nothing about that.
    """
    sdist = _release_job("wheels-sdist")
    _assert_runs(sdist, "maturin sdist --out dist")
    _assert_runs(sdist, 'tar -xzf "$sdist" -C "$work"')
    _assert_runs(sdist, "cargo metadata --format-version 1 > /dev/null")
    _assert_runs(sdist, 'test "$(tar -tzf "$sdist" | grep -c \'/LICENSE-MIT$\')" -ge 1')
    _assert_runs(sdist, 'test "$(tar -tzf "$sdist" | grep -c \'/LICENSE-APACHE$\')" -ge 1')


def test_pypi_publishes_can_use_trusted_publishing() -> None:
    """Both PyPI publish jobs must carry `id-token: write`.

    Trusted Publishing is OIDC: without the token permission the exchange
    fails at the upload step, after every wheel has been built. `permissions:`
    is also subtractive — naming any scope drops the rest — so this cannot be
    inherited from a workflow-level default that a later edit adds.
    """
    for leg in PYPI_LEGS:
        publish = _release_job(leg.values[0])
        permissions = publish.get("permissions") or {}
        assert permissions.get("id-token") == "write", (
            f"{publish.label} does not request `id-token: write`; PyPI Trusted Publishing "
            f"cannot mint a token and the upload fails after the whole matrix has built"
        )
        uploads = [
            step for step in _steps(publish) if str(step.get("uses", "")).startswith("pypa/gh-action-pypi-publish@")
        ]
        assert len(uploads) == 1, f"{publish.label} has {len(uploads)} PyPI upload steps, expected 1"


_SINGLE_QUOTED = re.compile(r"'[^']*'")


def _runs_prose_as_a_command(line: str) -> bool:
    """True if ``line`` carries a backtick the shell would execute.

    Single-quoted spans are dropped first (``echo '```'`` is literal text) and
    ``\\```  is an escaped backtick. Anything left is legacy command
    substitution — which inside a double-quoted ``echo`` runs the very example
    the message was quoting.
    """
    return "`" in _SINGLE_QUOTED.sub("", line).replace("\\`", "")


def test_no_workflow_script_executes_the_prose_it_prints() -> None:
    """No `run:` command may contain an unescaped backtick.

    The crates.io index-propagation fallback printed
    ``echo "Proceeding anyway — `cargo publish` for the next crate…"``. Inside
    double quotes those backticks are command substitution, so the explanation
    ran a bare `cargo publish` against whatever package cargo picks by default
    — and the step still exited 0, because the status reported is `echo`'s.

    Backticks are never needed here: every real substitution in these files
    uses `$( )`. Scanned across every workflow, since this is a shell
    property, not a property of one file.
    """
    offenders = [
        (path.name, job_name, line)
        for path in sorted(WORKFLOWS.glob("*.yml"))
        for job_name, job in (_load_workflow(path).get("jobs") or {}).items()
        for line in _command_lines(job)
        if _runs_prose_as_a_command(line)
    ]
    assert not offenders, (
        "unescaped backticks run as command substitution; escape them (\\`) or use single quotes:\n  "
        + "\n  ".join(f"{name} `{job}`: {line}" for name, job, line in offenders)
    )


# --- the version probe every publish decision hangs off ---------------------

#: The anchored semver test a version read out of `Cargo.toml` must survive.
SEMVER_GUARD = "grep -Eq '^[0-9]+[.][0-9]+[.][0-9]+'"

_CARGO_VERSION_READ = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=\$\(grep .*Cargo\.toml *\| *cut ")
_QUOTED_SHELL_VAR = re.compile(r'"\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?"')
_GITHUB_OUTPUT_WRITE = re.compile(r'echo "([A-Za-z_][A-Za-z0-9_]*)=[^"]*" >> \$GITHUB_OUTPUT')
_STEP_OUTPUT_REF = re.compile(r"\$\{\{\s*steps\.[A-Za-z0-9_-]+\.outputs\.([A-Za-z0-9_]+)\s*\}\}")


def _cargo_version_reads(job: dict) -> set[str]:
    """Variables assigned from the ``grep … Cargo.toml | cut`` version pipeline.

    That pipeline reports ``cut``'s exit status, which is always 0, so a grep
    matching nothing assigns the empty string and the job carries on green.
    Every variable found here goes on to steer a publish decision, so every
    one of them has to be validated before it is used.
    """
    return {match.group(1) for line in _command_lines(job) if (match := _CARGO_VERSION_READ.match(line))}


def _semver_validated_variables(job: dict) -> set[str]:
    """Variables the job pipes through the anchored semver ``grep -Eq``.

    Read from whole logical lines, so the prose explaining the guard cannot
    stand in for the guard (``_logical_lines`` drops ``#`` comments) and the
    variable must appear on the same line as the test that validates it.
    """
    return {name for line in _command_lines(job) if SEMVER_GUARD in line for name in _QUOTED_SHELL_VAR.findall(line)}


def _github_outputs_written(job: dict) -> set[str]:
    """Output names the job's scripts append to ``$GITHUB_OUTPUT``."""
    return {match.group(1) for line in _command_lines(job) for match in _GITHUB_OUTPUT_WRITE.finditer(line)}


def test_version_probe_validates_the_version_it_read() -> None:
    """A malformed version read must abort, not publish nothing quietly.

    `VERSION=$(grep -m1 '^version' Cargo.toml | cut -d '"' -f 2)` reports
    `cut`'s status — always 0. Rename the key, reformat the table, and the
    grep matches nothing, `VERSION` is empty, every registry probe queries a
    malformed URL, each non-404 answer reads as "already published", and the
    whole workflow goes green having published nothing at all.
    """
    check = _release_job("version-check")

    read = _cargo_version_reads(check)
    assert read, f"{check.label} does not read a version out of Cargo.toml — the scan is broken"

    unvalidated = read - _semver_validated_variables(check)
    assert not unvalidated, (
        f"{check.label} reads {sorted(unvalidated)} from Cargo.toml without asserting it looks "
        f"like a version ({SEMVER_GUARD}…) — an empty read then drives every publish decision"
    )

    guard_steps = [step for step in _steps(check) if any(SEMVER_GUARD in line for line in _step_commands(step))]
    assert len(guard_steps) == 1, f"{check.label} has {len(guard_steps)} semver guards, expected exactly 1"
    assert "exit 1" in _step_commands(guard_steps[0]), (
        f"{check.label}'s semver guard does not `exit 1` — it reports the problem and continues"
    )


def test_the_version_is_read_exactly_once_in_the_whole_pipeline() -> None:
    """No job outside `version-check` may re-derive the version from Cargo.toml.

    This is the property the merge exists to create. Three workflows each read
    the version, each decided independently whether it was already published,
    and each had to be fixed separately when the `grep | cut` hazard above was
    found — one of the three was fixed months after the other two. A second
    read here would restart that drift, and it fails silently: the copies agree
    right up until the day they do not.
    """
    elsewhere = {
        job_name: sorted(reads)
        for job_name, job in RELEASE["jobs"].items()
        if job_name != "version-check" and (reads := _cargo_version_reads(job))
    }
    assert not elsewhere, (
        f"release.yml jobs {elsewhere} read the version out of Cargo.toml themselves; consume "
        "`needs.version-check.outputs.version` instead — a second read is a second thing to drift"
    )


def test_version_check_outputs_are_actually_written() -> None:
    """Every declared `version-check` output must be written by a step.

    A job output wired to a step output no step writes resolves to the empty
    string — GitHub raises nothing. Downstream, `... == 'true'` is then false
    forever: the build jobs skip, the publish steps skip, and the run is green
    having shipped nothing. That is the same silent shape as the empty version
    above, one layer further along.
    """
    check = _release_job("version-check")
    written = _github_outputs_written(check)
    assert written, f"{check.label} writes nothing to $GITHUB_OUTPUT — the scan is broken"

    declared = check.get("outputs") or {}
    assert declared, f"{check.label} declares no outputs"

    for name, expression in declared.items():
        referenced = _STEP_OUTPUT_REF.findall(str(expression))
        assert len(referenced) == 1, (
            f"{check.label} output {name} is not a single step-output reference: {expression!r}"
        )
        assert referenced[0] in written, (
            f"{check.label} declares output `{name}` from `{referenced[0]}`, which no step writes to "
            "$GITHUB_OUTPUT — it resolves to the empty string and every decision it drives silently "
            "becomes a no-op"
        )


# --- the CI gate that stands between a commit and a published artifact ------

_CONCLUSION_IS_SUCCESS = re.compile(r'"\$conclusion"\s*=\s*"success"')
_EXITS_NONZERO = re.compile(r"(?:^|;\s*)exit [1-9]")


def _ci_poll_commands(job: _Job) -> list[str]:
    """Commands of the single step that polls ci.yml's push-triggered run.

    Scoped to that one step so the three things a working gate needs — the
    query, the success comparison, and the non-zero exit — must live together.
    Spread across the job they could be satisfied by unrelated steps.
    """
    polling = [
        step for step in _steps(job) if any("actions/workflows/ci.yml/runs" in line for line in _step_commands(step))
    ]
    assert len(polling) == 1, f"{job.label} polls ci.yml runs in {len(polling)} steps, expected exactly 1"
    return _step_commands(polling[0])


def _assert_waits_for_ci_success(job: _Job) -> None:
    lines = _ci_poll_commands(job)
    query = [line for line in lines if "actions/workflows/ci.yml/runs" in line]
    assert len(query) == 1, f"{job.label} queries the ci.yml runs endpoint {len(query)} times, expected 1"
    assert "event=push" in query[0], (
        f"{job.label} does not restrict the CI lookup to `event=push`; a same-SHA pull-request "
        "run would be accepted as the release gate"
    )
    assert any(_CONCLUSION_IS_SUCCESS.search(line) for line in lines), (
        f"{job.label} never compares the run's conclusion to `success` — it would accept any "
        "completed run, including a failed one"
    )
    assert any(_EXITS_NONZERO.search(line) for line in lines), (
        f"{job.label} never exits non-zero, so a red CI run cannot stop the publish"
    )


def test_no_publish_can_outrun_the_single_ci_gate() -> None:
    """One `ci-gate` job, and every publish leg gated on it.

    The three merged workflows carried three copies of this poll loop — one as
    a `ci-gate` job named in a publish `if:` chain, one the same, one inline as
    the CLI publish job's first step. Under `always()` the builds run in
    parallel with CI, so `needs.ci-gate.result == 'success'` is the only thing
    keeping an un-CI'd commit off a registry; `publish-crates` carries the same
    term because crates.io is irreversible.
    """
    pollers = sorted(
        job_name
        for job_name, job in RELEASE["jobs"].items()
        if any("actions/workflows/ci.yml/runs" in line for line in _command_lines(job))
    )
    assert pollers == ["ci-gate"], (
        f"release.yml polls ci.yml from {pollers}; the gate is one job every publish leg gates on, "
        "and a second copy is free to drift from it"
    )
    _assert_waits_for_ci_success(_release_job("ci-gate"))

    for job_name in PUBLISH_JOBS:
        publish = _release_job(job_name)
        assert "ci-gate" in _gated_successes(publish), (
            f"{publish.label} does not require `needs.ci-gate.result == 'success'` — under "
            "`always()` nothing else stops it publishing off a red CI run"
        )
        assert "ci-gate" in set(publish["needs"]), f"{publish.label} does not `needs` ci-gate"


# --- the crates.io leg: five irreversible publishes -------------------------

#: Each `cargo publish` command, and the `version-check` output that must gate
#: it. Publishing a crate version is irreversible; yanking does not free the
#: version number.
CRATE_PUBLISH_GATES = {
    "cargo publish -p kglite --locked": "should_publish_kglite",
    "cargo publish -p kglite-bolt-server --locked": "should_publish_bolt",
    "cargo publish -p kglite-mcp-server --locked": "should_publish_mcp",
    "cargo publish -p kglite-c --locked": "should_publish_c",
    "cargo publish -p kglite-cli --locked": "should_publish_cli",
}

#: `should_publish_*` outputs consumed by the two PyPI legs rather than by a
#: `cargo publish` step. Named so the orphan check below can still fail on a
#: crates output nothing consumes.
PYPI_PUBLISH_DECISIONS = {"should_publish_wheels", "should_publish_cli_wheels"}


def test_crate_dependents_require_bounded_index_readiness_without_cosmetic_waits() -> None:
    publish = _release_job("publish-crates")
    command = 'python3 scripts/wait_kglite_index.py "$VERSION"'
    readiness = _step_running(publish, command)
    dependents = {gate for gate in CRATE_PUBLISH_GATES.values() if gate != "should_publish_kglite"}
    assert set(str(readiness["if"]).split(" || ")) == {
        f"needs.version-check.outputs.{gate} == 'true'" for gate in dependents
    }
    assert readiness["timeout-minutes"] == 3
    assert readiness["env"]["VERSION"] == "${{ needs.version-check.outputs.version }}"
    assert not readiness.get("continue-on-error", False)
    assert list(_step_commands(readiness)) == [command]

    steps = publish["steps"]
    position = steps.index(readiness)
    for publish_command, gate in CRATE_PUBLISH_GATES.items():
        publish_position = steps.index(_step_running(publish, publish_command))
        if gate == "should_publish_kglite":
            assert publish_position < position
        else:
            assert position < publish_position

    for line in _command_lines(publish):
        tokens = _tokens(line)
        assert tokens[:1] != ["sleep"], "Independent publishes need no settling sleeps"
        assert tokens[:2] != ["cargo", "search"], "Search results do not establish index readiness"


def test_crates_publish_waits_for_the_must_pass_wheel_legs() -> None:
    """crates.io must not publish while the wheel matrix is broken.

    A crates.io publish is permanent, so a kglite change that breaks the wheel
    build has to surface *before* it. That used to be a
    `lewagon/wait-on-check-action` matching rendered matrix names by regexp,
    because the wheels were built in another workflow; here they are `needs`
    edges, which cannot silently match a smaller set than they appear to.

    `skipped` is accepted for the same reason the old wait allowed it: on a
    repair run where the wheels are already on PyPI but a crate is not on
    crates.io, the wheel legs never run and must not block. The best-effort
    aarch64 legs must stay out of `needs` entirely — their failure must not
    wedge an irreversible publish.
    """
    publish = _release_job("publish-crates")
    condition = str(publish["if"])
    declared = set(publish["needs"])

    must_pass = {"wheels-native", "wheels-linux", "wheels-sdist"}
    missing = must_pass - declared
    assert not missing, f"{publish.label} does not `needs` must-pass wheel leg(s): {sorted(missing)}"

    for leg in sorted(must_pass):
        term = f'contains(fromJSON(\'["success", "skipped"]\'), needs.{leg}.result)'
        assert term in condition, (
            f"{publish.label} does not require `{leg}` to be success-or-skipped; under `always()` "
            f"a failed wheel build would not stop an irreversible crates.io publish.\nExpected: {term}"
        )

    best_effort = {producer for producers in BEST_EFFORT_PRODUCERS.values() for producer in producers}
    blocking = best_effort & declared
    assert not blocking, (
        f"{publish.label} `needs` best-effort leg(s) {sorted(blocking)}; those are "
        "`continue-on-error` and their result must not gate an irreversible crates.io publish"
    )

    assert "needs.version-check.outputs.any_crates == 'true'" in condition, (
        f"{publish.label} does not require a crates.io publish decision, so it would run on every push to main"
    )


def test_every_crates_io_publish_is_gated_on_its_own_version_check() -> None:
    """Each of the five publishes must be gated by its own `should_publish_*`.

    Two silent shapes live here. An *ungated* `cargo publish` is loud (cargo
    rejects a duplicate version), but a publish gated on an output name that
    `version-check` does not declare is not: the expression resolves to the
    empty string, the step is skipped every single run, and the crate quietly
    stops being released. So the gate names are checked against what
    `version-check` actually declares, in both directions.
    """
    publish = _release_job("publish-crates")
    version_check = _release_job("version-check")
    declared = set(version_check.get("outputs") or {})

    found = sorted(line for line in _command_lines(publish) if line.startswith("cargo publish"))
    assert found == sorted(CRATE_PUBLISH_GATES), (
        f"release.yml publishes {found}, but this test knows {sorted(CRATE_PUBLISH_GATES)} — "
        "a crate was added or removed and its gate is unverified"
    )

    for command, output in CRATE_PUBLISH_GATES.items():
        step = _step_running(publish, command)
        assert f"needs.version-check.outputs.{output} == 'true'" in str(step.get("if", "")), (
            f"`{command}` is not gated on needs.version-check.outputs.{output}"
        )
        assert output in declared, (
            f"`{command}` is gated on needs.version-check.outputs.{output}, which version-check does "
            "not declare — the expression is always empty, so this crate is never published"
        )

    for output in sorted(PYPI_PUBLISH_DECISIONS):
        assert output in declared, f"version-check no longer declares the PyPI decision `{output}`"

    orphaned = (
        {name for name in declared if name.startswith("should_publish")}
        - set(CRATE_PUBLISH_GATES.values())
        - PYPI_PUBLISH_DECISIONS
    )
    assert not orphaned, (
        f"version-check computes {sorted(orphaned)} but nothing consumes it — that artifact's "
        "version is probed against its registry and then never published"
    )


# --- the tag, which must not exist unless the whole set shipped -------------


def test_the_tag_is_gated_on_every_publish_leg() -> None:
    """`tag-release` must `needs` all three publish legs and gate on each.

    0.15.3 published five crates to crates.io, failed its wheel leg, and left
    no `v0.15.3` tag and no GitHub Release for two days — because the tag step
    lived *inside* the wheels publish job, and every version query answered
    "0.15.3, fine" the whole time. The tag is a terminal job now, and this is
    the guard that keeps it terminal.

    Each leg is paired with the decision that says whether it was supposed to
    run: `result == 'success' || result == 'skipped'` alone would not do, since
    `skipped` means both "nothing to publish here" and "a build failed, so the
    publish never ran" — and the second is precisely the 0.15.3 state.
    """
    tag = _release_job("tag-release")
    declared = set(tag["needs"])
    missing = set(PUBLISH_JOBS) - declared
    assert not missing, (
        f"{tag.label} does not `needs` publish leg(s) {sorted(missing)} — it would tag a release "
        "whose artifacts are still building, or never shipped at all"
    )

    condition = str(tag["if"])
    for decision, job_name in (
        ("any_crates", "publish-crates"),
        ("should_publish_wheels", "publish-pypi"),
        ("should_publish_cli_wheels", "publish-pypi-cli"),
    ):
        term = f"(needs.version-check.outputs.{decision} != 'true' || needs.{job_name}.result == 'success')"
        assert term in condition, (
            f"{tag.label} does not pair `{job_name}` with its publish decision; a leg that skipped "
            f"because a build failed would be read as 'nothing to publish'.\nExpected: {term}"
        )

    assert "needs.version-check.outputs.any_publish == 'true'" in condition, (
        f"{tag.label} would run on every push to main, re-tagging an already-released version"
    )

    releasers = sorted(
        job_name
        for job_name, job in RELEASE["jobs"].items()
        for step in _steps(job)
        if str(step.get("uses", "")).startswith("softprops/action-gh-release@")
    )
    assert set(releasers) == {"tag-release"}, (
        f"the tag/GitHub Release is created from {sorted(set(releasers))}; it belongs in "
        "`tag-release` alone, or the 0.15.3 shape (a tag gated on one leg) returns"
    )


# --- prebuilt kglite-bolt-server binaries -----------------------------------
# Best-effort GitHub Release assets. Every property below fails silently: the
# run stays green and a platform's tarball (or its checksum) is just absent.

SERVER_BIN_TARGETS = {"aarch64-unknown-linux-gnu", "x86_64-unknown-linux-gnu", "aarch64-apple-darwin"}


def test_server_bins_build_each_target_in_release_mode_with_per_leg_tolerance() -> None:
    job = _release_job("server-bins")
    legs = job["strategy"]["matrix"]["include"]
    assert {leg["target"] for leg in legs} == SERVER_BIN_TARGETS
    assert job["strategy"]["fail-fast"] is False, "one failed leg would cancel the others"
    # Tolerance comes from each leg's own flag, not a blanket `true`.
    assert job["continue-on-error"] == "${{ matrix.best_effort }}"
    assert all(isinstance(leg["best_effort"], bool) for leg in legs)
    # Linux legs build on 22.04 so the binary runs on glibc 2.36 (Raspberry Pi OS bookworm).
    linux_runners = {leg["os"] for leg in legs if "linux" in leg["target"]}
    assert linux_runners == {"ubuntu-22.04-arm", "ubuntu-22.04"}, linux_runners
    _assert_runs(job, "cargo build --release --locked --target ${{ matrix.target }} -p kglite-bolt-server")
    assert job["if"] == "needs.version-check.outputs.any_publish == 'true'"
    upload = _steps_using(job, "actions/upload-artifact@")
    assert len(upload) == 1
    assert upload[0]["with"]["name"] == "server-bin-${{ matrix.target }}"
    assert upload[0]["with"]["if-no-files-found"] == "error"


def test_server_bins_ship_a_checksum_next_to_the_tarball() -> None:
    job = _release_job("server-bins")
    commands = _command_lines(job)
    assert 'tar -C stage -czf "server-bins/$NAME.tar.gz" "$NAME"' in commands
    assert any(c.endswith('> "$NAME.tar.gz.sha256")') and "sha256sum" in c for c in commands), commands
    assert "stage/kglite-bolt-server-v*/kglite-bolt-server --help > /dev/null" in commands


def test_server_bins_reach_the_github_release_without_gating_the_tag() -> None:
    tag = _release_job("tag-release")
    assert "server-bins" in tag["needs"]
    assert "server-bins" not in _gated_successes(tag), "a best-effort leg must not gate the tag"
    downloads = [
        s for s in _steps_using(tag, "actions/download-artifact@") if s["with"].get("pattern") == "server-bin-*"
    ]
    assert len(downloads) == 1
    assert downloads[0].get("continue-on-error") is True
    assert downloads[0]["with"]["path"] == "server-bins"
    releases = _steps_using(tag, "softprops/action-gh-release@")
    assert len(releases) == 2
    for release in releases:
        assert release["with"]["files"].split() == ["dist/*.whl", "server-bins/*"], release["with"]
    names_missing = [c for c in _command_lines(tag) if c.startswith('echo "::warning title=server binary missing::')]
    assert len(names_missing) == 1, "tag-release no longer names a missing server binary"
    loop = next(c for c in _command_lines(tag) if c.startswith("for target in "))
    assert set(loop.removeprefix("for target in ").removesuffix("; do").split()) == SERVER_BIN_TARGETS


# --- self-tests for the derivation helpers ----------------------------------
# Every guard above inspects only what the helpers at the top of this file
# derive. A helper that quietly stops matching — a moved key, a narrowed
# regex, an invocation form it no longer recognises — leaves each test built
# on it green while it examines nothing; that is precisely how the artifact
# guard died with 19 green tests around it. The tests below pin each helper
# against synthetic workflow text in both directions: the shape is extracted
# when present, and is *not* extracted when absent or merely mentioned in a
# comment. A rule that always fires is as useless as one that never does.

SYNTHETIC_WORKFLOW = """
name: synthetic
on:
  push:
jobs:
  build-wheels:
    steps:
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - name: Test
        run: |
          set -euo pipefail
          # pytest tests/test_commented_out.py -m ghost
          pytest tests/test_real.py -m parity \\
              --benchmark-json=out.json
          KGLITE_LOG=debug .venv/bin/pytest tests/test_env_prefixed.py::test_one -m stress
          python -m pytest -m bolt -rs tests/test_module_form.py
          python -m mypy kglite
      - name: Upload wheels as artifact
        uses: actions/upload-artifact@v7
        with:
          name: wheels-${{ matrix.os }} ${{ matrix.target }}
          path: wheels/*.whl
      - name: Upload logs under no name at all
        uses: actions/upload-artifact@v7
        with:
          path: logs/
  build-sdist:
    steps:
      - uses: actions/upload-artifact@v7
        with:
          name: wheels-sdist
  lint:
    steps:
      - run: cargo fmt --check
"""

#: A workflow with jobs and steps but no uploads at all — the shape every
#: "the scan is broken" guard exists to tell apart from a clean scan.
UPLOADLESS_WORKFLOW = {"jobs": {"lint": {"steps": [{"run": "cargo fmt --check"}]}}}


def _synthetic() -> dict:
    return yaml.safe_load(SYNTHETIC_WORKFLOW)


def _synthetic_job(name: str = "build-wheels") -> _Job:
    return _job(_synthetic(), "synthetic.yml", name)


def test_helper_load_workflow_requires_a_parsed_mapping(tmp_path: Path) -> None:
    good = tmp_path / "good.yml"
    good.write_text("jobs:\n  lint:\n    steps: []\n", encoding="utf-8")
    assert _load_workflow(good)["jobs"] == {"lint": {"steps": []}}

    bad = tmp_path / "bad.yml"
    bad.write_text("- not\n- a mapping\n", encoding="utf-8")
    with pytest.raises(AssertionError):
        _load_workflow(bad)


def test_helper_job_and_step_lookup_stay_scoped_to_the_named_job() -> None:
    workflow = _synthetic()
    assert _steps(_job(workflow, "synthetic.yml", "lint")) == [{"run": "cargo fmt --check"}]
    with pytest.raises(AssertionError):
        _job(workflow, "synthetic.yml", "no-such-job")
    with pytest.raises(AssertionError):
        _job({"jobs": {"lint": "not-a-mapping"}}, "synthetic.yml", "lint")

    build = _synthetic_job()
    assert len(_steps_using(build, "actions/upload-artifact@")) == 2
    assert _steps_using(build, "actions/setup-python@")[0]["with"]["python-version"] == "3.12"
    # Absent action, and an action present in a *different* job: neither may
    # leak into this job's step list.
    assert _steps_using(build, "actions/setup-java@") == []
    assert _steps_using(_synthetic_job("lint"), "actions/upload-artifact@") == []


def test_helper_logical_lines_drop_comments_and_join_continuations() -> None:
    script = "# cargo test --release\n\n  cargo test \\\n      --release\nsleep 30\n"
    assert list(_logical_lines(script)) == ["cargo test --release", "sleep 30"]
    # A continuation that runs off the end of the script is still a command.
    assert list(_logical_lines("echo a \\\n")) == ["echo a"]
    # Steps with no `run:` contribute nothing rather than raising.
    assert _step_commands({"uses": "actions/checkout@v5"}) == []
    assert _step_commands({"run": "cargo fmt --check"}) == ["cargo fmt --check"]
    assert _command_lines(_synthetic_job("lint")) == ["cargo fmt --check"]
    assert "python -m mypy kglite" in _command_lines(_synthetic_job())


def test_helper_command_assertions_reject_absent_prefix_and_commented_commands() -> None:
    lint = _synthetic_job("lint")
    _assert_runs(lint, "cargo fmt --check")
    with pytest.raises(AssertionError):
        _assert_runs(lint, "cargo clippy")
    # Whole-line equality: a strict prefix of a real command must not satisfy
    # the assertion, which is the subsumption that kept a deleted check green.
    with pytest.raises(AssertionError):
        _assert_runs(lint, "cargo fmt")

    build = _synthetic_job()
    # Present in the script, but only inside a `#` comment.
    with pytest.raises(AssertionError):
        _assert_runs(build, "pytest tests/test_commented_out.py -m ghost")

    assert _step_running(build, "python -m mypy kglite")["name"] == "Test"
    with pytest.raises(AssertionError):
        _step_running(build, "python -m mypy")
    with pytest.raises(AssertionError):
        _step_running(build, "cargo fmt --check")


def test_helper_tokens_are_exact_arguments() -> None:
    assert _tokens('python x.py --flag "a b"') == ["python", "x.py", "--flag", "a b"]
    # Unbalanced quotes fall back to a whitespace split instead of raising.
    assert _tokens("echo 'unterminated") == ["echo", "'unterminated"]

    tokens = _command_tokens(_synthetic_job())
    assert "-rs" in tokens
    assert "-r" not in tokens, "a flag must not be found inside a longer token"
    assert "tests/test_real.py" in tokens
    assert "tests/test_commented_out.py" not in tokens


def test_helper_pytest_invocations_cover_every_launcher_form() -> None:
    invocations = _pytest_invocations(_synthetic_job())
    assert len(invocations) == 3, f"expected the three real launcher forms, got {invocations}"
    assert [_markers(args) for args in invocations] == [["parity"], ["stress"], ["bolt"]]

    # `pytest …`, with the continuation joined so its flags belong to it.
    assert "tests/test_real.py" in invocations[0]
    assert "--benchmark-json=out.json" in invocations[0]
    # `VAR=value .venv/bin/pytest …`, node id preserved verbatim.
    assert "tests/test_env_prefixed.py::test_one" in invocations[1]
    # `python -m pytest …`, with `-m pytest` itself not read as a marker.
    assert "tests/test_module_form.py" in invocations[2]
    assert "pytest" not in _markers(invocations[2])

    # Non-pytest commands, comments, and jobs without any pytest run.
    flattened = [arg for args in invocations for arg in args]
    assert "kglite" not in flattened, "`python -m mypy kglite` was read as a pytest invocation"
    assert "tests/test_commented_out.py" not in flattened
    assert _pytest_invocations(_synthetic_job("lint")) == []

    assert _markers([]) == []
    assert _markers(["-m"]) == [], "a trailing -m with no expression must not be read as a marker"


def test_helper_artifact_derivation_sees_templated_and_unnamed_uploads() -> None:
    """The case whose absence made the previous artifact guard vacuous.

    A name inside `${{ }}` (with spaces) and an upload step with no `name:` at
    all are exactly what the old regex could not see; both must be *found*
    here, so the guard above can judge them.
    """
    uploaded = _uploaded_artifacts(_synthetic())
    assert uploaded == [
        ("build-wheels", "wheels-${{ matrix.os }} ${{ matrix.target }}"),
        ("build-wheels", None),
        ("build-sdist", "wheels-sdist"),
    ]
    assert _artifact_producers(_synthetic()) == {"build-wheels", "build-sdist"}

    # A workflow whose jobs upload nothing derives nothing — which is what
    # makes the guard below meaningful rather than decorative.
    assert _uploaded_artifacts(UPLOADLESS_WORKFLOW) == []
    assert _uploaded_artifacts({}) == []


def test_helper_empty_scan_guard_fires_instead_of_reporting_clean() -> None:
    """`assert producers, "the scan is broken"` must actually be reachable.

    Several guards above are vacuous the moment the derivation returns
    nothing, so the non-empty assertion is the only thing standing between a
    blinded helper and a wall of green tests. It has to fire.
    """
    for workflow in (UPLOADLESS_WORKFLOW, {"jobs": {}}, {}):
        with pytest.raises(AssertionError, match="the scan is broken"):
            _artifact_producers(workflow)


# --- self-tests for the publish-workflow helpers ----------------------------

SYNTHETIC_PUBLISH_WORKFLOW = r"""
name: synthetic-publish
on:
  push:
jobs:
  version-check:
    outputs:
      should_publish: ${{ steps.check.outputs.should_publish }}
      ghost: ${{ steps.check.outputs.never_written }}
      literal: not-a-step-output
    steps:
      - id: check
        run: |
          VERSION=$(grep -m 1 '^version' Cargo.toml | cut -d '"' -f 2)
          UNCHECKED=$(grep -m 1 '^other' Cargo.toml | cut -d '"' -f 2)
          # if ! printf '%s\n' "$UNCHECKED" | grep -Eq '^[0-9]+[.][0-9]+[.][0-9]+'; then
          if ! printf '%s\n' "$VERSION" | grep -Eq '^[0-9]+[.][0-9]+[.][0-9]+'; then
            echo "::error::bad version"
            exit 1
          fi
          echo "should_publish=true" >> $GITHUB_OUTPUT
  build:
    name: Build wheel - ${{ matrix.os }} - ${{ matrix.target }} (${{ matrix.absent }})
    strategy:
      matrix:
        include:
          - os: linux
            target: aarch64-unknown-linux-gnu
          - os: linux
            target: x86_64-unknown-linux-gnu
    steps:
      - uses: actions/upload-artifact@v7
        with:
          name: wheels-strict
          if-no-files-found: error
      - uses: actions/upload-artifact@v7
        with:
          name: wheels-lax
  publish:
    name: Publish
    needs: [version-check, build]
    if: always() && needs.build.result == 'success' && needs.other.result != 'success'
    steps:
      - name: Wait for CI to pass
        run: |
          # gh api "repos/$REPO/actions/workflows/ci.yml/runs?head_sha=$SHA" -q '.x'
          line=$(gh api "repos/$REPO/actions/workflows/ci.yml/runs?head_sha=$SHA&event=push" -q '.status')
          [ "$conclusion" = "success" ] && { echo ok; exit 0; }
          echo bad; exit 1
      - uses: pypa/gh-action-pypi-publish@release/v1
  lint:
    steps:
      - run: cargo fmt --check
"""


def _synthetic_publish() -> dict:
    return yaml.safe_load(SYNTHETIC_PUBLISH_WORKFLOW)


def _synthetic_publish_job(name: str) -> _Job:
    return _job(_synthetic_publish(), "synthetic-publish.yml", name)


def test_helper_upload_steps_are_derived_per_job() -> None:
    uploads = _upload_steps(_synthetic_publish())
    assert [(job_name, step["with"].get("if-no-files-found")) for job_name, step in uploads] == [
        ("build", "error"),
        ("build", None),
    ]
    assert _upload_steps(UPLOADLESS_WORKFLOW) == []


def test_helper_backtick_detection_tells_substitution_from_literal_text() -> None:
    # Runs as a command: bare, and inside double quotes.
    assert _runs_prose_as_a_command("VERSION=`cat VERSION`")
    assert _runs_prose_as_a_command('echo "Proceeding — `cargo publish` will surface it"')
    # Literal text: single-quoted (ci.yml fences a code block this way) and
    # backslash-escaped inside double quotes.
    assert not _runs_prose_as_a_command("echo '```'")
    assert not _runs_prose_as_a_command("echo 'run `cargo publish` yourself'")
    assert not _runs_prose_as_a_command('echo "Proceeding — \\`cargo publish\\` will surface it"')
    assert not _runs_prose_as_a_command("cargo publish -p kglite --locked")


def test_helper_gated_successes_reads_only_success_terms() -> None:
    assert _gated_successes(_synthetic_publish_job("publish")) == {"build"}
    # `!= 'success'` is not a gate, and a job with no `if:` gates nothing.
    assert "other" not in _gated_successes(_synthetic_publish_job("publish"))
    assert _gated_successes(_synthetic_publish_job("lint")) == set()


def test_helper_version_probe_derivations_see_the_read_and_the_guard() -> None:
    check = _synthetic_publish_job("version-check")

    # Both `grep … Cargo.toml | cut` reads are found — including the one the
    # workflow forgot to validate, which is the whole point of finding them.
    assert _cargo_version_reads(check) == {"VERSION", "UNCHECKED"}
    assert _cargo_version_reads(_synthetic_publish_job("lint")) == set()

    # Only the real guard counts; the commented-out one above it does not.
    assert _semver_validated_variables(check) == {"VERSION"}
    assert _cargo_version_reads(check) - _semver_validated_variables(check) == {"UNCHECKED"}
    assert _semver_validated_variables(_synthetic_publish_job("lint")) == set()

    assert _github_outputs_written(check) == {"should_publish"}
    assert _github_outputs_written(_synthetic_publish_job("lint")) == set()
    # `ghost` is declared from a step output nothing writes — the shape the
    # guard above exists to reject must actually be visible here.
    declared = check["outputs"]
    assert _STEP_OUTPUT_REF.findall(declared["ghost"]) == ["never_written"]
    assert _STEP_OUTPUT_REF.findall(declared["literal"]) == []


def test_helper_ci_wait_assertions_are_scoped_and_can_fail() -> None:
    publish = _synthetic_publish_job("publish")
    lines = _ci_poll_commands(publish)
    # The commented-out query does not count as the poll, so exactly one
    # command line carries it.
    assert len([line for line in lines if "actions/workflows/ci.yml/runs" in line]) == 1
    _assert_waits_for_ci_success(publish)

    # A job that never polls ci.yml must raise rather than pass vacuously.
    with pytest.raises(AssertionError, match="polls ci.yml runs in 0 steps"):
        _ci_poll_commands(_synthetic_publish_job("lint"))

    # Each of the three requirements must be independently able to fail.
    for script, expected in (
        (
            'line=$(gh api "repos/x/actions/workflows/ci.yml/runs?head_sha=$SHA")\n'
            '[ "$conclusion" = "success" ] || exit 1\n',
            "event=push",
        ),
        (
            'line=$(gh api "…/actions/workflows/ci.yml/runs?event=push")\n[ "$status" = "completed" ] || exit 1\n',
            "conclusion",
        ),
        (
            'line=$(gh api "…/actions/workflows/ci.yml/runs?event=push")\n[ "$conclusion" = "success" ] && exit 0\n',
            "exits non-zero",
        ),
    ):
        broken = _Job("synthetic.yml `broken`", {"steps": [{"run": script}]})
        with pytest.raises(AssertionError, match=expected):
            _assert_waits_for_ci_success(broken)


# --- job-level continue-on-error (doctrine RULES.md R1) ----------------------
#
# A *step*-level `continue-on-error` tolerates one fragile command. A
# *job*-level one makes the entire job structurally incapable of turning the
# build red — every gate inside it becomes decorative. `minimal-versions`
# carried one for two days while exiting 101, and two false claims were
# committed on its green before independent review caught it.
#
# So each one is an entry in `.github/workflows/doctrine-allowlist.txt`, with
# the reason and the compensating check written down. The allowlist is checked
# in *both* directions: an unlisted flag is a failure, and so is a listed job
# that no longer carries the flag — an exemption that outlives its reason is
# how a temporary tolerance becomes permanent blindness.

DOCTRINE_ALLOWLIST = WORKFLOWS / "doctrine-allowlist.txt"


def _parse_allowlist(text: str) -> set[str]:
    entries = set()
    for line in text.splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            entries.add(line)
    return entries


def _jobs_with_job_level_continue_on_error(paths: list[Path]) -> set[str]:
    found = set()
    scanned = 0
    for path in paths:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        for name, job in (data.get("jobs") or {}).items():
            scanned += 1
            if isinstance(job, dict) and job.get("continue-on-error") not in (None, False):
                found.add(f"{path.name}:{name}")
    assert scanned, f"scanned no jobs across {[p.name for p in paths]} — the scan is broken"
    return found


def test_job_level_continue_on_error_is_allowlisted_and_the_allowlist_is_current() -> None:
    workflows = sorted(WORKFLOWS.glob("*.yml")) + sorted(WORKFLOWS.glob("*.yaml"))
    assert workflows, "found no workflow files — an empty scan is not a pass"
    flagged = _jobs_with_job_level_continue_on_error(workflows)
    allowed = _parse_allowlist(DOCTRINE_ALLOWLIST.read_text(encoding="utf-8"))

    unlisted = sorted(flagged - allowed)
    assert not unlisted, (
        f"job-level continue-on-error without an allowlist entry: {unlisted}. "
        f"These jobs cannot turn the build red, so any gate inside them is "
        f"decorative. Narrow the flag to the fragile steps, or add the entry to "
        f"{DOCTRINE_ALLOWLIST.name} with its reason and compensating check."
    )
    stale = sorted(allowed - flagged)
    assert not stale, (
        f"{DOCTRINE_ALLOWLIST.name} exempts jobs that no longer carry a "
        f"job-level continue-on-error: {stale}. Delete the entries — an "
        f"exemption that outlives its reason is how a temporary tolerance "
        f"becomes permanent blindness."
    )
    # The allowlist must not be a bare list: each entry is a decision, and a
    # decision with no recorded reason cannot be reviewed later.
    assert "COMPENSATING CHECK" in DOCTRINE_ALLOWLIST.read_text(encoding="utf-8")


def test_helper_continue_on_error_scan_and_allowlist_can_fail(tmp_path: Path) -> None:
    # Each branch must be independently able to fail, or the guard above is
    # only accidentally green.
    clean = tmp_path / "clean.yml"
    clean.write_text("jobs:\n  build:\n    runs-on: ubuntu-latest\n", encoding="utf-8")
    assert _jobs_with_job_level_continue_on_error([clean]) == set()

    flagged = tmp_path / "flagged.yml"
    flagged.write_text(
        "jobs:\n  build:\n    runs-on: ubuntu-latest\n    continue-on-error: true\n",
        encoding="utf-8",
    )
    assert _jobs_with_job_level_continue_on_error([flagged]) == {"flagged.yml:build"}

    # A step-level flag is the tolerated shape and must NOT be reported, or the
    # guard is unusable and gets deleted.
    step_level = tmp_path / "step.yml"
    step_level.write_text(
        "jobs:\n  build:\n    runs-on: ubuntu-latest\n"
        "    steps:\n      - run: flaky\n        continue-on-error: true\n",
        encoding="utf-8",
    )
    assert _jobs_with_job_level_continue_on_error([step_level]) == set()

    # A workflow with no jobs at all is a broken scan, not a clean result.
    empty = tmp_path / "empty.yml"
    empty.write_text("name: nothing\non: [push]\n", encoding="utf-8")
    with pytest.raises(AssertionError, match="scanned no jobs"):
        _jobs_with_job_level_continue_on_error([empty])

    # Comments and blank lines are not entries; real entries are.
    assert _parse_allowlist("# just a comment\n\n  a.yml:job  # trailing\n") == {"a.yml:job"}
    assert _parse_allowlist("# only comments\n") == set()


# --- the Java artifact's publish workflow -----------------------------------
#
# `publish_java.yml` is deliberately outside the release.yml guards above.
# Those reach for a `version-check` job that probes a registry and drives a
# `should_publish` output; the Java workflow is tag-triggered and has no such
# job, so folding it in would fail on a shape it deliberately does not have.
# Its own silent failure modes are different, and are guarded here.
#
# What is *already* covered generically, by whole-directory globs, and must not
# be duplicated: unescaped backticks in `run:` scripts, and job-level
# `continue-on-error`.

JAVA_PATH = WORKFLOWS / "publish_java.yml"
JAVA = _load_workflow(JAVA_PATH)

#: The gate expression every publication step must carry, in both directions:
#: the repository variable that says the namespace's first deployment has been
#: approved, or an explicit dispatch-time override.
JAVA_PUBLISH_GATE = "vars.JAVA_CENTRAL_PUBLISH_ENABLED == 'true' || inputs.publish"

#: Source of truth for the platforms the JAR promises to carry.
NATIVE_LIBRARY_JAVA = REPO_ROOT / "kglite-java/src/main/java/io/github/kkollsga/kglite/NativeLibrary.java"


def _java_job(name: str) -> _Job:
    return _job(JAVA, "publish_java.yml", name)


def _bundled_platforms_declared_in_java() -> set[str]:
    """`NativeLibrary.BUNDLED_PLATFORMS`, read out of the Java source.

    Read rather than restated: a list written down twice is a list that drifts,
    and the direction it drifts in here is silent — the loader tells a user
    their platform is bundled and the JAR does not carry it.
    """
    source = NATIVE_LIBRARY_JAVA.read_text(encoding="utf-8")
    body = re.search(r"BUNDLED_PLATFORMS\s*=\s*Set\.of\(([^;]*)\);", source, re.DOTALL)
    assert body, f"could not find BUNDLED_PLATFORMS in {NATIVE_LIBRARY_JAVA} — the scan is broken"
    platforms = set(re.findall(r'"([^"]+)"', body.group(1)))
    assert platforms, "BUNDLED_PLATFORMS parsed as empty — the scan is broken"
    return platforms


def _step_text(step: dict) -> str:
    """A step's commands *and* its ``env:`` values, as one searchable string.

    The gradle task this workflow deploys with depends on the trigger, so it is
    carried in an ``env:`` value rather than written into the ``run:`` script. A
    scan that read commands alone would find no publishing step at all and
    report the workflow clean.
    """
    env = " ".join(f"{name}={value}" for name, value in (step.get("env") or {}).items())
    return "\n".join([*_step_commands(step), env])


def test_java_matrix_builds_exactly_the_platforms_the_loader_promises() -> None:
    """The build matrix and `NativeLibrary.BUNDLED_PLATFORMS` must agree.

    A platform in the Java list but not the matrix ships a JAR whose loader
    looks for a resource nobody built: the consumer gets "no native library
    found" naming a platform we told them was bundled. The reverse builds and
    uploads a native the loader will never look for — dead weight nothing
    reports.
    """
    build = _java_job("build-native")
    legs = ((build.get("strategy") or {}).get("matrix") or {}).get("include") or []
    assert legs, "build-native declares no matrix legs — the scan is broken"

    matrix_platforms = {leg["platform"] for leg in legs}
    assert matrix_platforms == _bundled_platforms_declared_in_java(), (
        "publish_java.yml's build matrix and NativeLibrary.BUNDLED_PLATFORMS disagree: "
        f"matrix={sorted(matrix_platforms)}"
    )

    # Each leg's library file name has to match what the loader computes for
    # that platform, or the resource lands under a name nothing reads.
    expected = {"darwin": "libkglite_c.dylib", "linux": "libkglite_c.so", "windows": "kglite_c.dll"}
    for leg in legs:
        os_part = leg["platform"].split("-", 1)[0]
        assert leg["library"] == expected[os_part], (
            f"{leg['platform']} stages {leg['library']}, but the loader looks for {expected[os_part]}"
        )

    # And the step that inspects the built JAR must name every one of them, or
    # a platform can go missing from the artifact while the run stays green.
    inspected = "\n".join(_command_lines(_java_job("assemble")))
    for platform in matrix_platforms:
        assert re.search(rf"(?<![\w-]){re.escape(platform)}(?![\w-])", inspected), (
            f"the assemble job never checks the built JAR for {platform}"
        )


JAVA_SMOKE_ARGS = (
    '--enable-native-access=ALL-UNNAMED "-Dkglite.native.path=target/release/${{ matrix.library }}" '
    "-cp kglite-java/build/classes/java/main kglite-java/smoke/NativeSmoke.java"
)
JAVA_FLOOR_LEG = "matrix.platform == 'linux-x86_64'"


def test_java_every_native_is_loaded_on_its_own_runner_before_upload() -> None:
    """Each matrix leg loads the native it built and runs a query through it.

    The assemble job's test suite runs on Linux x86_64 only, so without this
    step the darwin, Windows and linux-aarch64 natives would ship having never
    been loaded. The step must run on every leg (no `if:`), must be able to
    fail, and must sit between the build and the upload, so a native that does
    not load never reaches the JAR. One leg repeats it on the JDK 22 floor.
    """
    build = _java_job("build-native")
    steps = _steps(build)
    platforms = {leg["platform"] for leg in build["strategy"]["matrix"]["include"]}

    # By path, not a bare `java`: on setup-java 6.1 the bare name resolved to an
    # older runner JVM that rejects --enable-native-access.
    smoke = _step_running(build, f'"${{{{ steps.jdk26.outputs.path }}}}/bin/java" {JAVA_SMOKE_ARGS}')
    assert "if" not in smoke, f"the smoke is skipped on some legs: {smoke.get('if')!r}"
    assert "continue-on-error" not in smoke

    cargo = _step_running(build, "cargo build -p kglite-c --release --features rdf")
    compile_java = _step_running(build, "gradle -p kglite-java compileJava")
    assert "if" not in compile_java
    uploads = _steps_using(build, "actions/upload-artifact@")
    assert len(uploads) == 1, "build-native should upload exactly one native per leg"
    order = [steps.index(step) for step in (cargo, compile_java, smoke, uploads[0])]
    assert order == sorted(order), "build, compile, smoke and upload must run in that order"

    source = (REPO_ROOT / "kglite-java" / "smoke" / "NativeSmoke.java").read_text(encoding="utf-8")
    assert 'graph.cypher("RETURN 1 AS x")' in source

    floor = _step_running(build, f'"${{{{ steps.jdk22.outputs.path }}}}/bin/java" {JAVA_SMOKE_ARGS}')
    assert floor.get("if") == JAVA_FLOOR_LEG
    assert "continue-on-error" not in floor
    assert "linux-x86_64" in platforms, "the JDK 22 leg names a platform the matrix does not build"
    jdk22 = [step for step in _steps_using(build, "actions/setup-java@") if step.get("id") == "jdk22"]
    assert len(jdk22) == 1, "no setup-java step with id jdk22"
    assert str(jdk22[0]["with"]["java-version"]) == "22"
    assert jdk22[0].get("if") == JAVA_FLOOR_LEG
    assert steps.index(cargo) < steps.index(floor) < steps.index(uploads[0])


def test_java_linux_natives_keep_a_conservative_glibc_floor() -> None:
    """Linux natives must not be built on the newest runner image.

    A JAR carries no platform tag, so there is no install-time compatibility
    check the way a wheel has one: a native linked against a newer glibc than
    the deployment provides fails inside `libraryLookup`, at runtime, in the
    user's application. `ubuntu-latest` follows the newest image and would
    silently raise that floor on a routine GitHub rollout, with nothing in this
    repository changing.
    """
    legs = ((_java_job("build-native").get("strategy") or {}).get("matrix") or {}).get("include") or []
    linux = [leg for leg in legs if leg["platform"].startswith("linux-")]
    assert linux, "no linux legs found — the scan is broken"
    for leg in linux:
        runner = leg["runner"]
        assert runner.startswith("ubuntu-22.04"), (
            f"{leg['platform']} builds on {runner}; pin an explicit older image so the glibc "
            "floor is a decision recorded here rather than whatever ubuntu-latest points at"
        )


def test_java_publication_is_gated_and_preconditions_run_first() -> None:
    """Every Central-deploying step carries the gate, and never runs unverified.

    Two silent shapes. A publish step whose `if:` drifted from the gate would
    upload on every tag, including before the portal has approved the
    namespace's first deployment — those pile up and nobody is told. And a
    publish that outran `verifyPublishable` would discover a missing signing key
    *after* the bundle is uploaded, which is the case that costs a manual repair.
    """
    steps = _steps(_java_job("assemble"))
    # The deploying task name arrives through an `env:` value (it depends on
    # the trigger), so a scan that read `run:` alone would find nothing and
    # report clean — the empty-scan guard below is what catches that.
    deploying = [step for step in steps if "MavenCentral" in _step_text(step)]
    assert deploying, "no Central-deploying step found in publish_java.yml — the scan is broken"

    verify = [step for step in steps if any("verifyPublishable" in line for line in _step_commands(step))]
    assert len(verify) == 1, f"expected exactly 1 verifyPublishable step, found {len(verify)}"
    assert verify[0] not in deploying, "the scan cannot tell verification from deployment"

    for step in deploying + verify:
        assert JAVA_PUBLISH_GATE in str(step.get("if", "")), (
            f"step {step.get('name')!r} runs under a different condition than "
            f"`{JAVA_PUBLISH_GATE}`; the verification and the deployment can then diverge and a "
            "bundle can go out unverified"
        )

    assert steps.index(verify[0]) < min(steps.index(step) for step in deploying), (
        "verifyPublishable must run before anything is uploaded to Central"
    )

    # Both the verification and the deployment need the credentials and the
    # key; a step missing one of them fails after the work, not before it.
    for step in deploying + verify:
        env = step.get("env") or {}
        for name in (
            "ORG_GRADLE_PROJECT_mavenCentralUsername",
            "ORG_GRADLE_PROJECT_mavenCentralPassword",
            "ORG_GRADLE_PROJECT_signingInMemoryKey",
            "ORG_GRADLE_PROJECT_signingInMemoryKeyPassword",
        ):
            assert name in env, f"step {step.get('name')!r} does not receive {name}"


def test_java_release_path_requires_a_complete_native_set() -> None:
    """`-PrequireAllNatives=true` must be on every gradle command that ships.

    Without it an absent platform is a build *warning*, which is the right
    default for a developer machine and exactly the wrong one for a release:
    the JAR publishes, the run is green, and the platform is discovered missing
    by whoever tries to load it. This flag is the compensating check that makes
    that case red.
    """
    gradle_lines = [line for line in _command_lines(_java_job("assemble")) if line.startswith("gradle ")]
    assert gradle_lines, "the assemble job runs no gradle command — the scan is broken"
    for line in gradle_lines:
        assert "-PrequireAllNatives=true" in _tokens(line), (
            f"gradle command ships without a complete-natives gate: {line}"
        )


def test_java_tag_and_workspace_version_cannot_disagree() -> None:
    """The tag-triggered run must assert the tag matches Cargo.toml.

    The artifact's version comes from `[workspace.package]`, not from the tag.
    A tag pushed against a tree that was never bumped would publish the
    *previous* version's coordinate to Central — permanent, and invisible until
    someone compares the two. Same `grep … | cut` trap as the wheel workflows'
    version probe: the pipeline reports cut's status, so an empty read has to be
    rejected before it is compared.
    """
    assemble = _java_job("assemble")
    guards = [step for step in _steps(assemble) if any("GITHUB_REF_NAME" in line for line in _step_commands(step))]
    assert len(guards) == 1, f"expected exactly 1 tag/version guard, found {len(guards)}"
    commands = _step_commands(guards[0])
    joined = "\n".join(commands)
    assert SEMVER_GUARD in joined, "the tag guard compares a version it never validated"
    compared = [line for line in commands if "$VERSION" in line and "$TAG_VERSION" in line and "!=" in line]
    assert compared, f"the guard never compares the tag to the workspace version:\n{joined}"
    # Two failure branches — an unreadable version and a mismatched one — so two
    # non-zero exits. A single `exit 1` shared by both is how the mismatch
    # branch came to only *print* while the run carried on and published.
    assert commands.count("exit 1") >= 2, (
        f"the tag guard has {commands.count('exit 1')} non-zero exits; both the unreadable-version "
        f"and the mismatched-tag branches must abort:\n{joined}"
    )
    assert "startsWith(github.ref, 'refs/tags/v')" in str(guards[0].get("if", "")), (
        "the tag guard must be scoped to tag runs, or workflow_dispatch can never run"
    )


def test_java_artifact_uploads_cannot_be_empty() -> None:
    """Every upload in the Java workflow must fail on an empty result.

    The default `warn` produces the worst combination available: a green job, an
    artifact that exists, and nothing in it. Downstream the assemble job would
    then stage an empty directory for a platform.
    """
    uploads = _upload_steps(JAVA)
    assert uploads, "publish_java.yml uploads nothing — the scan is broken"
    for job_name, step in uploads:
        assert (step.get("with") or {}).get("if-no-files-found") == "error", (
            f"publish_java.yml `{job_name}` uploads without `if-no-files-found: error`"
        )


def test_helper_java_platform_derivations_can_fail(tmp_path: Path) -> None:
    # The two derivations above are only trustworthy if an empty or malformed
    # source is a failure rather than a clean pass.
    global NATIVE_LIBRARY_JAVA
    original = NATIVE_LIBRARY_JAVA
    try:
        NATIVE_LIBRARY_JAVA = tmp_path / "NativeLibrary.java"
        NATIVE_LIBRARY_JAVA.write_text("class NativeLibrary {}\n", encoding="utf-8")
        with pytest.raises(AssertionError, match="the scan is broken"):
            _bundled_platforms_declared_in_java()

        NATIVE_LIBRARY_JAVA.write_text("static final Set<String> BUNDLED_PLATFORMS = Set.of();\n", encoding="utf-8")
        with pytest.raises(AssertionError, match="parsed as empty"):
            _bundled_platforms_declared_in_java()

        NATIVE_LIBRARY_JAVA.write_text(
            'static final Set<String> BUNDLED_PLATFORMS =\n Set.of("a-b", "c-d");\n', encoding="utf-8"
        )
        assert _bundled_platforms_declared_in_java() == {"a-b", "c-d"}
    finally:
        NATIVE_LIBRARY_JAVA = original

    # `_step_text` must see an env-only mention, which is the whole reason it
    # exists — a commands-only reader reports the publish scan clean.
    assert "MavenCentral" in _step_text({"run": "gradle $TASK", "env": {"TASK": "publishToMavenCentral"}})
    assert "MavenCentral" not in _step_text({"run": "gradle build"})


def test_ci_stable_toolchain_tracks_latest() -> None:
    """Every stable job reads one RUST_STABLE value, and by policy (2026-10-19)
    that value is the latest stable. Floating each job on its own `@stable`
    would scatter the knob; holding a release back means setting an exact
    version in that one place. `make check-toolchain-fresh` keeps local on the
    same toolchain, since clippy verdicts diverge when one side updates first."""
    ci_value = CI.get("env", {}).get("RUST_STABLE")
    assert ci_value == "stable", f"ci.yml env.RUST_STABLE is {ci_value!r}; policy is the latest stable"
    toolchain_steps = [step for job in CI["jobs"].values() for step in _steps_using(job, "dtolnay/rust-toolchain")]
    assert toolchain_steps, "no Rust toolchain installs found"
    for step in toolchain_steps:
        toolchain = step.get("with", {}).get("toolchain")
        assert toolchain and toolchain != "stable", "a job names `stable` itself instead of reading RUST_STABLE"
    # `env` is per workflow file. scheduled.yml referenced RUST_STABLE without
    # defining it after the 2026-08-26 split, and both stable jobs failed at
    # toolchain install ("'toolchain' is a required input") on every weekly
    # run until 2026-09-14. Any workflow that reads it must define it, and to
    # ci.yml's value, or a hold-back set in ci.yml silently misses it.
    for path in sorted(WORKFLOWS.glob("*.yml")):
        if "env.RUST_STABLE" not in path.read_text(encoding="utf-8"):
            continue
        value = yaml.safe_load(path.read_text(encoding="utf-8")).get("env", {}).get("RUST_STABLE")
        assert value == ci_value, f"{path.name} reads env.RUST_STABLE but defines {value!r}; ci.yml has {ci_value!r}"


def test_dedup_gates_are_consistent() -> None:
    """Every dedup-gated job must carry the fresh-check `if` (a `needs`
    without the `if` re-runs anyway; an `if` without the `needs` reads an
    empty output and NEVER runs). Deliberate exemptions: rustsec-audit
    (advisories move independent of the SHA), the schedule-only jobs (never
    run on push), msrv (skips transitively via msrv-matrix), ci-success."""
    ci = yaml.safe_load((WORKFLOWS / "ci.yml").read_text(encoding="utf-8"))
    exempt = {
        "dedup",
        "rustsec-audit",
        "msrv",
        "ci-success",
    }
    fresh_if = "needs.dedup.outputs.fresh == 'true'"
    for job, spec in ci["jobs"].items():
        gated_needs = "dedup" in (spec.get("needs") or [])
        gated_if = fresh_if in str(spec.get("if", ""))
        if job == "ci-success":
            assert gated_needs, "ci-success must aggregate dedup"
            continue
        if job in exempt:
            assert not gated_needs, f"{job} is exempt from dedup but gated"
        else:
            assert gated_needs and gated_if, f"{job}: dedup gating incomplete (needs={gated_needs}, if={gated_if})"


@pytest.mark.parametrize(
    "removed",
    ["scripts.parity_ownership", "--parity-owner storage-parity", "tests/test_cypher_scalar_storage_golden.py"],
)
def test_parity_execution_guard_rejects_missing_owner_or_target(monkeypatch, removed):
    from copy import deepcopy

    original = _ci_job
    parity = deepcopy(original("storage-parity"))
    changed = False
    for step in parity["steps"]:
        if removed in step.get("run", ""):
            step["run"] = step["run"].replace(removed, "")
            changed = True
    assert changed, "mutation must change the actual invocation"
    monkeypatch.setattr(
        __import__(__name__, fromlist=["_ci_job"]),
        "_ci_job",
        lambda name: parity if name == "storage-parity" else original(name),
    )
    with pytest.raises((AssertionError, ValueError)):
        test_storage_and_disk_jobs_run_bounded_regression_targets()


#: Workflows whose output is a published artifact. Their Rust toolchain must be
#: the one CI tests, read from the same RUST_STABLE value: 0.19.3 shipped from
#: rustc 1.99 while every CI job ran 1.98 because the two were set separately.
SHIPPING_WORKFLOWS = ("release.yml", "publish_java.yml", "publish_node.yml")
PINNED_TOOLCHAIN = "${{ env.RUST_STABLE }}"


def test_shipped_artifacts_build_on_the_ci_toolchain() -> None:
    ci_pin = CI.get("env", {}).get("RUST_STABLE")
    checked = 0
    for name in SHIPPING_WORKFLOWS:
        workflow = _load_workflow(WORKFLOWS / name)
        assert workflow.get("env", {}).get("RUST_STABLE") == ci_pin, f"{name} does not set RUST_STABLE={ci_pin!r}"
        for job_name, job in workflow["jobs"].items():
            for step in job.get("steps", []):
                uses = step.get("uses", "")
                if uses.startswith("dtolnay/rust-toolchain@"):
                    key = "toolchain"
                elif uses.startswith("PyO3/maturin-action@"):
                    key = "rust-toolchain"
                else:
                    continue
                checked += 1
                assert step.get("with", {}).get(key) == PINNED_TOOLCHAIN, (
                    f"{name} `{job_name}` builds with {step.get('with', {}).get(key)!r}, not {PINNED_TOOLCHAIN}"
                )
    assert checked >= 10, f"found only {checked} toolchain installs across {SHIPPING_WORKFLOWS}; the scan is broken"


def test_perf_ab_pin_legs_build_on_the_pinned_toolchain() -> None:
    """perf_ab.yml's runner-host and manylinux-pin legs stand for the shipped
    toolchain; only the declared alternative leg may differ. The workflow-level
    pin is held equal to ci.yml by `test_ci_stable_toolchain_is_pinned`; this
    holds each build step to that pin, which a literal would silently bypass."""
    workflow = _load_workflow(WORKFLOWS / "perf_ab.yml")
    toolchains = []
    for job in workflow["jobs"].values():
        for step in job.get("steps", []):
            uses = step.get("uses", "")
            if uses.startswith("dtolnay/rust-toolchain@"):
                toolchains.append(step.get("with", {}).get("toolchain"))
            elif uses.startswith("PyO3/maturin-action@"):
                toolchains.append(step.get("with", {}).get("rust-toolchain"))
    alt = "${{ env.ALT_TOOLCHAIN }}"
    assert toolchains.count(alt) == 1, toolchains
    pinned = [t for t in toolchains if t != alt]
    assert len(pinned) >= 2 and all(t == PINNED_TOOLCHAIN for t in pinned), toolchains


def test_perf_candidate_builds_like_the_published_linux_wheel() -> None:
    """The perf gate measures the build users install: the release's x86_64 gnu
    cell (manylinux2014 container, pinned toolchain), not a runner-host build
    with a different gcc and glibc."""
    perf = _ci_job("perf-regression")
    builds = _steps_using(perf, "PyO3/maturin-action@")
    assert len(builds) == 1, f"perf-regression has {len(builds)} maturin-action builds, expected 1"
    build = builds[0]["with"]
    release_jobs = _load_workflow(WORKFLOWS / "release.yml")["jobs"]
    shipped = [
        cell
        for cell in release_jobs["wheels-linux"]["strategy"]["matrix"]["include"]
        if cell["target"] == "x86_64-unknown-linux-gnu"
    ]
    assert len(shipped) == 1
    assert build["target"] == shipped[0]["target"]
    assert str(build["manylinux"]) == str(shipped[0]["manylinux"])
    assert build["rust-toolchain"] == PINNED_TOOLCHAIN
    assert not [line for line in _command_lines(perf) if "maturin build" in line], (
        "perf-regression still builds the candidate on the runner host"
    )


def test_perf_ab_diagnostic_runs_only_by_hand_or_by_its_label() -> None:
    """The build-environment A/B is a one-off diagnostic: by dispatch, or by
    the `perf-ab` label on a PR (so it can run from the PR head before a
    release). Without the label guard it would run on every labelled PR
    event. Five variants on one runner, each build in its own target dir so
    the container builds cannot reuse the host's compiled objects."""
    workflow = _load_workflow(WORKFLOWS / "perf_ab.yml")
    triggers = workflow.get("on", workflow.get(True))
    assert set(triggers) == {"workflow_dispatch", "pull_request"}, triggers
    assert triggers["pull_request"] == {"types": ["labeled"]}, triggers["pull_request"]
    assert set(workflow["jobs"]) == {"ab", "bisect"}, set(workflow["jobs"])
    job = workflow["jobs"]["ab"]
    assert job.get("if") == (
        "(github.event_name == 'workflow_dispatch' && inputs.mode == 'ab') || github.event.label.name == 'perf-ab'"
    ), job.get("if")
    # A label-triggered run has no inputs; each must fall back to the dispatch default.
    inputs = triggers["workflow_dispatch"]["inputs"]
    assert inputs["mode"]["default"] == "ab" and inputs["mode"]["options"] == ["ab", "bisect"], inputs["mode"]
    env = job["env"]
    for name, var in (
        ("source_ref", "SOURCE_REF"),
        ("published_version", "PUBLISHED_VERSION"),
        ("alt_toolchain", "ALT_TOOLCHAIN"),
        ("cells", "CELLS"),
    ):
        assert env[var] == f"${{{{ inputs.{name} || '{inputs[name]['default']}' }}}}", env[var]
    # One kglite per interpreter: a pip command naming two kglite versions asks
    # one resolver for both and fails (run 37376164682, ResolutionImpossible).
    for line in _command_lines(job):
        if "pip" in line:
            pins = re.findall(r"kglite==", line)
            assert len(pins) <= 1, f"one pip command names {len(pins)} kglite versions: {line}"
    # A step without a working-directory runs in the checkout, so an import
    # there must leave it and keep the cwd off sys.path.
    _assert_imports_kglite_outside_the_checkout(job)
    # Five variants, five venvs, each installed once.
    installs = [line for line in _command_lines(job) if line.startswith("install ")]
    variants = [_tokens(line)[1] for line in installs]
    assert variants == ["ref-0.13.2", "published", "runner", "manylinux-pin", "manylinux-alt"], variants
    # An empty or partial capture set must fail the run, not upload nothing.
    summary = _step_running(job, "python - <<'PY' | tee -a \"$GITHUB_STEP_SUMMARY\"")
    assert "raise SystemExit" in summary["run"] and "A/B incomplete" in summary["run"]
    builds = _steps_using(job, "PyO3/maturin-action@")
    assert len(builds) == 2
    target_dirs = [step["with"]["args"].split("--target-dir ")[1] for step in builds]
    host = [line for line in _command_lines(job) if line.startswith("maturin build")]
    assert len(host) == 1
    target_dirs.append(host[0].split("--target-dir ")[1])
    assert len(set(target_dirs)) == 3, target_dirs


def _assert_imports_kglite_outside_the_checkout(job: dict) -> None:
    """Nothing imports kglite from the workspace root, where the repo's own
    kglite/ source package shadows the installed wheel (run 37380875100)."""
    importers = 0
    for step in _steps(job):
        outside = str(step.get("working-directory", "")).startswith("${{ runner.temp }}")
        for line in _step_commands(step):
            if "import kglite" in line or "test_bench_core.py" in line and "pytest" in line:
                importers += 1
                assert outside or ('cd "$RUNNER_TEMP"' in line and " -P " in line), (
                    f"imports kglite from the checkout: {line}"
                )
    assert importers >= 2, "found no kglite imports to check; the scan is broken"


def test_perf_bisect_measures_only_published_wheels_in_isolation() -> None:
    """The bisect mode brackets the release that slowed a cell: published
    manylinux x86_64 wheels only, one venv and one pip download per version,
    each checked to be the version it claims, both rounds on one runner, and a
    missing capture fails the run instead of dropping a row from the table."""
    workflow = _load_workflow(WORKFLOWS / "perf_ab.yml")
    triggers = workflow.get("on", workflow.get(True))
    inputs = triggers["workflow_dispatch"]["inputs"]
    job = workflow["jobs"]["bisect"]
    assert job.get("if") == (
        "(github.event_name == 'workflow_dispatch' && inputs.mode == 'bisect') "
        "|| github.event.label.name == 'perf-bisect'"
    ), job.get("if")
    env = job["env"]
    for name, var in (("bisect_versions", "BISECT_VERSIONS"), ("cells", "CELLS")):
        assert env[var] == f"${{{{ inputs.{name} || '{inputs[name]['default']}' }}}}", env[var]
    defaults = inputs["bisect_versions"]["default"].split()
    assert len(defaults) >= 6 and all(re.fullmatch(r"\d+\.\d+\.\d+", v) for v in defaults), defaults
    as_tuples = [tuple(map(int, v.split("."))) for v in defaults]
    assert as_tuples == sorted(set(as_tuples)), f"bisect versions must be unique, oldest first: {defaults}"
    assert "0.13.2" not in defaults
    # Published wheels only: nothing is built, no toolchain installed.
    assert not _steps_using(job, "PyO3/maturin-action@")
    assert not _steps_using(job, "dtolnay/rust-toolchain@")
    assert not [line for line in _command_lines(job) if "maturin" in line]
    for line in _command_lines(job):
        if "pip" in line:
            assert len(re.findall(r"kglite==", line)) <= 1, f"one pip command names several kglite versions: {line}"
    fetch = [line for line in _command_lines(job) if line.startswith("find ") and "kglite-$1-" in line]
    assert len(fetch) == 1 and "manylinux*x86_64" in fetch[0], fetch
    _assert_imports_kglite_outside_the_checkout(job)
    # Every venv's kglite must be exactly the version it was installed for.
    installs = [line for line in _command_lines(job) if line.startswith("install ")]
    assert installs == [
        'install "$REFERENCE_VERSION" "$(fetch "$REFERENCE_VERSION")" "$REFERENCE_VERSION"',
        'install "$v" "$(fetch "$v")" "$v"',
    ], installs
    install_body = "\n".join(_command_lines(job))
    assert '[ "$got" = "$want" ] || { echo "::error::$variant has kglite $got, expected $want"; exit 1; }' in (
        install_body
    )
    assert 'test -n "$wheel" || { echo "::error::no manylinux x86_64 wheel for $variant"; exit 1; }' in install_body
    # Two rounds, the second reversed, on this one runner.
    bench = _step_running(job, "for round in 1 2; do")
    assert 'order=("${reversed[@]}")' in bench["run"]
    # An empty or partial capture set must fail the run, not upload nothing.
    summary = _step_running(job, "python - <<'PY' | tee -a \"$GITHUB_STEP_SUMMARY\"")
    assert "raise SystemExit" in summary["run"] and "bisect incomplete" in summary["run"]
    assert "if missing or uneven or not names:" in summary["run"]
    (upload,) = _steps_using(job, "actions/upload-artifact@")
    assert upload.get("if") == "always()" and upload["with"]["if-no-files-found"] == "error"


# --- the Node artifact: CI job and publish workflow --------------------------
#
# `publish_node.yml` ships eight npm packages (a loader plus seven per-platform
# addons). Its silent failure modes: a platform leg that is allowed to fail (a
# partial set is a broken install for that platform), the `test-hooks` feature
# reaching a published addon, publication outrunning the gate, and an install
# check that passes on a machine that had a compiler after all.

NODE_PATH = WORKFLOWS / "publish_node.yml"
NODE = _load_workflow(NODE_PATH)
NODE_CRATE = REPO_ROOT / "crates" / "kglite-node"
NODE_PUBLISH_GATE = "vars.NPM_PUBLISH_ENABLED == 'true' || inputs.publish"

#: napi target triple -> platform package suffix, the names the loader requires.
NODE_PLATFORMS = {
    "aarch64-apple-darwin": "darwin-arm64",
    "x86_64-apple-darwin": "darwin-x64",
    "x86_64-unknown-linux-gnu": "linux-x64-gnu",
    "aarch64-unknown-linux-gnu": "linux-arm64-gnu",
    "x86_64-unknown-linux-musl": "linux-x64-musl",
    "aarch64-unknown-linux-musl": "linux-arm64-musl",
    "x86_64-pc-windows-msvc": "win32-x64-msvc",
}


def _node_job(name: str) -> _Job:
    return _job(NODE, "publish_node.yml", name)


def _node_package_json() -> dict:
    import json

    return json.loads((NODE_CRATE / "package.json").read_text(encoding="utf-8"))


def _all_node_steps() -> list[tuple[str, dict]]:
    return [(job_name, step) for job_name, job in NODE["jobs"].items() for step in _steps(job)]


def test_node_ci_leg_is_a_blocking_gate() -> None:
    """The kglite-node job builds the addon in debug and runs the suite.

    Debug keeps the engine's debug assertions live; `test-hooks` is what the
    panic-containment test needs. Neither step may tolerate failure at step or
    job level, or the suite becomes decorative. `ci-success` wiring is covered
    by the derived `test_ci_success_needs_every_job_defined_in_ci_yml`.
    """
    job = _ci_job("kglite-node")
    assert _steps_using(job, "actions/setup-node@"), "kglite-node sets up no Node"
    assert _steps_using(job, "dtolnay/rust-toolchain"), "kglite-node installs no Rust"
    _assert_runs(job, "npx napi build --platform --features test-hooks")
    _assert_runs(job, "node --test 'crates/kglite-node/__test__/*.test.mjs'")
    build_step = _step_running(job, "npx napi build --platform --features test-hooks")
    suite_step = _step_running(job, "node --test 'crates/kglite-node/__test__/*.test.mjs'")
    assert "--release" not in build_step["run"], "the CI correctness build must stay debug"
    assert _steps(job).index(build_step) < _steps(job).index(suite_step)
    assert job.get("continue-on-error") is None, "job-level continue-on-error makes every gate inside it decorative"
    assert [s for s in _steps(job) if s.get("continue-on-error") is True] == []
    assert "kglite-node" in _ci_job("ci-success")["needs"]


def test_node_matrix_builds_exactly_the_napi_targets_on_native_runners() -> None:
    """One leg per napi target, all native, none tolerated, glibc floor pinned."""
    targets = set(_node_package_json()["napi"]["targets"])
    assert targets == set(NODE_PLATFORMS), (
        f"package.json napi.targets {sorted(targets)} and NODE_PLATFORMS disagree; update both together"
    )
    build = _node_job("build")
    legs = build["strategy"]["matrix"]["include"]
    assert {leg["platform"] for leg in legs} == set(NODE_PLATFORMS.values())
    assert len(legs) == len(NODE_PLATFORMS)
    for leg in legs:
        assert leg["runner"].startswith(("macos-", "ubuntu-22.04", "windows-")), leg
        if leg["platform"].startswith("linux-"):
            assert leg["runner"].startswith("ubuntu-22.04"), f"{leg['platform']} must pin the glibc floor image"
        if leg["platform"].endswith("-gnu"):
            assert leg.get("glibc_floor") == "2.35", f"{leg['platform']} does not assert the glibc floor"
        if leg["platform"].endswith("-musl"):
            assert leg.get("musl") is True
    assert "fail-fast" in build["strategy"] and build["strategy"]["fail-fast"] is False
    text = NODE_PATH.read_text(encoding="utf-8")
    for emulation in ("setup-qemu", "qemu-user", "--platform linux/"):
        assert emulation not in text, f"publish_node.yml emulates ({emulation}); legs must be native"


def test_node_workflow_tolerates_no_failure_anywhere() -> None:
    """Every leg is must-pass: a partial platform set breaks that platform's installs."""
    for job_name, job in NODE["jobs"].items():
        assert job.get("continue-on-error") is None, f"publish_node.yml `{job_name}` tolerates failure"
    assert [(j, s.get("name")) for j, s in _all_node_steps() if "continue-on-error" in s] == []


def test_node_published_builds_exclude_test_hooks_and_prove_it() -> None:
    """`test-hooks` exports `__panic`; it must not be in any published addon.

    The release build must not request the feature, and every leg must run the
    smoke that fails when `__panic` is exported or its message is in the binary.
    """
    for job_name, step in _all_node_steps():
        blob = " ".join([str(step.get("run", "")), str(step.get("with", "")), str(step.get("env", ""))])
        assert "--features" not in blob and "-F " not in blob and "all-features" not in blob, (
            f"publish_node.yml `{job_name}` step {step.get('name')!r} selects cargo features; "
            "published addons build with the default feature set"
        )
    build = _node_job("build")
    builds = [s for s in _steps(build) if any("napi build" in line for line in _step_commands(s))]
    assert len(builds) == 1, "expected one addon build step shared by every leg (musl builds in Alpine inside it)"
    for step in builds:
        assert any("napi build --platform --release" in line for line in _step_commands(step)), step.get("name")
    smokes = [s for s in _steps(build) if any("node scripts/smoke.cjs" in line for line in _step_commands(s))]
    assert {s.get("if") for s in smokes} == {"${{ !matrix.musl }}", "${{ matrix.musl }}"}, (
        "the smoke must run on both the native and the Alpine legs"
    )
    for step in smokes:
        assert "continue-on-error" not in step
    uploads = _steps_using(build, "actions/upload-artifact@")
    assert len(uploads) == 1
    steps = _steps(build)
    assert max(steps.index(s) for s in smokes) < steps.index(uploads[0]), "the smoke must run before the upload"
    smoke_src = (NODE_CRATE / "scripts" / "smoke.cjs").read_text(encoding="utf-8")
    assert "'__panic' in addon" in smoke_src and "deliberate test panic" in smoke_src
    lib_src = (NODE_CRATE / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "deliberate test panic" in lib_src, "the byte-level check names a message the hook no longer carries"


def test_node_install_is_verified_without_a_toolchain_on_both_architectures() -> None:
    """AC1: a clean amd64 and arm64 container installs the packed tarballs offline."""
    verify = _node_job("verify")
    legs = verify["strategy"]["matrix"]["include"]
    pairs = {(leg["image"], leg["runner"]) for leg in legs}
    assert pairs == {
        ("node:22-slim", "ubuntu-22.04"),
        ("node:22-slim", "ubuntu-22.04-arm"),
        ("node:22-alpine", "ubuntu-22.04"),
        ("node:22-alpine", "ubuntu-22.04-arm"),
    }
    assert {leg["expect"] for leg in legs} == {
        f"kglite-node-{p}" for p in NODE_PLATFORMS.values() if p.startswith("linux-")
    }
    script = (NODE_CRATE / "scripts" / "verify-offline.sh").read_text(encoding="utf-8")
    lines = list(_logical_lines(script))
    install = next(i for i, line in enumerate(lines) if line.startswith("npm install --offline"))
    absent = next(
        i for i, line in enumerate(lines) if line.startswith("for tool in") and "cargo" in line and " cc " in line
    )
    assert absent < install, "toolchain absence must be asserted before the install"
    assert any("exit 1" in line for line in lines[absent : absent + 6])
    assert any(line.startswith("node smoke.cjs") for line in lines)
    assert not any(line.startswith("npm install") and "--offline" not in line for line in lines)


def test_node_publication_is_gated_ordered_and_tokenless() -> None:
    """Publish only from a v* tag under the variable/input gate, platforms before main."""
    publish = _node_job("publish")
    cond = str(publish.get("if"))
    assert NODE_PUBLISH_GATE in cond and "startsWith(github.ref, 'refs/tags/v')" in cond, cond
    assert set(publish["needs"]) >= {"version-check", "build", "pack", "verify"}
    assert publish["permissions"].get("id-token") == "write"
    assert "NODE_AUTH_TOKEN" not in NODE_PATH.read_text(encoding="utf-8"), "publishing must use trusted publishing"
    for job_name, job in NODE["jobs"].items():
        if job_name != "publish":
            assert "id-token" not in (job.get("permissions") or {}), f"`{job_name}` has an OIDC token it does not need"
            publishing = [s for s in _steps(job) if any("npm publish" in c for c in _step_commands(s))]
            assert publishing == [], f"`{job_name}` publishes outside the gated job"
    commands = _command_lines(publish)
    assert any(c.startswith("npm publish") and "--provenance" in c and "--access public" in c for c in commands)
    assert not any(c.startswith("npm publish") and "--dry-run" in c for c in commands)
    loop = next(i for i, c in enumerate(commands) if c.startswith("for tgz in kglite-node-*-"))
    main = next(i for i, c in enumerate(commands) if c == 'publish_one "kglite-node-$VERSION.tgz"')
    assert loop < main, "the main package must be published after every platform package"
    assert any(c.startswith("npm install -g npm@") for c in commands)
    assert "11.5.1" in "\n".join(commands), "the npm >= 11.5.1 floor is not asserted"
    skipped = _node_job("publish-skipped")
    assert NODE_PUBLISH_GATE in str(skipped.get("if")), "the skip notice must be the exact complement of the gate"


def test_node_tag_and_workspace_version_cannot_disagree() -> None:
    check = _node_job("version-check")
    steps = [s for s in _steps(check) if any("GITHUB_REF_NAME" in c for c in _step_commands(s))]
    assert len(steps) == 1
    commands = _step_commands(steps[0])
    joined = "\n".join(commands)
    assert SEMVER_GUARD in joined
    assert any("$VERSION" in c and "$TAG_VERSION" in c and "!=" in c for c in commands), joined
    assert commands.count("exit 1") >= 2, joined


def test_node_artifact_uploads_cannot_be_empty() -> None:
    uploads = _upload_steps(NODE)
    assert len(uploads) >= 2, "publish_node.yml uploads nothing — the scan is broken"
    for job_name, step in uploads:
        assert (step.get("with") or {}).get("if-no-files-found") == "error", job_name


def test_java_publish_is_scheduled_twice_monthly_and_decoupled_from_release_train() -> None:
    """Java fat JARs (~31 MB) stay under Maven Central's monthly quota via a 2nd/16th schedule."""
    tag_release = _release_job("tag-release")
    java_dispatches = [c for c in _command_lines(tag_release) if "publish_java.yml" in c]
    assert not java_dispatches, f"release.yml still dispatches publish_java.yml on every release: {java_dispatches}"

    triggers = JAVA.get("on", JAVA.get(True))
    schedules = triggers.get("schedule") or []
    assert any(entry.get("cron") == "0 6 2,16 * *" for entry in schedules), (
        f"publish_java.yml must schedule 2nd and 16th of each month; got {schedules!r}"
    )

    vc = _java_job("version-check")
    vc_script = "\n".join(_command_lines(vc))
    assert "2027-01-02" in vc_script, "version-check must enforce the 2027-01-02 start date"
    assert "repo1.maven.org/maven2/io/github/kkollsga/kglite/" in vc_script
    assert "should_build=false" in vc_script and "should_build=true" in vc_script
    assert "HTTP_CODE" in vc_script and "exit 1" in vc_script

    for job_name in ("build-native", "assemble"):
        job = _java_job(job_name)
        assert "version-check" in (job.get("needs") or []), f"{job_name} must need version-check"
        assert "needs.version-check.outputs.should_build == 'true'" in str(job.get("if", ""))
        checkouts = _steps_using(job, "actions/checkout@")
        assert len(checkouts) == 1
        assert (checkouts[0].get("with") or {}).get("ref") == "${{ needs.version-check.outputs.ref }}"


def test_node_publish_is_dispatched_by_the_release_train_on_the_tag() -> None:
    tag_release = _release_job("tag-release")
    dispatches = [c for c in _command_lines(tag_release) if "publish_node.yml" in c]
    assert len(dispatches) == 1, dispatches
    assert dispatches[0].startswith("gh workflow run publish_node.yml")
    assert '--ref "v${{ needs.version-check.outputs.version }}"' in dispatches[0], (
        "the Node publish must run on the release tag, not on whatever main has become"
    )
    assert tag_release["permissions"].get("actions") == "write"
    triggers = NODE.get("on", NODE.get(True))
    assert set(triggers) == {"workflow_dispatch", "pull_request"}, (
        "a tag trigger would double-publish next to the dispatch"
    )
    # The PR trigger only exercises the build and verify legs; it must stay
    # scoped to the Node package and never be a push trigger.
    assert set(triggers["pull_request"]["paths"]) == {
        "crates/kglite-node/**",
        ".github/workflows/publish_node.yml",
    }, triggers["pull_request"]


def test_windows_clippy_runs_in_the_native_lifecycle_job() -> None:
    """Linux-only clippy cannot see dead code or unused imports behind a `cfg(unix)` gate."""
    job = _ci_job("native-lifecycle-locks")
    assert "windows-latest" in job["strategy"]["matrix"]["os"]
    step = _step_running(job, "cargo clippy -p kglite -p kglite-bolt-server --all-targets -- -D warnings")
    assert step.get("if") == "runner.os == 'Windows'", step
    assert "continue-on-error" not in step and "continue-on-error" not in job
    # A minimal toolchain has no clippy: the step then fails with
    # "'cargo-clippy.exe' is not installed", which is not a lint verdict.
    toolchains = [s for s in _steps(job) if "rust-toolchain" in str(s.get("uses", ""))]
    assert toolchains, "the job installs no Rust toolchain"
    assert "clippy" in str(toolchains[0].get("with", {}).get("components", "")), toolchains[0]


def test_every_copied_benchmark_harness_gets_the_nodeid_hook():
    """pytest-benchmark 5.3.0 reads `Node._nodeid`, which pytest 9.2 removed.
    The hook lives in a conftest, and a harness copied out of the checkout
    brings no conftest of its own, so each copy step must add one."""
    for path in ("ci.yml", "perf_ab.yml"):
        text = (WORKFLOWS / path).read_text(encoding="utf-8")
        harness_copies = re.findall(
            r"cp tests/benchmarks/(test_bench_\w+\.py) \"?(\$[A-Z_]+/[\w-]+|\$HARNESS_DIR)", text
        )
        hooks = text.count("cp tests/benchmarks/harness_conftest.py")
        assert harness_copies, path
        assert hooks == len(harness_copies), f"{path}: {len(harness_copies)} harness copies, {hooks} hook copies"
