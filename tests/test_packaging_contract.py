"""Source contracts for Python extras and their CI consumers.

These tests deliberately inspect the project files without importing KGLite.
They catch metadata drift before a wheel is built; CI separately installs a
real wheel in a clean environment to prove the declared dependencies work.
"""

from __future__ import annotations

import ast
from pathlib import Path
import re
import subprocess
import sys
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = REPO_ROOT / "pyproject.toml"
WORKFLOWS = REPO_ROOT / ".github" / "workflows"


def _optional_dependency_blocks() -> dict[str, str]:
    text = PYPROJECT.read_text(encoding="utf-8")
    section = text.split("[project.optional-dependencies]", maxsplit=1)[1]
    section = section.split("\n[", maxsplit=1)[0]
    blocks: dict[str, str] = {}
    for match in re.finditer(r"(?m)^(\w+)\s*=\s*\[(.*?)\]", section, re.DOTALL):
        blocks[match.group(1)] = match.group(2)
    return blocks


def _requirement_names(block: str) -> set[str]:
    # Each requirement is one double-quoted string; an environment marker may
    # contain single-quoted versions, so only the leading distribution name of
    # each string counts.
    return {match.group(1).lower().replace("_", "-") for match in re.finditer(r"\"([A-Za-z0-9_-]+)[^\"]*\"", block)}


def test_networkx_extra_declares_every_runtime_dependency() -> None:
    requirements = _requirement_names(_optional_dependency_blocks()["networkx"])
    assert requirements == {"networkx", "pandas"}


def test_pandas_workflows_have_a_named_extra() -> None:
    requirements = _requirement_names(_optional_dependency_blocks()["pandas"])
    assert requirements == {"pandas"}


def test_ci_only_installs_declared_project_extras() -> None:
    declared = set(_optional_dependency_blocks())
    referenced: set[str] = set()
    for workflow in WORKFLOWS.glob("*.yml"):
        text = workflow.read_text(encoding="utf-8")
        for match in re.finditer(r"(?<!\\)\.\[([^]]+)\]", text):
            referenced.update(part.strip() for part in match.group(1).split(","))

    assert referenced <= declared, f"workflow references undefined project extras: {sorted(referenced - declared)}"


def test_ci_exercises_networkx_bridge_dependencies() -> None:
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert ".[neo4j,networkx]" in ci


def test_classifiers_match_native_cpython_artifacts() -> None:
    text = PYPROJECT.read_text(encoding="utf-8")
    block = re.search(r"(?ms)^classifiers\s*=\s*(\[.*?\])", text)
    assert block is not None
    classifiers = set(ast.literal_eval(block.group(1)))
    assert "Programming Language :: Python :: Implementation :: CPython" in classifiers
    assert "Programming Language :: Python :: Implementation :: PyPy" not in classifiers
    assert "Operating System :: OS Independent" not in classifiers
    assert {
        "Operating System :: MacOS",
        "Operating System :: Microsoft :: Windows",
        "Operating System :: POSIX :: Linux",
    } <= classifiers


def test_wheel_policy_and_support_page_match_workflow() -> None:
    workflow = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    support = (REPO_ROOT / "docs" / "python" / "platform-support.md").read_text(encoding="utf-8")
    targets = set(re.findall(r"(?m)^\s+(?:-\s+)?target:\s+([\w-]+)\s*$", workflow))
    assert targets
    assert all(f"`{target}`" in support for target in targets)
    assert "continue-on-error: true" in workflow
    assert "uploads platform wheels" in support
    assert "source distribution" in support
    # The sdist is published and must be PROVEN usable, not merely produced.
    # Policy lives in docs/python/platform-support.md ("Wheel-first
    # distribution, with a tested source fallback"); this asserts the workflow
    # actually keeps that promise. Resolving the manifest is not enough — an
    # sdist that resolves and then fails to compile turns a clear "no matching
    # distribution" into a compile error inside a stranger's install log.
    assert "dist/*.tar.gz" in workflow
    assert "maturin sdist" in workflow
    assert "pip install --no-binary :all:" in workflow
    assert "tested source fallback" in support


def test_cp312_abi3_policy_does_not_claim_pypy_compatibility() -> None:
    cargo = (REPO_ROOT / "crates" / "kglite-py" / "Cargo.toml").read_text(encoding="utf-8")
    support = (REPO_ROOT / "docs" / "python" / "platform-support.md").read_text(encoding="utf-8")
    assert 'abi3 = ["pyo3/abi3-py312"]' in cargo
    assert "PyPy is not a supported published-artifact target" in support
    assert "requires a `pp312`-compatible artifact" in support


def test_bundled_mcp_entry_point_stays_declared() -> None:
    pyproject = PYPROJECT.read_text(encoding="utf-8")
    assert 'kglite-mcp-server = "kglite.mcp_server:main"' in pyproject


def test_bundled_cli_entry_point_stays_declared() -> None:
    pyproject = PYPROJECT.read_text(encoding="utf-8")
    assert 'kglite = "kglite.cli:main"' in pyproject


def test_installed_wheel_smoke_executes_console_script() -> None:
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    assert "/tmp/kglite-networkx-smoke/bin/kglite --help" in ci
    assert "/tmp/kglite-networkx-smoke/bin/kglite-mcp-server --help" in ci


def test_ci_compiles_packaged_optional_features_outside_workspace() -> None:
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    script = (REPO_ROOT / "scripts" / "check_packaged_features.sh").read_text(encoding="utf-8")
    consumer = REPO_ROOT / "tests" / "fixtures" / "rust-embed-consumer"
    assert "bash scripts/check_packaged_features.sh" in ci
    assert "cargo package -p kglite" in script
    assert "--features parallel-bz2" in script
    assert "tests/fixtures/rust-embed-consumer" in script
    assert "cargo run" in script
    assert "--locked" in script
    assert (consumer / "Cargo.lock").is_file()
    assert (consumer / "src" / "main.rs").is_file()


def test_rust_embedding_docs_use_the_packaged_api_paths() -> None:
    rust_docs = [
        REPO_ROOT / "docs" / "rust" / name
        for name in (
            "api-reference.md",
            "c-abi.md",
            "embedding.md",
            "implementing-a-binding.md",
            "index.md",
            "session.md",
        )
    ]
    combined = "\n".join(path.read_text(encoding="utf-8") for path in rust_docs)
    assert "kglite::api::io::load_file" in combined
    assert "kglite::api::io::save_graph" in combined
    assert "kglite::api::load_file" not in combined
    assert "kglite::api::save_graph" not in combined
    assert "embedded_blueprint" not in combined


def _write_fake_wheel(
    path: Path,
    *,
    distribution: str = "kglite",
    include_extension: bool = True,
    license_expression: str = "MIT OR Apache-2.0",
    mit_bytes: bytes | None = None,
    apache_bytes: bytes | None = None,
) -> None:
    dist_info = f"{distribution}-0.0.0.dist-info"
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr("kglite/cli.py", "")
        wheel.writestr("kglite/mcp_server.py", "")
        if include_extension:
            wheel.writestr("kglite/kglite.abi3.so", b"native")
        wheel.writestr(
            f"{dist_info}/entry_points.txt",
            "[console_scripts]\nkglite = kglite.cli:main\nkglite-mcp-server = kglite.mcp_server:main\n",
        )
        wheel.writestr(
            f"{dist_info}/METADATA",
            "\n".join(
                [
                    "Metadata-Version: 2.4",
                    f"Name: {distribution}",
                    "Version: 0.0.0",
                    f"License-Expression: {license_expression}",
                    "License-File: LICENSE-MIT",
                    "License-File: LICENSE-APACHE",
                    "",
                ]
            ),
        )
        wheel.writestr(
            f"{dist_info}/licenses/LICENSE-MIT",
            mit_bytes if mit_bytes is not None else (REPO_ROOT / "LICENSE-MIT").read_bytes(),
        )
        wheel.writestr(
            f"{dist_info}/licenses/LICENSE-APACHE",
            apache_bytes if apache_bytes is not None else (REPO_ROOT / "LICENSE-APACHE").read_bytes(),
        )


def test_wheel_inventory_checks_native_extension_and_mcp_entry_point(tmp_path: Path) -> None:
    checker = REPO_ROOT / "scripts" / "check_wheel_artifact.py"
    valid = tmp_path / "valid.whl"
    invalid = tmp_path / "invalid.whl"
    _write_fake_wheel(valid)
    _write_fake_wheel(invalid, include_extension=False)

    subprocess.run([sys.executable, checker, valid], check=True)
    result = subprocess.run(
        [sys.executable, checker, invalid],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1
    assert "missing the native kglite extension" in result.stderr


def test_release_workflow_inventories_all_wheels_and_smokes_native_targets() -> None:
    workflow = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    assert workflow.count('python scripts/check_wheel_artifact.py "wheels/*.whl"') == 3
    assert "scripts/smoke_installed_wheel.py" in workflow
    assert "matrix.target == 'x86_64-pc-windows-msvc'" in workflow
    assert "matrix.target == 'aarch64-apple-darwin'" in workflow
    assert "matrix.target == 'x86_64-unknown-linux-gnu'" in workflow


def _run_license_checker(path: Path, *, expected_name: str = "kglite") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            REPO_ROOT / "scripts" / "check_wheel_license.py",
            "--expected-name",
            expected_name,
            path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_wheel_license_checker_accepts_exact_metadata_and_bytes(tmp_path: Path) -> None:
    wheel = tmp_path / "valid.whl"
    _write_fake_wheel(wheel)

    result = _run_license_checker(wheel)

    assert result.returncode == 0
    assert "MIT OR Apache-2.0 metadata+licenses=verified" in result.stdout


def test_wheel_license_checker_rejects_wrong_distribution(tmp_path: Path) -> None:
    wheel = tmp_path / "wrong-name.whl"
    _write_fake_wheel(wheel, distribution="another-project")

    result = _run_license_checker(wheel)

    assert result.returncode == 1
    assert "expected Name: kglite" in result.stderr


def test_wheel_license_checker_rejects_wrong_expression(tmp_path: Path) -> None:
    wheel = tmp_path / "wrong-expression.whl"
    _write_fake_wheel(wheel, license_expression="Apache-2.0")

    result = _run_license_checker(wheel)

    assert result.returncode == 1
    assert "expected License-Expression: MIT OR Apache-2.0" in result.stderr


def test_wheel_license_checker_rejects_changed_license(tmp_path: Path) -> None:
    wheel_mit = tmp_path / "changed-mit.whl"
    _write_fake_wheel(wheel_mit, mit_bytes=b"not the project license")
    result_mit = _run_license_checker(wheel_mit)
    assert result_mit.returncode == 1
    assert "embedded LICENSE-MIT differs" in result_mit.stderr

    wheel_apache = tmp_path / "changed-apache.whl"
    _write_fake_wheel(wheel_apache, apache_bytes=b"not the project license")
    result_apache = _run_license_checker(wheel_apache)
    assert result_apache.returncode == 1
    assert "embedded LICENSE-APACHE differs" in result_apache.stderr


def test_wheel_license_checker_rejects_duplicate_metadata(tmp_path: Path) -> None:
    wheel = tmp_path / "duplicate-metadata.whl"
    _write_fake_wheel(wheel)
    with zipfile.ZipFile(wheel, "a") as archive:
        archive.writestr("duplicate-0.0.0.dist-info/METADATA", "Name: kglite\n")

    result = _run_license_checker(wheel)

    assert result.returncode == 1
    assert "expected one .dist-info/METADATA, found 2" in result.stderr


def test_wheel_license_gate_covers_every_published_wheel_family() -> None:
    release = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    ci = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    documentation = (REPO_ROOT / "docs" / "explanation" / "dependency-licenses.md").read_text(encoding="utf-8")

    assert release.count('python scripts/check_wheel_artifact.py "wheels/*.whl"') == 3
    assert release.count("python scripts/check_wheel_license.py --expected-name kglite-cli") == 3
    # The perf candidate builds in the manylinux container, which mounts only
    # the workspace, so its wheel lands in the checkout, not $RUNNER_TEMP.
    assert 'scripts/check_wheel_license.py --expected-name kglite "candidate-wheel/*.whl"' in ci
    assert "wheel-only" in documentation
    # Narrowed 2026-07-29: the release process DOES build and install the
    # sdist now. What stayed wheel-only is licence verification, so that is
    # what this pins. The previous wording made this file enforce one side
    # of a contradiction while test_wheel_policy_and_support_page_match_workflow
    # enforced the other, and both passed because they read different files.
    assert "does not generate SBOMs" in " ".join(documentation.split())
    assert "not** licence-verified" in " ".join(documentation.split())


def test_free_threaded_wheel_is_built_checked_and_required_at_publish() -> None:
    import yaml

    cargo = (REPO_ROOT / "crates" / "kglite-py" / "Cargo.toml").read_text(encoding="utf-8")
    release_text = (WORKFLOWS / "release.yml").read_text(encoding="utf-8")
    ci_text = (WORKFLOWS / "ci.yml").read_text(encoding="utf-8")
    shared = (WORKFLOWS / "abi3t-wheels.yml").read_text(encoding="utf-8")
    support = (REPO_ROOT / "docs" / "python" / "platform-support.md").read_text(encoding="utf-8")
    assert 'abi3t = ["pyo3/abi3t-py315"]' in cargo

    # One definition of the legs, called by both the release and branch CI, so
    # the two cannot drift: the release uploads, CI only builds and checks.
    release = yaml.safe_load(release_text)["jobs"]
    ci = yaml.safe_load(ci_text)["jobs"]
    assert release["wheels-abi3t"]["uses"] == "./.github/workflows/abi3t-wheels.yml"
    assert release["wheels-abi3t"]["with"] == {"upload": True}
    assert ci["abi3t-release-legs"]["uses"] == "./.github/workflows/abi3t-wheels.yml"
    assert ci["abi3t-release-legs"]["with"] == {"upload": False}
    # The release builds nothing free-threaded outside the shared file.
    assert "features abi3t" not in release_text
    assert "cp315-cp315t" not in release_text

    legs = yaml.safe_load(shared)["jobs"]["abi3t"]["strategy"]["matrix"]["include"]
    assert [leg["target"] for leg in legs] == [
        "x86_64-unknown-linux-gnu",
        "aarch64-apple-darwin",
        "x86_64-pc-windows-msvc",
    ]
    assert "--interpreter /opt/python/cp315-cp315t/bin/python" in shared
    assert "manylinux: '2_28'" in shared
    assert "--features abi3t,python-extension,mcp-server" in shared
    assert "_is_gil_enabled" in shared

    # Publish waits on the legs and checks the set before uploading.
    assert "needs.wheels-abi3t.result == 'success'" in release_text
    assert "python scripts/check_wheel_set.py dist" in release_text

    # CI also runs the free-threaded suites against the BUILT wheel.
    wheel_job = ci_text.split("abi3t-wheel:", 1)[1].split("perf-regression:", 1)[0]
    assert "tests/test_freethreading.py" in wheel_job
    assert "cp315-abi3.abi3t" in support


def test_the_abi3t_wheel_check_requires_every_published_free_threaded_platform() -> None:
    from scripts.check_wheel_set import REQUIRED

    labels = [label for label, _ in REQUIRED if label.startswith("free-threaded")]
    assert len(labels) == 3
