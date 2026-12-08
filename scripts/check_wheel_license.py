#!/usr/bin/env python3
"""Verify that built wheels carry KGLite's declared MIT OR Apache-2.0 license."""

from __future__ import annotations

import argparse
from email import policy
from email.parser import BytesParser
from glob import glob
from pathlib import Path
import sys
import zipfile


def wheel_paths(arguments: list[str]) -> list[Path]:
    """Expand wheel arguments consistently on shells that do not expand globs."""
    paths: list[Path] = []
    for argument in arguments:
        matches = [Path(match) for match in glob(argument)]
        if matches:
            paths.extend(matches)
        else:
            path = Path(argument)
            if path.exists():
                paths.append(path)
    return sorted({path for path in paths if path.suffix == ".whl"})


EXPECTED_EXPRESSION = "MIT OR Apache-2.0"
EXPECTED_LICENSE_FILES = ("LICENSE-MIT", "LICENSE-APACHE")


def inspect_wheel_license(path: Path, *, expected_name: str, license_dir: Path) -> None:
    """Require exact MIT OR Apache-2.0 metadata and exact copies of the source license files."""
    expected_licenses = {name: (license_dir / name).read_bytes() for name in EXPECTED_LICENSE_FILES}
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        metadata_files = [name for name in names if name.endswith(".dist-info/METADATA")]
        if len(metadata_files) != 1:
            raise ValueError(f"expected one .dist-info/METADATA, found {len(metadata_files)}")

        metadata = BytesParser(policy=policy.default).parsebytes(wheel.read(metadata_files[0]))
        if metadata.get_all("Name", []) != [expected_name]:
            raise ValueError(f"expected Name: {expected_name}")
        if metadata.get_all("License-Expression", []) != [EXPECTED_EXPRESSION]:
            raise ValueError(f"expected License-Expression: {EXPECTED_EXPRESSION}")
        actual_license_files = metadata.get_all("License-File", [])
        if len(actual_license_files) != len(EXPECTED_LICENSE_FILES) or set(actual_license_files) != set(
            EXPECTED_LICENSE_FILES
        ):
            raise ValueError(
                f"expected License-File entries {list(EXPECTED_LICENSE_FILES)}, found {actual_license_files}"
            )

        for filename, expected_bytes in expected_licenses.items():
            suffix = f".dist-info/licenses/{filename}"
            matches = [name for name in names if name.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"expected one {suffix}, found {len(matches)}")
            if wheel.read(matches[0]) != expected_bytes:
                raise ValueError(f"embedded {filename} differs from {license_dir / filename}")

    print(f"{path}: {expected_name}; {EXPECTED_EXPRESSION} metadata+licenses=verified")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-name", required=True, help="exact distribution Name from METADATA")
    parser.add_argument(
        "--license-dir",
        type=Path,
        default=Path("."),
        help="directory containing checked-in LICENSE-MIT and LICENSE-APACHE to compare",
    )
    parser.add_argument("wheels", nargs="+", help="wheel paths or quoted glob patterns")
    return parser


def main(arguments: list[str] | None = None) -> int:
    args = _parser().parse_args(arguments)
    paths = wheel_paths(args.wheels)
    if not paths:
        print("error: no wheel artifacts matched", file=sys.stderr)
        return 2

    failed = False
    for path in paths:
        try:
            inspect_wheel_license(path, expected_name=args.expected_name, license_dir=args.license_dir)
        except (OSError, ValueError, zipfile.BadZipFile) as error:
            failed = True
            print(f"error: {path}: {error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
