# Dependency license policy

KGLite's source code is dual-licensed under `MIT OR Apache-2.0`. Independently
authored Cypher contract cases are MIT licensed.

KGLite retains several reviewed permissive dependencies under Apache-2.0 or
MPL-2.0, including the MCP protocol implementation. Their use does not change
KGLite's `MIT OR Apache-2.0` license. The locked dependency audit keeps these
licenses visible when the dependency graph changes.

`python scripts/check_dependency_licenses.py` audits the locked, all-feature
Cargo graph offline. It fails on missing metadata, unknown expressions, or
unreviewed Apache/MPL-only packages. It also rejects strong copyleft or
non-commercial terms without an independently selectable MIT branch. Finally, it
rejects stale exceptions, non-SPDX Python metadata, and missing `LICENSE-MIT` or
`LICENSE-APACHE` files in publishable crate roots. The reviewed package list
lives in `tests/api-baselines/dependency-licenses.json`. Changes require
explicit license review rather than automatic refresh.

Licence verification is deliberately wheel-only. Every main KGLite wheel and
standalone `kglite-cli` wheel must declare
`License-Expression: MIT OR Apache-2.0`. Each wheel must also list
`LICENSE-MIT` and `LICENSE-APACHE` in `License-File` and embed byte-exact
copies of both files. The release process does not generate SBOMs.

The source distribution is built, installed and imported at release time (see
`docs/python/platform-support.md`). However, it is **not** licence-verified to
the same standard. `check_wheel_license.py` runs against wheels only. The sdist
is checked only for `LICENSE-MIT` and `LICENSE-APACHE` paths. Tightening that
is a known gap, not an oversight.
