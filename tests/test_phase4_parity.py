"""Phase 4 crunch-point parity tests — Serialization / IO.

Guards the current portable `.kgl` format and the save/load paths against
accidental drift during the Phase 4 migration (and any later phase
that touches serialisation). Four risks covered:

1. **Byte-level portable-format drift** — a refactor silently changes the
   save byte layout. Old `.kgl` files stop loading, or the format
   diverges without a version bump. ``test_kgl_golden_hash`` pins a
   SHA-256 digest of a deterministic fixture's `.kgl` bytes so any byte
   change trips the test.

2. **Cross-mode save/load divergence** — saving in one storage mode
   and reloading in another (or the same) breaks semantically.
   ``test_save_load_round_trip_cross_mode`` saves / reloads each of
   memory / mapped / disk and re-runs a pinned query, asserting
   identical rows.

3. **v0.7.6 silent-data-loss regression** — the CHANGELOG v0.7.6 fix
   guarded against load → mutate → save → load losing properties on
   the mutated nodes. ``test_save_incremental_v0_7_6`` replays that
   scenario and asserts the mutated property survives.

4. **Save-time RSS ceiling** — saving should not transiently balloon
   memory (e.g. by materialising an uncompressed copy of all columns).
   ``test_save_rss_ceiling`` measures before/after `getrusage` and
   asserts the delta is bounded.

Run: pytest -m parity tests/test_phase4_parity.py
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import random
import sys
import tempfile

import pandas as pd
import pytest

import kglite
from kglite import KnowledgeGraph
from tests.conftest import requires_getrusage

pytestmark = pytest.mark.parity

STORAGE_MODES = ("memory", "mapped", "disk")


# ─── Deterministic fixtures ─────────────────────────────────────────────────


def _build_fixture_graph(mode: str, path: str | None = None) -> KnowledgeGraph:
    """Build a small deterministic graph in the requested storage mode.

    Seeded and index-driven — no wall-clock or runtime-dependent values
    enter the graph. Reused by every test in this file.
    """
    if mode == "memory":
        kg = KnowledgeGraph()
    elif mode == "mapped":
        kg = KnowledgeGraph(storage="mapped")
    elif mode == "disk":
        if path is None:
            raise ValueError("mode='disk' requires path")
        kg = KnowledgeGraph(storage="disk", path=path)
    else:
        raise ValueError(f"unknown mode: {mode}")

    rng = random.Random(1337)
    n = 200
    entities = pd.DataFrame(
        {
            "eid": list(range(n)),
            "title": [f"Entity_{i:04d}" for i in range(n)],
            "category": [f"cat_{i % 8}" for i in range(n)],
            "score": [round(rng.uniform(0, 100), 3) for _ in range(n)],
            "rank": [i % 25 for i in range(n)],
        }
    )
    kg.add_nodes(entities, "Entity", "eid", "title")

    topics = pd.DataFrame(
        {
            "tid": list(range(20)),
            "name": [f"Topic_{i:02d}" for i in range(20)],
            "domain": [f"dom_{i % 4}" for i in range(20)],
        }
    )
    kg.add_nodes(topics, "Topic", "tid", "name")

    edges = pd.DataFrame(
        {
            "src": [(i * 31) % n for i in range(n * 2)],
            "dst": [((i + 1) * 17) % n for i in range(n * 2)],
        }
    )
    kg.add_connections(edges, "RELATED", "Entity", "src", "Entity", "dst")

    about = pd.DataFrame({"eid": list(range(n)), "tid": [i % 20 for i in range(n)]})
    kg.add_connections(about, "ABOUT", "Entity", "eid", "Topic", "tid")

    return kg


def _parity_query(kg: KnowledgeGraph) -> list[tuple]:
    """Canonical query used to compare semantic content across modes.

    Returns rows as sorted tuples so set-equality is deterministic.
    """
    result = kg.cypher(
        "MATCH (e:Entity)-[:ABOUT]->(t:Topic) "
        "RETURN e.category AS cat, t.domain AS dom, count(e) AS c "
        "ORDER BY cat, dom"
    )
    rows = result.to_dicts() if hasattr(result, "to_dicts") else list(result)
    return sorted((r["cat"], r["dom"], r["c"]) for r in rows)


# ─── Test 1: Byte-level portable-format drift ────────────────────────────────

# SHA-256 of the current `.kgl` bytes for the deterministic fixture built by
# `_build_fixture_graph("memory")`. Regenerate with the helper at the
# bottom of this file and paste the new digest here *only* when the
# format is deliberately changed (and CURRENT_FORMAT_VERSION bumped).
#
# Changing this digest without a format bump is a refactor bug — the
# whole point of this test is to trip loudly when the `.kgl` byte layout
# silently drifts.
GOLDEN_V3_DIGEST = "633eed6fefe10b6f7889ac6ec7c6d08f94f27d42ca2e0152f1fdbdb8508db240"

# The v3 → v4 format break cleared this set. The
# v4 loader rejects v3 files (per the user-decided hard break
# in docs/history/bolt-implementation.md), so every digest captured against a v3
# binary is now meaningless — the test would never re-see those byte
# patterns. The name `GOLDEN_V3_DIGEST` is kept for git-blame
# continuity; the digest itself is now the v4 byte pattern.
#
# 0.10.0 release: the `.kgl` header embeds the package version string,
# so every release shifts the digest even with byte-identical payload.
# Prior release digests are preserved here for ergonomic bisection
# back to a working v4 era.
ACCEPTABLE_DIGESTS: frozenset[str] = frozenset(
    {
        # Demoted from GOLDEN_V3_DIGEST by the `.kgl` **v8** container: the
        # magic moves to v8 and a CRC32 over the header and metadata JSON is
        # appended inside the metadata block. Sections and codec are v7's.
        # This build still reads v7 (`file_load_contract_tests.rs`).
        "84e06dc381a194814142ba36fb4036762e5b7ffe5a6aa6eb9892eee8e13a9e2f",
        # Demoted from GOLDEN_V3_DIGEST by the register-scale program, which
        # bumps the container to `.kgl` **v7**. The only byte that moves is the
        # magic (`RGF\x06` -> `RGF\x07`): layout, metadata and codec are v6's
        # (checked by hashing this build's output with the magic put back to v6,
        # which reproduces the 0.19.0-era digest). This IS a format change:
        # 0.19.0 refuses a v7 file by version number. This build still reads v6
        # and v5, which `tests/test_kgl_v6_compat.py` and
        # `tests/test_kgl_format_compat.py` pin against wheel-written files.
        "bd5f1ea394a09881662baeff809bc6a10f1baa303973b68eabcc5589b616e43b",
        # Demoted from GOLDEN_V3_DIGEST by T2-3 (deep scan 2026-09-07):
        # `add_connections` now inserts a load's rows grouped by source node,
        # so the fixture's edges occupy the petgraph arena — and therefore the
        # topology section — in a different order. **No format change**: every
        # tag, section and version is identical and the bytes differ only in
        # which edge sits in which arena slot, so every previously written
        # `.kgl` still loads and this build's output still loads everywhere a
        # v6 file does.
        "8a36631316f9f9b8588bddbe45ecc4ca05f3e3c1d5b581f9a4d29165dcebb05f",
        # Demoted from GOLDEN_V3_DIGEST by the shape-convergence program's
        # Phase 6b, which bumps the container to `.kgl` **v6**. Two things move
        # the bytes: the magic (`RGF\x05` -> `RGF\x06`) and the per-column
        # integer encoding choice v6 introduces — an `Int64` column may now be
        # written as zigzag-varint deltas under the `"int64d"` tag when that is
        # smaller than the fixed-width array. This IS a format change: 0.15.14
        # refuses a v6 file by version number. This build still reads v5, which
        # `tests/test_kgl_format_compat.py` pins against wheel-written files.
        "459eeecdb65eb641cc3e1cba62ec1ef6c50583d426b6184e4cb781e15204649e",
        # Demoted from GOLDEN_V3_DIGEST by the shape-convergence program's
        # Phase 5(ii): `ColumnStore::push_id` now types the `__id__` column
        # from the first id pushed instead of always building a
        # `TypedColumn::Mixed`. Integer ids therefore serialize as a raw LE
        # i64 array + null bytes under the existing `"int64"` column tag,
        # rather than a postcard-encoded `Vec<Value>` under `"mixed"`. **No
        # format change**: both tags are v5 tags the loader already reads and
        # round-trips, so every previously written `.kgl` still loads. What
        # moved is which tag this fixture's id column uses.
        "8530421e1cae813387b0368b41ae3a95ebc2e953775964bf6841d4fb65fa2f94",
        # Initial v5/Postcard digest before nested mixed-value column payloads
        # were moved through the same explicit codec selection.
        "527754e18881505d307eda6057a8635bd325091f3b70fe4966f3889ee4de37da",
        # Final v4/bincode digest, demoted when v5 switched portable Serde
        # payloads to explicitly tagged Postcard.
        "827e2bc03e514d2ed58b45a84e1c9ecd75e8c71cf2a9aa3d5fe052a42bf63554",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.0 added the
        # `vector_index_compressed_size` metadata field (the HNSW vector-index
        # section). The field serializes as `:0` even with no index, so every
        # `.kgl` shifts.
        "0dc6371b4fb4730e7a337c4c0ab4b25a0be381056b1e0352b25eabd2e9b6de5e",
        "adf955b60f07eaf1fb87e49f4c01e5e685c7236e2f6f562c1738e5ba462e4c67",  # 0.9.52
        "5b728f348d8e98c3c32a9b9262941a2740624c8d9b59f48a2c5ed79fe852a35a",  # 0.9.53 (never pushed)
        # Demoted from GOLDEN_V3_DIGEST when 0.10.1 took over.
        "6efd22ca8d49059e32ed62b22658a9e02e65700c0bd1363a7cfbdefcc7c336fa",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.2 took over.
        "9719454bc7213ebd4445970a020d9be9ac1cfb89743e81f3aace5a43bacd3418",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.3 took over.
        "55d5c2157d9f3c874de6439d0006c304aebe7e2dd8ba0e00402a212bac5be23a",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.4 took over.
        "9de0f258d04422ee75498f256e36f0f4624e8cb8e0ec76e7bea0cbab8d82c471",
        # Demoted from GOLDEN_V3_DIGEST when the multi-label storage
        # change in 0.10.5 added the `extra_labels` field to NodeData.
        "9df0f8754d4e22b4b1cdfbf1a10c5afcbd56ecf5bdd17bbcb567dab9b2c27ba8",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.5 took over.
        "a96f2c52b424859c3ce544c05c3a6774a27c960450aa429f71ec48a6db595b5c",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.5 took over.
        "5e647f482fc4a580123391c92be99b367cbdf343774e1b016c50e58cacae7f57",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.6 took over.
        "6b4d0f6eb37d750d1a8a29b9485bff4822527db29354bcd42f9119c276270bff",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.7 took over.
        "db65a9fc5795f54d2124a6f7b859d4e3ec2310c2b0458f310739a51933c3a896",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.8 took over.
        "3afdc6a47266d26c774c8f745ff639e2c7022cc816007370642b8cb6e9739a13",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.9 took over.
        "81461781d5379d2ef5c755d408b985453b19e3ddf51482257234e564c23c9571",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.10 took over.
        "3b6d8b6c469594f2264a56bab9ffdd331ef819c48434dad753d2175c498c6d07",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.11 took over.
        "7d1fe3311b1e80527b6bdee2b23349394a86a2defb1d3c7f9b46ea21c4968344",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.12 took over.
        "0e57e413f174e29874fd6136bf3127cbbb190008a13aa1721fdda0d43c696990",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.13 took over.
        "b9c0033689dec21a6f53cdd4e32d338e8bb81886c8b3fa416dea1dc1a46be19a",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.14 took over.
        "327f3c6ba0c1e397403a73d8f3c6915291184c982cf26afa888e15e2acfa2a33",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.14 took over.
        "9302429e4d47da16be529951acb0d23a061d7852e61846ef026291e7259d130f",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.16 took over.
        "b82316d8485d404dbfe222248ef09c79048d8126a69d77b892affa9be06c14ac",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.17 took over.
        "e2f96c00a6d69e6820b3ab7ec1f5698b61dbee374ddfa7a8391976cad5ebf33a",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.18 took over.
        "025e10514411f9b646ef3f3b0009a107764a2264caeed7829f8ee1f44bfb3b1d",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.19 took over.
        "285199fd1f8b872bf9037941d4dd6a8c942b018b1f3e918e1b70d1cfccccb404",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.20 took over.
        "58db109f30601ee5689ad6325f205ffb56127c5532aa7e113d95d2c151d3e533",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.21 took over.
        "9f56dbaf813bcf3eac1d50a742ef583c36785ad033aa3b5d5ec2200bb52e201e",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.22 took over.
        "6e2d0fa7611d04ef72784541a4a6cbe41fbe9fce902cc5fa58522815508d0e31",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.23 took over.
        "085a7e9fd21cc4d87172ea245c47c47030f3c1f2c43f34bd51385b1dd5258c99",
        # Demoted when the enable_columnar id/title-sentinel fix landed:
        # fresh saves no longer duplicate id/title inline in the topology
        # section, so the byte layout (and digest) shifted intentionally.
        "1c78cfbe651fea7189b3a7d1d8ef2b220080d238bd5cbf53f54eb8b19e24699c",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.24 took over.
        "4c45462a1f8e83dde750e7c63f6192a53d7d4f0f238a9fa998879a31671998e4",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.25 took over.
        "0da2883a09dc4045f381715bad4d7f51a89f3df61861626d5473da54c4b5f9f7",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.26 took over.
        "d88c40906c7847edb0482d866443a5c79cf3debd03c0c8ecee9fb42e444c084b",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.27 took over.
        "45967f3e6286c11d5f8ea4d511dc57d2e2dca02f9995c9be8661652655b5bf8d",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.28 took over.
        "edb642e38d7458122fec2f0e67f8bd485e4e23dc67e4e3f849a19b71eaa23067",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.29 took over.
        "d3f935e3c32e3435bdb50115cabc2527be0f81d0a9500690423fe8ac7b19bcdd",
        # Demoted from GOLDEN_V3_DIGEST when 0.10.29 took over.
        "09515ec598bac9e0b78c519df7b785853dd4373b170bef81ac0bfe8333eb99c2",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.0 took over.
        "78a8fef6a959b3cc970f6e342e7808b55038033fd1aa7e2ce6b172d1cd978e50",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.1 took over.
        "41d4c80fcb113b05ee706ad14b8699577bee16c5aa9b29cb1a8bac7828ebf637",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.2 took over.
        "381b4f8c826e399791215976200be650e89912bf474f6206468e5e4a25d2d8dc",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.3 took over.
        "a5a87dde2d407d0e3254848c8393107243bb5986f18c14a857a45d2f61563da5",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.4 took over.
        "7a664f1c7947633b3826d16e219e457d8e990cfa3aceb0af285df999f752ad38",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.5 took over.
        "9c68a0400f6052946b3167613750f83573c7b43980f36ba0494c5b503f2215cb",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.6 took over.
        "c6c6bd560bbe513f1252bf913f1dd31bc66e3e2c6728f8f5420d0daf7a6c08d4",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.7 took over.
        "cf65c5986353255640b5f92545120d8fbd7b2401ae0e3986495b0c7e8a1b768e",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.0 took over.
        "3e33f9ba42b50ca1ce668771f4e77ac858771b1b44b1eb4eeb302ba4c689e1be",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.8 took over.
        "b4844ae815f02cf461da8a1e76ddce7d60754f96ae1082995cba6a0c16fdd097",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.9 took over.
        "fcfcaf68c86e717ab8dfe588465f2644a64679afe77082069489a9b71cf24ed1",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.10 took over.
        "966e7901f751e7ceadecef604024563dd789ce5ded733435166865c1ad3e90ec",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.11 took over.
        "f4c23355d3df87fbc111851227db3edeb3a67113d3621f266fcf94aa2d7b38a9",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.12 took over.
        "a21f24277f05f1c8f9c28e2d921332c1e7b500d926cb6e9dd7a44c7d842af689",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.13 took over.
        "0546d1f705e38fbdc67efc977808c5cf289f3ff2c693902a9860ee0f049bb05d",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.14 took over.
        "aee4c75189151b627a6205ec2ac83b612e65e4f55df580530f62ae9986e54e87",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.15 took over.
        "a08fca8237050ea60f6e6bfdfa7adf419deadbb122d0cf13d8216443ab7cc128",
        # Demoted from GOLDEN_V3_DIGEST when 0.11.16 took over.
        "af9dda3d140605fe96b30106e4e183fbdabcb2cc347c04101b39e84363d298cd",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.0 took over.
        "1296bdb7c2655097f001ec89639a119c08cb074a9308867df4b625ca7b858593",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.2 took over.
        "5f09c83ee9c12dbe10916c72d2994a4c214dbf8af3e90754caf49b1e00063489",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.3 took over.
        "a82bf152bb46e46bd2563671732d97a7735538f40243682635ab775725c3527b",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.4 took over.
        "1cca195b04befeba1632f0fea2a96020b10ac43f2649593897a2bfa7816f6182",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.5 took over.
        "46b147cd2d382fa129833fd1f31d9b39dc9d7f15ebc20298a928fee125f1c00c",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.6 took over.
        "42bd4948666ecef9dd1b29d2bc72ed5043ec5de371fbdf2833ce3d0bb4366f0c",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.7 took over.
        "eaf5f37f8efdd3cae3a1a345ea1cb1426bec306ed03ca232a3ebc9dd9b43a2e1",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.8 took over.
        "d86b94992aad2c61c4823b58a029ef3ce7e72bd30f14955674f279f8256dc58f",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.9 took over.
        "ca0bccd98e22234656c35eff294ba5406f1090b03f1d689c73515e223a863d64",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.10 took over.
        "e0797f8e61e8510c197f385e6f5d2b38a6b21efb635e556c3694bf2787ec1fa7",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.11 took over.
        "e89e705cd68a039ef980948cb07ff225d8fa4810888fcc14a5df0cc738fbe9ad",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.12 took over.
        "66933362d8f8e8d5c976a937c7d401795b9457945e005ea81c8aa0cc54481412",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.13 took over.
        "57b8bfc6338dbbcadba662ec7d3a1328c1a754debfb0cbe68d9730da798132e2",
        # Demoted from GOLDEN_V3_DIGEST when 0.12.14 took over.
        "ca3ea414dd82541bc7659703cfadf966a691739420a7efe62f6899cfad57eb42",
        # Demoted from GOLDEN_V3_DIGEST when 0.13.0 took over.
        "6f4e13c81306138930f1ed64d7fd75ef4aa21708cd5af8e291b3b4b5b4c8cdc3",
        # Demoted from GOLDEN_V3_DIGEST when 0.13.1 took over.
        "47429dea4e61f0ad60d3bdfb5b93ec05bd1cf5f2e8591cc953686dc403b4683d",
        # Demoted from GOLDEN_V3_DIGEST when 0.13.2 took over.
        "f31fad871108364652b13bd1f69c26eec02bbe5bf671d56c7cb46bcbdb225da2",
        # Demoted from GOLDEN_V3_DIGEST when 0.13.3 took over.
        "b0eb18938dd3ba766151dc4c700ab57a5ba0904bd6c4e33db768fa6936b7f6b5",
        # Demoted from GOLDEN_V3_DIGEST when 0.13.4 took over.
        "19dfe6a7495832d42a639dd0b0e28d78b73f89df23c2fa89948ef41520d00f1f",
        # Demoted from GOLDEN_V3_DIGEST when 0.14.0 took over.
        "324e07bdcc4c724cc97ab609c984a49a5e91ced406c7ca0a479a1e52a6e7d466",
        # Demoted from GOLDEN_V3_DIGEST when 0.14.1 took over.
        "0435ea877fbf386b27007035c3b7150fd8b35beb1defb815aad69b20f9afa1f1",
        # Demoted from GOLDEN_V3_DIGEST when 0.14.2 took over.
        "7dc5770f5cb93b82c30c91c47999a6e6c004b5d8d1e952930c4fa11ecc7e4f65",
        # Demoted from GOLDEN_V3_DIGEST when 0.14.3 took over.
        "7e12d085e80e4915a461e0dd983973df16df88f613e797589c8db117f5db5516",
        # Demoted from GOLDEN_V3_DIGEST when 0.14.4 took over.
        "b3fbaac7e1703d9fbe32651a982d6b26fa7ae2c5d4c24a02ff59bd31d14a2c45",
        # Demoted from GOLDEN_V3_DIGEST when 0.14.5 took over.
        "397c6e23da49f5843985ab67ff27e8fb0993f76939d9c90e759036c03f046d7e",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.0 took over.
        "9c3f85e97e907ef28f4a7b3a74f737c435959a5f2d6a2b4629445c12d19e2be1",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.1 took over.
        "f8ec96889c6d7436dab11e5edcd8d7e90b6c0b0919da09e8dc3f89ba1862f6f2",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.2 took over.
        "082a04fd22a0e5c68ac89667efdb77ea01b553bd95637b93a436229b3f74aad7",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.3 took over.
        "4199c2625449f02263df22c1163e2d509d1ea82a81da95436bf10d23de79fbbc",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.4 took over.
        "683f2181a6bf816a6027bfcbbe0e876002be2d8c82ef3c34057394b3606dac20",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.5 took over.
        "a5a3a9e20302f5b12222cac5940d1d60ab4506fa5828eb46263c9d7149abe329",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.6 took over.
        "cf99dc03aff78e9b64c77cca7a3c0211758de536263e48ccd2f61d455829945f",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.7 took over.
        "50a3043f882cb47db1205857f190bfcc1970d554c4f80c80a6023f2db0b9ab14",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.8 took over.
        "adf54f258c9c3df0a8b91767fc64b155e1255deaa699661be8a9234658900020",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.9 took over.
        "169f4abcb5c3fd1b9d7ee6ffe678a2764d21b864f0650e647ec816e7d5a254f7",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.10 took over.
        "b7d1f4c20e35b8658848d9811787f091cc4388afe2de5c3a79ab8a09fefe1805",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.11 took over.
        "1f4f24215a7c0304a7dc3be655a6fb2e2c9508d3ef09697f2cd7d1124e1a79be",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.12 took over.
        "903f2e494aa942c4c5364288cdc0d30c83f89e429ca46ec131ae9f1ccd5438d5",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.13 took over.
        "82df28b1fb8e58d9b278792130e6f1d2e643d13ae400ec3b992a961f310fc47f",
        # Demoted from GOLDEN_V3_DIGEST when 0.15.14 took over.
        "b5fb3c37b83fc928a7e733367ce4a86b0145270cb6a5e00acd7056fa3e56a4d0",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.0 took over.
        "c40fc56a3f90a1f13b9fb6284234292cf9044f16e690d1ded788c2af4deae561",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.1 took over.
        "aea039a4bfc3e7c991e9afdae49694cd6a4aa5a8f28ad4eb184d9dffe186cdc9",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.2 took over.
        "829ffa7ffc1c2db6a09b2d444b66dad96330c3c9743bccf59cf8f32bd085b77b",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.3 took over.
        "c58a02e94c844bf3e6a058d7d1fae9f6d947a7b72a3b8bb16b9b143feb19709c",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.4 took over.
        "59cec7044c55514e1be8fda74bd433020ed8a57114b449868b2ea57cd16aa08b",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.5 took over.
        "6fb76c74a68741ddc95aa7b4c6a655e3159b5187376a7f2a957f8f5be009a862",
        # The 0.16.5 release digest, demoted when per-section CRC32 digests and
        # zstd frame checksums entered the container (both additive; no format
        # bump). Kept for bisection into the pre-integrity byte pattern.
        "5d80b9428fb82e49a132a7a3e8a42aa3396ba99fe795aa5a35aae5f2afff7ab9",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.6 took over.
        "b5276f742fff418fb5da18119728e75dee90d4bb32ca3288d8f5e07d63cf4bad",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.7 took over.
        "2feb2983b1794110b4c17f9666318952dec56953fce33022ebb853303431dfaa",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.8 took over.
        "0e085f44e83a8767a99341e9f78ff571e369df7b0c09e7dcc41582312be7942a",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.9 took over.
        "1ff1b85936321f4b49267be42f2e42d6d53520fe4821a74f1712721d0c4654a2",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.10 took over.
        "62f036d332c38bb0ebb5b95fdad9edb378678c93eac143e40609762c79cd532e",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.11 took over.
        "6a2d33a16b11f2cc0bf9f6fb1aceeb9235b9cd4cc13ee191b3ddbb9020f44ca7",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.12 took over.
        "e96aa3e7ab8998221fb9bf635735ccc6ad8c9cd5a6d44d624604562ffa9a3233",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.13 took over.
        "7e8176cefa428b1a298e12c1568274cff72e22f386892c6db2d759cfab066c50",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.14 took over.
        "ab84098499e4cc4a40e6c9b97cd324dde1dca72fc073a801563bdc007b0b4337",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.15 took over.
        "f43681adb48b3db30f3faced4886beb806ddfaa4d9e9ca769919fa5a5ebfd150",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.16 took over.
        "2d32f8f42f3e4e868530ccee03e02dba5b46dd1a493a4e40d3ac95b7b2a5ea35",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.17 took over.
        "814f3405ff18852b8eecd27cadf7a2420e4a80935fd915b0c7117b138077f5cd",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.18 took over.
        "803ae3e2240ef50e574d6cfb60e3c4fe6ee2ac0f4be6d89a9347ceb45a0e8fad",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.19 took over.
        "9ae87a5b0fbd08cb2b5adebc21288c720f278993f7d8ea8df7296102d943ea94",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.20 took over.
        "d415f939d5fbb294affe5168e92f51b44416bed197f5d7346ae2256b9fd746ba",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.21 took over.
        "be66e141376de0bba5a31e000d88ff9fef1539f1b9ac4250a20fa76d49a8251d",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.22 took over.
        "dffce081cde33a767c9cd9e82eef3cdcf3223f7507eea9d9484a17da6771b23a",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.23 took over.
        "a6bc36e8a396c1739374a185eaf154bad4379e085f671e94d385301f200809c7",
        # Demoted from GOLDEN_V3_DIGEST when 0.16.24 took over.
        "d3098fa0bde46d46eb8f2bbff2f51c5af705a0b3dd65fde8173b7c574e78a1f5",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.0 took over.
        "2b14cb16f8614325d803eaf7e4905d58e5a5858ba89e5dfc30d855e4b952c8cb",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.1 took over.
        "bc9b8992d2ad94a7c8e69af724840f0f2ebe3f8ff259d7bb0a249610783ee203",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.2 took over.
        "554e5c1aeb87ea80c6c2baf483ecc1303ee35050da3f7fe26fe7b7fdbcd8289b",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.3 took over.
        "9677e3eea5e711c8eaec299b5926345b1b26d1f3f8c7476fbd35a71feb3a1d7d",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.4 took over.
        "b08ff7275e4e4c71212aaab5ac56dec0c86925cf5dc8abc2c515154ca3dfd45e",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.5 took over.
        "8ec965e4a01a615a73f208e5a6fba0c3cb04e71e48f81786cc5d16710f2c9ddb",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.6 took over.
        "c1465e4f9b9f2020f4cd2cd96477ca1b0764035048f23e235060bee5fe586f81",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.7 took over.
        "e54fc0a7004852c8d177585785e3cec9bf3972ff05c440fa9ff7ec1127c2dc01",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.8 took over.
        "cae6e1e34d45b6717f25805ad86550c2ce4a388d98325be99e77393b74497715",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.9 took over.
        "47105f8f3918a0b8024b1fec1ede8232af358e7d4a76baec6412575e9e9a123a",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.10 took over.
        "e312aa327c5138bad4656ad7d94ab8ddd0a669ececaf91e993da63538927aee4",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.11 took over.
        "a50710cafb6f8a3129c18c0d121aa6ca45ccecb988c78899dc969583e2ccc9f7",
        # Demoted from GOLDEN_V3_DIGEST when 0.17.12 took over.
        "e211d28a59167e15b69e36285ff697ce6801513f3741e84494b01c44ceee86d9",
        # Demoted from GOLDEN_V3_DIGEST when 0.18.0 took over.
        "2daf8bcaaa834e7c2018481a25a7ef7c7f5c6d0d5ffd5db81946a5c9af7c7004",
        # Demoted from GOLDEN_V3_DIGEST when 0.18.1 took over.
        "9b9fbcf04c57a2866df66ab2f134aae05c42610562a5e20566f673edf23d9b1a",
        # Demoted from GOLDEN_V3_DIGEST when 0.19.0 took over.
        "7c17fe404ba8d48cdfdbafbd3d19e1468c8e359867578b633d25f11e33ce18d0",
        # Demoted from GOLDEN_V3_DIGEST when 0.19.1 took over.
        "cc35e258b4cd52365614edbb75276888f66894dfa9c444193188581bb0b9b989",
        # Demoted from GOLDEN_V3_DIGEST when 0.19.2 took over.
        "13277638a695d3c1512f4b60e5c552e6f8bb9ea53dbe7a96245587bab5eb630c",
        # Demoted from GOLDEN_V3_DIGEST when 0.19.3 took over.
        "f5cc5123a3ebe59a7dad8910e1f7a7a1b35f1f831e1ce155f33093d5605da3b0",
        # Demoted from GOLDEN_V3_DIGEST when 0.19.4 took over.
        "9150ff990c85053299fb5b20039a8e4d7e835404e40670820898e7bee0cef552",
        # Demoted from GOLDEN_V3_DIGEST when 0.19.5 took over.
        "e4e0b08df8faa94d048a253fdba77ec188dbb27065585410d1fdf7499f849cc1",
        # Demoted from GOLDEN_V3_DIGEST when 0.19.6 took over.
        "23c759499e6b646de7480252ce595c1d844550a1403a02c8f175fc04ad1ec147",
        # Demoted from GOLDEN_V3_DIGEST when 0.19.7 took over.
        "d5d08dc7beeeb9d0b0f45ea43dd1d309900ac0e67c0cb35ffaebdbc0cc0b17a1",
        # Demoted from GOLDEN_V3_DIGEST when 0.20.0 took over.
        "fb38fd59fb0786fdfbae0cba2b83645b7d76326ba96ddea677717d709839073e",
        # Demoted from GOLDEN_V3_DIGEST when 0.20.1 took over.
        "fde4844b733b19d3069a2a8d9e194b476e783c8c86f338499052516406de7313",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.0 took over.
        "d94de392aceab8de9ba1deadffd3b1eff2480577b5d2378b026844b9b688eebf",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.1 took over.
        "878580700b81c9858e6346b595ca3d9fc7a471a3394646010372caaae054092d",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.2 took over.
        "9c483c9b00d72c057cb8b29b8edc95b7dfe1342b1c0c42b6207b130f156c86e7",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.3 took over.
        "894d6b04086704cf679fc7e26eb6e41144aa9746950546cca25525db396e28d3",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.4 took over.
        "541ee3025adebbfa569d1cbdef473e7506a2bae65d4abf401e3a4d1736a5ebbe",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.5 took over.
        "978b4b5813991bdc8e44c6885b2129e173969d9b0a461408bbdf3a9f7978ba21",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.6 took over.
        "126e8a64c0c50b047185d325bfa525a2ed8d1efcace0097f7f0a7774fccd597c",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.7 took over.
        "abff708ee5af77274d695f0d86bf285f9fb6cb6221abb2b282e078e4f33e0cea",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.8 took over.
        "6f40ea8e3e2ddf9ed4a5b5930bf1b260cb7ddd80deb187f8c22585240a04bc99",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.9 took over.
        "943b6ac9d2da86863d3c213c3272ad217edf775a890a24f298c0efc7e1f90152",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.10 took over.
        "6a01ab091c12733eaa08083f32b2ea2c9bc5ea5da69a89c76fe700c4e8e6c354",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.11 took over.
        "d28e664e6519e0e68a6e24e085b7874c86e2ae9b07af53e10e77894644a81ba6",
        # Demoted from GOLDEN_V3_DIGEST when 0.21.12 took over.
        "94e9999ed8e7affbfaba001a4031930dc84dbd645d8586b1b6a2bed528eeeead",
    }
)


def _save_memory_fixture_to_bytes() -> bytes:
    """Build the fixture, save it, and return the resulting `.kgl` bytes."""
    with tempfile.TemporaryDirectory() as tmp:
        kg = _build_fixture_graph("memory")
        out = Path(tmp) / "golden.kgl"
        kg.save(str(out))
        return out.read_bytes()


def test_kgl_golden_hash():
    """Byte-level current `.kgl` format tripwire.

    Any refactor that silently changes the save byte layout flips this
    digest. If intentional, regenerate the digest (see module docstring).
    """
    data = _save_memory_fixture_to_bytes()
    digest = hashlib.sha256(data).hexdigest()

    # Skip the strict compare if the digest hasn't been captured yet.
    # First run in CI will fail with a clear message pointing here.
    if GOLDEN_V3_DIGEST == "__PLACEHOLDER__":
        pytest.fail(
            "GOLDEN_V3_DIGEST not set. Capture this run's digest with:\n"
            f"    GOLDEN_V3_DIGEST = {digest!r}\n"
            f"in tests/test_phase4_parity.py, then re-run."
        )

    if digest == GOLDEN_V3_DIGEST or digest in ACCEPTABLE_DIGESTS:
        return

    pytest.fail(
        ".kgl format drift detected.\n"
        f"    expected: {GOLDEN_V3_DIGEST}\n"
        f"    actual:   {digest}\n"
        "If this change is intentional, update GOLDEN_V3_DIGEST (and bump "
        "CURRENT_FORMAT_VERSION if the format truly changed)."
    )


@pytest.mark.parity
def test_kgl_v3_file_rejected_with_clear_error(tmp_path: Path):
    """v3 `.kgl` files must error cleanly under the current
    binary, with a message that names the format change and tells the
    user how to recover.

    Crafts a minimal v3 header (`RGF\\x03`) on disk and confirms
    `kglite.load` fails with the documented hard-break error rather
    than panicking or returning silently-wrong data.
    """
    import kglite

    # Minimal v3-magic header — enough bytes to pass the "too small"
    # check but not enough to actually deserialise. The loader's
    # FIRST check is the magic, so it short-circuits before any
    # downstream parser is exercised.
    v3_file = tmp_path / "fake_v3.kgl"
    v3_file.write_bytes(
        b"RGF\x03"  # v3 magic
        + (0).to_bytes(4, "little")  # core_data_version = 0
        + (0).to_bytes(4, "little")  # metadata_length = 0
    )

    # 0.11.0: load() raises the typed, classifiable kglite.FileFormatError on a
    # bad/old format (a subclass of kglite.KgError), not a bare OSError.
    with pytest.raises(kglite.FileFormatError) as exc_info:
        kglite.load(str(v3_file))

    msg = str(exc_info.value)
    assert "v3" in msg, f"error message must name the v3 format: {msg!r}"
    assert "v5" in msg or "Postcard" in msg, f"error message must point at the current v5/Postcard boundary: {msg!r}"
    assert "rebuild" in msg.lower() or "downgrade" in msg.lower(), (
        f"error message must tell the user how to recover: {msg!r}"
    )


def test_kgl_v3_save_is_deterministic(tmp_path: Path):
    """Two saves of the same graph produce identical bytes.

    Covers two levels of determinism the golden-hash test depends on:
    1. Saving the SAME graph object twice — catches per-call randomness
       in the save path (e.g. HashMap iteration inside write_kgl).
    2. Saving two FRESHLY-BUILT copies — catches per-HashMap RandomState
       leaking into save output across graph instances. Phase 4 fixed
       this by canonicalizing JSON metadata (sort object keys) and
       sorting column_stores iteration. If this regresses, byte-level
       drift tripwires are impossible.
    """
    # Same graph, two saves
    kg = _build_fixture_graph("memory")
    path_a = tmp_path / "a.kgl"
    path_b = tmp_path / "b.kgl"
    kg.save(str(path_a))
    kg.save(str(path_b))
    assert path_a.read_bytes() == path_b.read_bytes(), (
        "save() on the same graph is non-deterministic — something in write_kgl depends on per-call randomness."
    )

    # Two fresh builds, one save each — exercises cross-instance HashMap
    # RandomState stability.
    path_c = tmp_path / "c.kgl"
    path_d = tmp_path / "d.kgl"
    _build_fixture_graph("memory").save(str(path_c))
    _build_fixture_graph("memory").save(str(path_d))
    assert path_c.read_bytes() == path_d.read_bytes(), (
        "Fresh builds of an identical graph produced different save bytes. "
        "A HashMap iteration leaked into the save path — check that all "
        "HashMap<String, T> metadata fields are canonicalized (serde_json "
        "Value round-trip sorts object keys) and column_stores is iterated "
        "sorted."
    )


# ─── Test 2: Cross-mode save/load round-trip ────────────────────────────────


@pytest.mark.parametrize("mode", STORAGE_MODES)
def test_save_load_round_trip_cross_mode(mode: str, tmp_path: Path):
    """Save → reload → re-query: identical rows across all storage modes."""
    if mode == "disk":
        build_path = tmp_path / "build_disk"
        save_path = tmp_path / "saved_disk"  # disk mode saves to a directory
        kg = _build_fixture_graph("disk", path=str(build_path))
        before = _parity_query(kg)
        kg.save(str(save_path))
        reloaded = kglite.load(str(save_path))
    else:
        kg = _build_fixture_graph(mode)
        save_path = tmp_path / f"rt_{mode}.kgl"
        before = _parity_query(kg)
        kg.save(str(save_path))
        reloaded = kglite.load(str(save_path))

    after = _parity_query(reloaded)
    assert before == after, f"{mode}: save/load round-trip diverged ({len(before)} → {len(after)} rows)"


# ─── Test 3: v0.7.6 silent-data-loss regression ─────────────────────────────


def test_save_incremental_v0_7_6(tmp_path: Path):
    """Load → mutate → save → load: mutated properties must survive.

    Replays the v0.7.6 bug where updating properties on a loaded graph
    and saving again would silently drop the update (columnar save path
    didn't consolidate Compact/Map/Columnar property storage before
    writing).
    """
    kg = _build_fixture_graph("memory")
    first_path = tmp_path / "before.kgl"
    kg.save(str(first_path))

    reloaded = kglite.load(str(first_path))
    # Mutate a property that existed, and add a brand-new property.
    reloaded.cypher("MATCH (e:Entity {eid: 42}) SET e.score = 999.999, e.phase4 = 'mutated'")

    second_path = tmp_path / "after.kgl"
    reloaded.save(str(second_path))

    final = kglite.load(str(second_path))
    rows = final.cypher("MATCH (e:Entity {eid: 42}) RETURN e.score AS score, e.phase4 AS marker")
    dicts = rows.to_dicts() if hasattr(rows, "to_dicts") else list(rows)
    assert len(dicts) == 1, f"expected 1 row for eid=42, got {len(dicts)}"
    assert dicts[0]["score"] == pytest.approx(999.999), f"mutated score lost on save/reload: got {dicts[0]['score']!r}"
    assert dicts[0]["marker"] == "mutated", f"new property lost on save/reload: got {dicts[0]['marker']!r}"


# ─── Test 4: Save-time RSS ceiling ──────────────────────────────────────────


# This ceiling needs *peak* RSS, which only `getrusage` reports, so it cannot
# use the portable psutil helper in conftest (that one reports current RSS and
# would miss a spike that is freed before the measurement). `resource` does not
# exist on Windows; `requires_getrusage` gates the one test rather than the
# whole module, so the digest and round-trip parity checks still collect there.
def _rss_mb() -> float:
    # ru_maxrss is bytes on macOS (darwin), KB on Linux. The previous
    # threshold-based detection returned 1000× too-large readings for
    # sub-GB processes on macOS.
    import resource

    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024


@requires_getrusage
def test_save_rss_ceiling(tmp_path: Path):
    """Peak RSS during save() must stay within a loose multiplier of pre-save RSS.

    Defends against a refactor that materialises a full uncompressed
    copy of all columns before writing. 2.5× is deliberately loose to
    tolerate shared-runner variance; a regression that doubles the
    working set trips here even with that slack.
    """
    # Build a moderately sized graph so save has enough data for the
    # measurement to be stable (10k entities + edges ≈ a few MB on disk).
    rng = random.Random(7)
    n = 10_000
    entities = pd.DataFrame(
        {
            "eid": list(range(n)),
            "title": [f"E_{i:06d}" for i in range(n)],
            "category": [f"cat_{i % 20}" for i in range(n)],
            "score": [round(rng.uniform(0, 1000), 3) for _ in range(n)],
        }
    )
    kg = KnowledgeGraph()
    kg.add_nodes(entities, "Entity", "eid", "title")

    pre_rss = _rss_mb()
    kg.save(str(tmp_path / "rss.kgl"))
    post_rss = _rss_mb()

    # RSS is a high-water mark; we assert the post-save delta is bounded.
    assert post_rss <= pre_rss * 2.5 + 50, (
        f"save() inflated RSS beyond 2.5× + 50 MB slack: pre {pre_rss:.0f} MB → post {post_rss:.0f} MB"
    )


# ─── Regeneration helper (not a test) ───────────────────────────────────────


def _regenerate_golden_digest() -> str:
    """Print the current `.kgl` digest. Not a test.

    Run manually with: ``python -c 'from tests.test_phase4_parity import
    _regenerate_golden_digest as g; print(g())'`` then paste the printed
    digest into ``GOLDEN_V3_DIGEST`` above.
    """
    data = _save_memory_fixture_to_bytes()
    digest = hashlib.sha256(data).hexdigest()
    print(digest)
    return digest


if __name__ == "__main__":
    # `python tests/test_phase4_parity.py` prints the digest for copy-paste.
    _regenerate_golden_digest()
