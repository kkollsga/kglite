# kglite-bolt-server

[![crates.io](https://img.shields.io/crates/v/kglite-bolt-server)](https://crates.io/crates/kglite-bolt-server)
[![License: MIT OR Apache-2.0](https://img.shields.io/crates/l/kglite-bolt-server)](https://github.com/kkollsga/kglite/blob/main/LICENSE-MIT)

**Bolt v5.x protocol server for [kglite](https://crates.io/crates/kglite)
knowledge graphs.** A pure-Rust single binary speaking the Bolt wire protocol.
The official **Python, JavaScript, and Java** drivers are regression-tested in
CI — session and explicit-transaction lifecycle, managed `executeWrite` retry,
PackStream type round-trips, Node/Relationship/Path values, `Neo.*` error
codes, and OCC conflict detection (`tests/conformance/js`,
`tests/conformance/java`, driven by
`tests/test_bolt_driver_conformance.py`). Other Bolt v5 clients may connect but
can rely on features outside KGLite's documented wire and Cypher contracts.

```bash
cargo install kglite-bolt-server

kglite-bolt-server --graph my-graph.kgl --bind 127.0.0.1 --port 7687
```

Then point a Bolt v5 client at `bolt://localhost:7687` and run KGLite's
documented Cypher dialect against the loaded `.kgl` graph.

**Durability.** The default is `--durability normal`: each commit is appended
to a write-ahead log (`<graph>-wal`) before it is acknowledged. A commit then
survives the server process dying, but an OS crash or power loss can lose
commits since the last checkpoint. Use `--durability full` to survive power
loss, or `--durability off` for no log. A checkpoint folds the log into the
`.kgl`; the log size trigger defaults to 16 MiB.

**Memory.** The default `memory` storage mode holds the whole graph in RAM,
and a running backup adds roughly 10-30% of the graph's size. For a graph that
outgrows RAM, start with `--storage mapped`. See the
[Bolt server guide](https://kglite.readthedocs.io/en/latest/operators/bolt-server.html).

## Features

- **Bolt v5.x handshake + PackStream framing** (handshake versions
  5.0 / 5.1 / 5.2 / 5.3 / 5.4 advertised).
- **`neo4j://` routing URIs** via single-server routing table
  (`--advertise-addr` for reverse-proxy deployments).
- **TLS** via `--tls-cert` + `--tls-key` (drivers connect with
  `bolt+s://` or `neo4j+s://`).
- **`db.labels()` / `db.relationshipTypes()`** yield
  Neo4j-conventional column names (`label`, `relationshipType`).
- **Optimistic concurrency control** on commit — concurrent
  writers whose snapshots become stale see
  `Neo.TransientError.Transaction.Outdated`. That class is the
  retriable one, so driver-managed transactions
  (`session.execute_write` and its equivalents) re-run the unit of
  work themselves; only hand-rolled `BEGIN`/`COMMIT` code needs its
  own retry.
- **Cross-process writer lease** — a writable server takes the
  graph's exclusive writer lease before it reads the path and holds
  it until shutdown. A second writable Bolt server, CLI writer, or
  `kglite.open()` is refused when it tries to acquire the lease; a
  write-enabled MCP server opens without a lease and is refused on its first
  mutation instead. `--readonly` takes no lease.
- **Zero PyO3 in the binary** — no libpython link, no Python
  runtime required. `cargo tree -p kglite-bolt-server | rg
  pyo3` returns empty.

## Transaction metadata (`write_scope` / `git_sha` / `modified_by`)

KGLite's write-scope and write-provenance options ride on Bolt
transaction metadata, at parity with the CLI and MCP surfaces:

```python
with driver.session() as session:
    tx = session.begin_transaction(metadata={
        "write_scope": ["Plan", "Task"],   # node types this tx may write
        "git_sha": "0f3a9c1",              # provenance stamped on writes
        "modified_by": "planning-agent",   # actor stamped alongside git_sha
    })
    tx.run("CREATE (:Plan {id: 1})")
    tx.commit()
```

Drivers send this under the `tx_metadata` key of BEGIN's `extra`
dict (auto-commit runs: RUN's `extra`); hand-rolled Bolt clients may
also place the same keys at the top level of `extra`. A write to a node
whose *stored* type is outside `write_scope` fails the query—that covers
`CREATE`, `INSERT`, `MERGE`, `SET`, `REMOVE`, `DELETE`, `NODETACH DELETE`,
`DETACH DELETE`, and node-type DDL—as does a relationship write (edge
`CREATE`/`INSERT`, `DELETE r`, `SET r.p`, `REMOVE r.p`) with neither endpoint's
type in the list; `git_sha` /
`modified_by` are stamped on writes to `auto_timestamp` types. All
three are ignored by reads. Malformed values (non-list `write_scope`,
non-string `git_sha`) fail the BEGIN/RUN with a client error.

## CLI

```
kglite-bolt-server [OPTIONS] --graph <PATH>

Options:
  --graph <PATH>               .kgl graph file to serve
  --bind <ADDR>                Bind address [default: 127.0.0.1]
  --port <PORT>                Port [default: 7687]
  --readonly                   Reject mutations
  --save-on-exit               Save the served graph back to --graph on SIGINT/SIGTERM
                               (also KGLITE_BOLT_SAVE_ON_EXIT=1; refused with
                               --readonly and for disk-mode graphs)
  --checkpoint-interval <SECS> Save the served graph back to --graph every SECS
                               (also KGLITE_BOLT_CHECKPOINT_INTERVAL=<secs>;
                               unchanged graphs are skipped; same refusals)
  --checkpoint-wal-mib <MIB>   Checkpoint when the write-ahead log passes MIB and is
                               at least as large as the .kgl [default: 16 while a
                               log is kept; 0 disables]. Also
                               KGLITE_BOLT_CHECKPOINT_WAL_MIB=<mib>
  --durability <LEVEL>         What a committed write survives: full (power
                               loss), normal (this process dying), off — no log
                               [default: normal]. Also KGLITE_BOLT_DURABILITY=<level>;
                               refused with --readonly and for disk-mode graphs,
                               which serve the default at off instead
  --neo4j-compat               Report a Neo4j-compatible agent in the handshake
  --auth <MODE>                Authentication mode: none (default) or basic
  --auth-user <USER>           Username required with --auth basic
  --auth-pass <PASS>           Password required with --auth basic
  --idle-timeout <SECS>        Per-session idle timeout
  --handshake-timeout <SECS>   Time from accept to LOGON before the connection is closed (default 30, 0 = never)
  --max-sessions <N>           Max concurrent sessions
  --advertise-addr <HOST:PORT> Address advertised in routing table (for neo4j:// URIs)
  --tls-cert <PATH>            PEM-encoded TLS certificate chain
  --tls-key <PATH>             PEM-encoded TLS private key
```

## Driver identity and `--neo4j-compat`

By default the server identifies honestly in the Bolt handshake:

```
kglite-bolt-server/<version>
```

The official **Python** and **JavaScript** drivers accept this — they do not
inspect the server agent. The official **Java** driver does: it requires the
agent to begin with `Neo4j/` and otherwise aborts the connection before running
a single query.

```
UntrustedServerException: Server does not identify as a genuine Neo4j
instance: 'kglite-bolt-server/<version>'
```

Compatibility mode makes the server present an agent that satisfies that check,
while keeping the real product in the string:

```
Neo4j/2026.10.0 (kglite-bolt-server/<version>)
```

Two equivalent ways to turn it on — the flag wins if both are set:

```bash
kglite-bolt-server --graph graph.kgl --neo4j-compat

KGLITE_BOLT_NEO4J_COMPAT=1 kglite-bolt-server --graph graph.kgl
```

The environment variable accepts `1`, `true`, `yes` or `on` (any case), for
Docker, systemd and CI where editing an argv is awkward.

**Why it is off by default.** Claiming to be Neo4j is a claim about a different
product, so it is the operator's decision, not the server's. When a client whose
driver enforces the check connects while compatibility mode is off, the server
logs a warning naming both activation routes — so the fix is discoverable from
your own log rather than only from a client stack trace. Detection is a hint
only: the identity is never switched automatically on the strength of a
client-supplied string.

Compatibility mode changes the handshake's `server` field and the
`dbms.components()` rows clients use for product detection (a `Neo4j Kernel`
row reporting `2026.10.0` and a `Cypher` row advertising `5` and `25`). The `bolt_agent`
metadata remains `kglite-bolt-server/<version>` either way, because no driver
gates on it and the compatibility claim should travel no further than needed.

## Documentation

- **[Bolt server operator guide](https://kglite.readthedocs.io/en/latest/operators/bolt-server.html)**
  — deployment patterns, driver compatibility, OCC retry shape.
- **[kglite Rust API](https://docs.rs/kglite)** — for embedders
  who want the engine directly without the Bolt frontend.

## License

Dual-licensed under [MIT](https://github.com/kkollsga/kglite/blob/main/LICENSE-MIT) or [Apache-2.0](https://github.com/kkollsga/kglite/blob/main/LICENSE-APACHE), at your option.
