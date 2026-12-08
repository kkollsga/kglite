import test from 'node:test';
import assert from 'node:assert/strict';
import vm from 'node:vm';
import { join } from 'node:path';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import {
  open,
  trimMemory,
  Time,
  ZonedDateTime,
} from '../index.js';
import { freshGraph } from './helpers.mjs';

function scratch(t) {
  const dir = mkdtempSync(join(tmpdir(), 'kglite-node-hardening-'));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  return dir;
}

test('UniqueId respects integers: bigint and collapses with equal Int64 in DISTINCT/GROUP BY', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'kglite-node-hardening-'));
  const g = await open(join(dir, 'ids.kgl'), { durability: 'off', integers: 'bigint' });
  try {
    await g.executeWrite('CREATE (:Item {tag: "auto"})');
    await g.executeWrite('CREATE (:Item {id: 0, tag: "explicit"})');

    const all = await g.executeRead('MATCH (n:Item) RETURN n.id AS id ORDER BY n.tag');
    assert.equal(typeof all.rows[0].id, 'bigint', 'auto-assigned UniqueId must be bigint under integers: bigint');
    assert.equal(typeof all.rows[1].id, 'bigint');
    assert.equal(all.rows[0].id, 0n);
    assert.equal(all.rows[1].id, 0n);

    const distinct = await g.executeRead('MATCH (n:Item) RETURN DISTINCT n.id AS id');
    assert.equal(distinct.rows.length, 1);

    const grouped = await g.executeRead('MATCH (n:Item) RETURN n.id AS id, count(*) AS c');
    assert.equal(grouped.rows.length, 1);
    assert.equal(grouped.rows[0].c, 2n);
  } finally {
    await g.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('trimMemory, graphInfo, and vacuum reclaim tombstones and respect readOnly', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'kglite-node-hardening-'));
  const path = join(dir, 'vac.kgl');
  const g = await open(path, { durability: 'normal' });
  let ro = null;
  try {
    await g.executeWrite('UNWIND range(1, 50) AS i CREATE (:Row {id: i})');
    await g.executeWrite('MATCH (n:Row) WHERE n.id % 2 = 0 DELETE n');

    const before = await g.graphInfo();
    assert.equal(before.nodeCount, 25);
    assert.ok(before.nodeTombstones >= 24, `expected tombstones, got ${before.nodeTombstones}`);

    const report = await g.vacuum();
    assert.ok(report.tombstonesRemoved >= 24, `expected reclaimed tombstones, got ${JSON.stringify(report)}`);
    assert.ok(report.nodesRemapped > 0);

    const after = await g.graphInfo();
    assert.equal(after.nodeCount, 25);
    assert.equal(after.nodeTombstones, 0);

    trimMemory();

    await g.checkpoint();
    ro = await open(path, { readOnly: true });
    const roInfo = await ro.graphInfo();
    assert.equal(roInfo.nodeCount, 25);
    await assert.rejects(ro.vacuum(), (e) => e.code === 'ReadOnly');
  } finally {
    if (ro) await ro.close();
    await g.close();
    rmSync(dir, { recursive: true, force: true });
  }
});

test('tx.commit returns end-of-transaction warnings and failed commit does not claim committed', async (t) => {
  const { graph, cleanup } = await freshGraph();
  t.after(async () => {
    await graph.close();
    cleanup();
  });

  // 1. Failed commit (conflict) must NOT report "already committed" on subsequent use.
  const a = await graph.begin();
  const b = await graph.begin();
  await a.run('CREATE (:Box {id: 1})');
  await b.run('CREATE (:Box {id: 2})');
  const resA = await a.commit();
  assert.deepEqual(resA.warnings, []);
  await assert.rejects(b.commit(), (e) => e.code === 'TransactionConflict');
  assert.equal(b.finished, true);
  await assert.rejects(
    b.run('RETURN 1'),
    (e) => e.code === 'TransactionClosed' && !/already committed/i.test(e.message),
  );

  // 2. Warn-level required relationship surfaces on tx.commit().warnings.
  await graph.declareOntology({
    classes: { Order: {}, Customer: {} },
    relationships: {
      PLACED_BY: {
        domain: 'Order',
        range: 'Customer',
        required: true,
        enforcement: 'warn',
      },
    },
  });
  const tx = await graph.begin();
  await tx.run('CREATE (:Order {id: 10})');
  const committed = await tx.commit();
  assert.ok(Array.isArray(committed.warnings));
  assert.ok(
    committed.warnings.some((w) => /PLACED_BY/i.test(w)),
    `expected PLACED_BY warning, got ${JSON.stringify(committed.warnings)}`,
  );
});

test('cross-realm plain objects work in params and declareOntology', async (t) => {
  const { graph, cleanup } = await freshGraph();
  t.after(async () => {
    await graph.close();
    cleanup();
  });

  const vmParams = vm.runInNewContext('({ x: 42, nested: { label: "ok" } })');
  const r = await graph.executeRead('RETURN $x AS x, $nested.label AS lbl', vmParams);
  assert.equal(r.rows[0].x, 42);
  assert.equal(r.rows[0].lbl, 'ok');

  const vmOntology = vm.runInNewContext('({ classes: { Widget: { abstract: true } } })');
  const declared = await graph.declareOntology(vmOntology);
  assert.deepEqual(declared.warnings, []);

  // Cross-realm Map must still be rejected as a non-plain object
  const vmMap = vm.runInNewContext('new Map([["a", 1]])');
  await assert.rejects(
    graph.executeRead('RETURN $m', { m: vmMap }),
    (e) => e.code === 'InvalidArgument',
  );

  // 1-hop null-prototype chain (custom class or Object.create(Object.create(null))) must be rejected
  const twoHop = Object.create(Object.create(null));
  await assert.rejects(
    graph.executeRead('RETURN $m', { m: twoHop }),
    (e) => e.code === 'InvalidArgument',
  );
  class NullProtoClass {}
  Object.setPrototypeOf(NullProtoClass.prototype, null);
  await assert.rejects(
    graph.executeRead('RETURN $m', { m: new NullProtoClass() }),
    (e) => e.code === 'InvalidArgument',
  );
});

test('i32::MIN offsetSeconds rejects cleanly with InvalidArgument', () => {
  assert.throws(() => new Time(10, 0, 0, 0, -2147483648), (e) => e.code === 'InvalidArgument');
  assert.throws(
    () => new ZonedDateTime(2024, 1, 1, 0, 0, 0, 0, -2147483648),
    (e) => e.code === 'InvalidArgument',
  );
});

test('pre-aborted AbortSignal preserves signal.reason as error.cause', async (t) => {
  const { graph, cleanup } = await freshGraph();
  t.after(async () => {
    await graph.close();
    cleanup();
  });

  const reason = new Error('pre-aborted-reason');
  const ac = new AbortController();
  ac.abort(reason);

  for (const call of [
    () => graph.executeRead('RETURN 1', null, { signal: ac.signal }),
    () => graph.executeWrite('CREATE (:Nope)', null, { signal: ac.signal }),
  ]) {
    await assert.rejects(call(), (e) => e.code === 'Cancelled' && e.cause === reason);
  }
  const tx = await graph.begin();
  await assert.rejects(
    tx.run('RETURN 1', null, { signal: ac.signal }),
    (e) => e.code === 'Cancelled' && e.cause === reason,
  );
  await tx.rollback();
});

test('backup refusal maps to InvalidArgument and close abandons open streams', async (t) => {
  const dir = scratch(t);
  const path = join(dir, 'live.kgl');
  const g = await open(path, { durability: 'normal' });
  await g.executeWrite('UNWIND range(1, 20) AS i CREATE (:Item {id: i})');

  await assert.rejects(g.backup(path), (e) => e.code === 'InvalidArgument');

  const stream = g.stream('MATCH (n:Item) RETURN n.id AS id', null, { batchSize: 2 });
  const first = await stream.next();
  assert.equal(first.done, false);

  await g.close();
  const afterClose = await stream.next();
  assert.equal(afterClose.done, true);
});
