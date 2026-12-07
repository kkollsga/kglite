import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createRequire } from 'node:module';

const require = createRequire(import.meta.url);
const { open, memoryStats, resetMemoryPeak } = require('../index.js');

test('memoryStats() tracks engine allocations and resetMemoryPeak() resets the peak', async () => {
  const dir = mkdtempSync(join(tmpdir(), 'kglite-node-mem-'));
  try {
    const before = memoryStats();
    assert.equal(typeof before.currentBytes, 'number');
    assert.equal(typeof before.peakBytes, 'number');
    assert.equal(typeof before.totalAllocs, 'number');
    assert.ok(before.peakBytes >= before.currentBytes);

    const g = await open(join(dir, 'g.kgl'), { durability: 'off' });
    const payload = 'x'.repeat(1024);
    await g.executeWrite(
      'UNWIND range(1, 2000) AS i CREATE (:Item {id: i, body: $payload})',
      { payload },
    );

    const loaded = memoryStats();
    assert.ok(
      loaded.currentBytes > before.currentBytes,
      `expected currentBytes (${loaded.currentBytes}) > before (${before.currentBytes})`,
    );
    assert.ok(loaded.peakBytes >= loaded.currentBytes);
    assert.ok(loaded.totalAllocs > before.totalAllocs);

    await g.close();

    const closed = memoryStats();
    assert.ok(
      closed.currentBytes < loaded.currentBytes,
      `expected currentBytes (${closed.currentBytes}) < loaded (${loaded.currentBytes}) after close`,
    );
    assert.ok(closed.peakBytes >= loaded.peakBytes);

    resetMemoryPeak();
    const afterReset = memoryStats();
    assert.ok(afterReset.peakBytes >= afterReset.currentBytes);
    assert.ok(
      afterReset.peakBytes < loaded.peakBytes,
      `expected reset peak (${afterReset.peakBytes}) < loaded peak (${loaded.peakBytes})`,
    );
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
