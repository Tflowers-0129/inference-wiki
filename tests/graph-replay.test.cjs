const test = require('node:test');
const assert = require('node:assert/strict');
const { plan } = require('../dist/graph-replay.js');

test('Graph width stays four as accepted history changes, and a shorter batch misses', () => {
  for (const [accepted, first, length, slots] of [[2, 'x', 15, [39,40,41,42]], [3, 'b', 16, [40,41,42,43]]]) {
    const result = plan(accepted, 3);
    assert.equal(result.replay, true);
    assert.equal(result.rows[0].token, first);
    assert.equal(result.length, length);
    assert.deepEqual(result.rows.map(row => row.slot), slots);
    const short = plan(accepted, 1);
    assert.equal(short.replay, false);
    assert.deepEqual(short.rows.map(row => row.slot), slots.slice(0, 2));
  }
});
