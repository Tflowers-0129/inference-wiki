const test = require('node:test');
const assert = require('node:assert/strict');
const { plan, verify } = require('../dist/graph-replay.js');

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

test('Speculative verification keeps the anchor KV once and leaves the last emitted token unwritten', () => {
  for (const previous of [2,3]) for (const width of [1,3]) {
    const input = plan(previous,width);
    for (let n = 0; n <= width; n++) {
      const v = verify(input,n);
      assert.deepEqual(v.kept.concat(v.rejected), input.rows);
      assert.equal(v.kept.length,n+1);
      assert.equal(v.nextPosition,input.rows[0].pos+n+1);
      assert.equal(v.emitted.length,n+1);
      assert.ok(!v.emitted.includes(input.rows[0].token));
      assert.equal(v.emitted.at(-1), n===width ? 'z' : 'y');
      assert.equal(v.kept.at(-1).pos, v.nextPosition-1);
      if (n < width) assert.equal(v.rejected[0].pos,v.nextPosition);
    }
    for (const n of [-1, width+1, 0.5]) assert.throws(() => verify(input,n),RangeError);
  }
  const v = verify(plan(2,3),1);
  assert.deepEqual(v.emitted,['e1','y']);
  assert.deepEqual(v.rejected.map(r=>r.slot),[41,42]);
  assert.equal(v.nextPosition,13);
});
