const test = require('node:test');
const assert = require('node:assert/strict');
const { plan } = require('../dist/pp-pipeline.js');

test('independent batches fill the middle slot; both stages drain in three slots', () => {
  const result = plan(2, 1);
  assert.deepEqual(result.slots.map(s => [s.first, s.second]), [['A', null], ['B', 'A'], [null, 'B']]);
  assert.deepEqual(result.slots.map(s => s.aReady), [false, true, true]);
  assert.equal(result.busy, 4);
});

test('ready B waits in slot 3 while A occupies the slower downstream stage', () => {
  const result = plan(2, 2);
  assert.deepEqual(result.jobs, [
    { name: 'A', first: 1, start: 2, end: 3 },
    { name: 'B', first: 2, start: 4, end: 5 }
  ]);
  assert.deepEqual(result.slots.map(s => s.waiting), [null, null, 'B', null, null]);
  assert.deepEqual(result.slots.map(s => s.part), [0, 1, 2, 1, 2]);
  assert.deepEqual(result.slots.map(s => s.aReady), [false, false, true, true, true]);
  assert.equal(result.busy, 6);
});

test('one batch cannot advance its next token until sampling at the second-stage boundary', () => {
  for (const duration of [1, 2]) {
    const result = plan(1, duration);
    assert.equal(result.slots.length, 1 + duration);
    assert(result.slots.slice(0, -1).every(s => !s.aReady));
    assert(result.slots.at(-1).aReady);
    assert(result.slots.slice(1).every(s => !s.first && s.second === 'A' && !s.waiting));
    assert.equal(result.busy, 1 + duration);
  }
});

test('only the documented scenarios are accepted', () => {
  for (const [batches, duration] of [[0, 1], [1, 3], [2, -1]]) {
    assert.throws(() => plan(batches, duration), RangeError);
  }
});
