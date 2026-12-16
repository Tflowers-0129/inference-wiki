const test = require('node:test');
const assert = require('node:assert/strict');
const { MAX_STEP, stateAt, byteView } = require('../dist/kv-decode-model.js');

test('the same slot maps to different layer offsets while reserved and valid bytes stay fixed', () => {
  for (const layout of ['LBHNC', 'BLHNC']) {
    const [initial, reserved, written] = [0, 1, 2].map(step => byteView(stateAt(step), layout));
    assert.deepEqual(initial.offsets, []);
    assert.equal(initial.allocated, 2048);
    assert.equal(reserved.valid, 2048);
    assert.equal(reserved.allocated, 3072);
    assert.equal(written.valid, 2304);
    assert.equal(written.allocated, 3072);
    assert.deepEqual(reserved.offsets, written.offsets);
    assert.equal(written.blockStride, layout === 'LBHNC' ? 1024 : 2048);
    assert.deepEqual(written.offsets, layout === 'LBHNC'
      ? [{k:9216, v:9344}, {k:21504, v:21632}]
      : [{k:18432, v:18560}, {k:19456, v:19584}]);
    for (let step = 3; step <= MAX_STEP; step++) assert.deepEqual(byteView(stateAt(step), layout), written);
  }
});

test('allocation maps position 8 to slot 36 before the KV write', () => {
  const history = stateAt(0);
  const allocated = stateAt(1);
  const written = stateAt(2);
  const emptySlots = [null, null, null, null];

  assert.deepEqual(history.blockTable, [7, 2]);
  assert.deepEqual(history.pages, [
    { physicalBlock: 7, allocated: true, slots: [0, 1, 2, 3] },
    { physicalBlock: 2, allocated: true, slots: [4, 5, 6, 7] },
    { physicalBlock: 9, allocated: false, slots: emptySlots },
  ]);
  assert.equal(history.writeSlot, null);
  assert.equal(allocated.position, 8);
  assert.equal(allocated.blockSize, 4);
  assert.deepEqual(allocated.blockTable, [7, 2, 9]);
  assert.equal(allocated.writeSlot, 36);
  assert.deepEqual(allocated.pages[2], { physicalBlock: 9, allocated: true, slots: emptySlots });
  assert.deepEqual(written.blockTable, allocated.blockTable);
  assert.equal(written.writeSlot, allocated.writeSlot);
  assert.deepEqual(written.pages.slice(0, 2), history.pages.slice(0, 2));
  assert.deepEqual(written.pages[2], { physicalBlock: 9, allocated: true, slots: [8, null, null, null] });
});

test('reads reveal only valid positions in logical block order before output', () => {
  const allPositions = Array.from({ length: 9 }, (_, position) => position);
  const readCounts = [0, 0, 0, 4, 8, 9, 9];
  assert.equal(MAX_STEP, 6);

  for (const [step, count] of readCounts.entries()) {
    const state = stateAt(step);
    assert.equal(state.step, step);
    assert.deepEqual(state.readPositions, allPositions.slice(0, count));
    assert.equal(state.attentionReady, step >= 5);
    assert.equal(state.outputReady, step === MAX_STEP);
  }
});
