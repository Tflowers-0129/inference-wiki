const test = require('node:test');
const assert = require('node:assert/strict');
const { recoveryPath } = require('../dist/pd-recovery.js');

test('the valid transferred prefix and the local replay start differ on full success', () => {
  const path = recoveryPath('success');
  assert.equal(path.valid, 385);
  assert.equal(path.start, 384);
  assert.deepEqual(path.chunks, [1]);
});

test('reporting one invalid middle page truncates later pages, while a failed entire task keeps none', () => {
  const partial = recoveryPath('partial');
  assert.equal(partial.valid, 128);
  assert.deepEqual(partial.chunks, [128, 128, 1]);
  const whole = recoveryPath('whole');
  assert.equal(whole.valid, 0);
  assert.deepEqual(whole.chunks, [128, 128, 128, 1]);
  for (const path of [partial, whole]) assert.equal(path.start + path.chunks.reduce((a, b) => a + b), 385);
});

test('cancellation preserves target pages while the last worker is still reading and skips local replay', () => {
  const cancel = recoveryPath('cancel');
  assert.equal(cancel.valid, null);
  assert.equal(cancel.start, null);
  assert.deepEqual(cancel.chunks, []);
  assert.match(cancel.lanes[2][1], /保留目标页/);
  assert.match(cancel.lanes[2][3], /归还目标页/);
});

test('all four scenarios retain source references until producer completion and show five steps per lane', () => {
  for (const mode of ['success', 'whole', 'partial', 'cancel']) {
    const path = recoveryPath(mode);
    assert.match(path.lanes[0][1], /一份 DONE/);
    assert.match(path.notes[3], /finished_sending/);
    assert.equal(path.notes.length, 5);
    assert.ok(path.lanes.every(lane => lane.length === path.notes.length));
  }
});
