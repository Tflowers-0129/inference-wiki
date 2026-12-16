const test = require('node:test');
const assert = require('node:assert/strict');
const {unpack} = require('../dist/quant-unpack.js');

test('k changes the weight word and group at 64 while j selects the same zero nibble', () => {
  const left = unpack(0, 63), right = unpack(0, 64), next = unpack(0, 65);
  assert.deepEqual([left.wordIndex, left.code, left.group, left.zero, left.value], [7,12,0,8,0.0240478515625]);
  assert.deepEqual([right.wordIndex, right.code, right.group, right.zero, right.value], [8,7,1,7,0]);
  assert.equal(next.value, -0.040802001953125);
  assert.equal(left.value - next.value, 0.064849853515625);
});

test('j crosses packed zero rows at 8 without changing the input group', () => {
  const seven = unpack(7, 64), eight = unpack(8, 64);
  assert.deepEqual([seven.zeroIndex, seven.code, seven.zero, seven.value], [0,3,7,-0.016357421875]);
  assert.deepEqual([eight.zeroIndex, eight.code, eight.zero, eight.value], [1,12,8,0.018798828125]);
  for (let j = 0; j <= 8; j++) {
    for (let k = 56; k <= 71; k++) {
      const v = unpack(j, k);
      const digit = (word, idx) => parseInt(word.toString(16).padStart(8, '0')[7 - idx % 8], 16);
      assert.equal(v.code, digit(v.word, k));
      assert.equal(v.zero, digit(v.zeroWord, j));
      assert.equal(v.group, k < 64 ? 0 : 1);
    }
  }
  for (const pair of [[-1,64],[9,64],[0,55],[0,72],[1.5,64]]) assert.throws(() => unpack(...pair), RangeError);
});
