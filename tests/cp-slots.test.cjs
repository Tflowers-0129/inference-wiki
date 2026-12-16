const test = require('node:test');
const assert = require('node:assert/strict');
const { snapshot } = require('../dist/cp-slots.js');

test('Replaying a prefix with a new interleave changes the owner but preserves every value', () => {
  const values = [2,2,11,11,2,2,11,11,2];
  for (const interval of [1,2,4]) {
    const expected = [[], []];
    const cursor = [28,29,30,31,12,13,14,15];
    for (const [p,value] of values.entries()) {
      const owner = Math.floor(p/interval) % 2;
      const {ranks,current,output} = snapshot(p,interval);
      const slot = cursor[expected[owner].length];
      expected[owner].push(p);
      assert.equal(current.owner, owner);
      assert.equal(ranks[owner].write, slot);
      assert.equal(ranks[owner].slots[slot], p);
      assert.equal(ranks[1-owner].write, -1);
      assert.equal(current.slot, slot);
      assert.equal(output, values.slice(0,p+1).reduce((a,b) => a+b,0) / (p+1));
      for (const [idx,rank] of ranks.entries()) {
        assert.equal(rank.length, expected[idx].length);
        assert.deepEqual(Object.values(rank.slots).sort((a,b)=>a-b), expected[idx]);
        assert.equal(rank.sum, expected[idx].reduce((sum,i) => sum+values[i],0));
      }
    }
  }
});

test('Two local slots with number 30 store different positions and a page change uses slot 12', () => {
  const {ranks,output} = snapshot(8,2);
  assert.equal(ranks[0].slots[30],4);
  assert.equal(ranks[1].slots[30],6);
  assert.deepEqual(ranks.map(r=>r.write), [12,-1]);
  assert.deepEqual(ranks.map(r=>r.sum), [10,44]);
  assert.deepEqual(snapshot(8,1).ranks.map(r=>r.sum), [28,26]);
  assert.equal(output,6);
  assert.equal(snapshot(6,1).current.slot,31);
  assert.equal(snapshot(7,2).current.slot,31);
});

test('Out of range positions and unsupported interleaves are rejected', () => {
  for (const [position,interleave] of [[-1,2],[9,2],[1.5,1],[2,0],[3,3],[2,8]]) {
    assert.throws(() => snapshot(position,interleave), RangeError);
  }
});
