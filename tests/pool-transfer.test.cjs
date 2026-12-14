const { test } = require('node:test');
const assert = require('node:assert/strict');
const { transferPlan } = require('../dist/pool-transfer.js');

test('129 positions have one prefix page, but consume two complete PD pages', () => {
  const plan = transferPlan({ tokens: 129, layers: 1, remote: true, staged: false, hostHit: false });
  assert.equal(plan.length, 5);
  assert.deepEqual(plan.map(step => step.cross), [0, 32, 0, 64, 0]);
  assert.deepEqual(plan.map(step => step.local), [0, 0, 0, 0, 0]);
});

test('D host hits reduce only the first hop and preserve D device load', () => {
  for (const tokens of [129, 130, 257]) {
    for (const layers of [1, 2, 32]) {
      for (const remote of [false, true]) {
        for (const hostHit of [false, true]) {
          const plan = transferPlan({ tokens, layers, remote, staged: true, hostHit });
          const page = layers * 32;
          const pages = Math.ceil(tokens / 128);
          const [lookup, get, compute, stage, load, done] = plan;
          assert.equal(lookup.totalCross + lookup.totalLocal, 0);
          assert.equal(get.cross, remote ? page : 0);
          assert.equal(compute.totalCross + compute.totalLocal, page);
          assert.equal(stage.cross, (pages - Number(hostHit)) * page);
          assert.equal(load.local, pages * page);
          assert.equal(done.totalCross, get.cross + stage.cross);
          assert.equal(done.totalLocal, get.local + load.local);
        }
      }
    }
  }
});
