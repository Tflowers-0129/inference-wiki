const {test} = require('node:test');
const assert = require('node:assert/strict');
const {mix} = require('../dist/layer-mix.js');
const {batch} = require('../dist/batch-rows.js');
const {continuation, frames} = require('../dist/spec-model.js');
const {render, renderCompact} = require('../dist/spec-scene.js');
const {plan} = require('../dist/graph-replay.js');

test('swapping packed rows preserves each request state, absolute position and write slot', () => {
  for (const length of [6144, 8192]) {
    for (const order of ['ABC','BAC']) {
      const {offsets, rows} = batch(order, length);
      assert.deepEqual(offsets,[0,1,2,2050]);
      assert.deepEqual(rows.map(r=>r.logits),[0,1,2049]);
      const byId = Object.fromEntries(rows.map(r=>[r.name,r]));
      assert.equal(byId.A.state,6);
      assert.equal(byId.A.last,10399);
      assert.equal(byId.B.state,2);
      assert.equal(byId.B.last,11967);
      assert.equal(byId.C.first,14080);
      assert.equal(byId.C.last,16127);
      assert.equal(byId.C.delta,2048);
      assert.equal(byId.C.rejected,0);
      assert.equal(byId.C.sampled,Number(length===6144));
      assert.equal(byId.C.source,length===6144?'采样 ID':'原输入');
      for (const r of rows) assert.equal(r.prior+r.end-r.start-r.rejected,r.length);
    }
  }
});

test('Q changes the probabilities, V alone changes the weighted sum and can switch experts', () => {
  for (const [q,v,h,route,out] of [
    [0,0,[4,3],[0,2],[20/3,3]], [1,0,[3,4],[1,2],[3,20/3]],
    [0,1,[2,5],[1,2],[2,85/9]], [1,1,[2,5],[1,2],[2,85/9]]
  ]) {
    const result = mix(q,v);
    assert.deepEqual(result.weights,q?[.2,.4,.4]:[.4,.2,.4]);
    assert.deepEqual(result.h,h);
    assert.deepEqual(result.selected,route);
    assert.equal(result.router.filter(p=>p>0).length,2);
    assert.ok(result.out.every((x,i)=>Math.abs(out[i]-x)<1e-12));
  }
});

test('all speculation outcomes agree in both layouts and match chapter 5 replay addresses', () => {
  for (let a=0;a<=3;a++) {
    for (let k=0;k<=3;k++) {
      const next = continuation(a,k);
      const scene = frames(a).at(-1);
      const label = a===3?'b':'x';
      for (const draw of [renderCompact,render]) {
        const diagram = draw(scene,k);
        assert.ok(diagram.includes(label+'@'+(9+a)));
        if (k) assert.ok(diagram.includes((a===3?'f':'e')+k));
        assert.ok(!diagram.includes('undefined'));
      }
      if (a>=2 && (k===1 || k===3)) {
        const replay = plan(a,k);
        assert.deepEqual(next.slotMapping,replay.rows.map(r=>r.slot));
        assert.deepEqual(next.queryTokens,replay.rows.map(r=>r.token));
        assert.equal(next.seqLength,replay.length);
      }
    }
  }
});
