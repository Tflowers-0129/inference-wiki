const test = require('node:test');
const assert = require('node:assert/strict');
const {
  presets, shapes, steps, tpOptions, dcpOptions, snapshot,
} = require('../dist/kv-cache-model.js');

test('two requests share the first physical page, not a query', () => {
  const states = steps.map((_, i) => snapshot(presets.shared, i));
  const [a, both, reserved, written, b, free, x] = states;
  assert.deepEqual(states.map(s => s.held), [2, 3, 5, 5, 3, 0, 1]);
  assert.deepEqual(states.map(s => s.groups[0].refs), [1, 2, 2, 2, 1, 0, 1]);
  assert.deepEqual(states.map(s => s.total.payload), [4096, 6144, 6144, 7168, 4608, 0, 2048]);
  assert.equal(a.localBytes, 512);
  assert.equal(both.hit, 4);
  assert.equal(reserved.cards[0].reserved, 1024);
  assert.equal(reserved.cards[0].read, null);
  assert.equal(written.cards[0].tail, 3072);
  assert.equal(written.total.read, 9216);
  assert.equal(written.capacity, 10240);
  assert.equal(written.saved, 2048);
  assert.deepEqual(written.groups.map(g => Array.from({length:g.count}, (_, j) => written.pageAt(g,j,0).id)),
    [[7], [2, 9], [10, 11]]);
  assert.equal(b.released, 2);
  assert.equal(free.pageAt(free.groups[0], 0, 0).refs, 0);
  assert.deepEqual(x.pageAt(x.groups[0], 0, 0), {id:7, refs:1, filled:4, owner:'X', append:false});
  assert.equal(x.released, 4);
  const cold = snapshot({...presets.shared, prefix: 0});
  assert.equal(cold.capacity, written.capacity + written.saved);
  assert.equal(cold.total.read, written.total.read);
});

test('full-page matching stops before the last prompt token, even with identical input', () => {
  const c = {...presets.shared, prefix: 8};
  assert.equal(snapshot(c).hit, 4);
  assert.equal(snapshot({...c, length: 10}).hit, 8);
  assert.equal(snapshot({...c, block: 8}).hit, 0);
  assert.equal(snapshot({...c, tp: 2, dcp: 2}).hit, 0);
  assert.equal(snapshot({...c, tp: 2, dcp: 2, length: 10}).hit, 8);
  assert.equal(snapshot({...c, requests: 1}).hit, 0);
});

test('Qwen3-8B geometry and teaching variants count stored KV, excluding scales', () => {
  const q = snapshot(presets.long);
  assert.equal(q.tokenBytes, 144 * 1024);
  assert.equal(q.localBytes, 36 * 1024);
  assert.equal(q.capacity, 144 * 1024 ** 2);
  assert.equal(q.total.read, 576 * 1024 ** 2);
  assert.equal(snapshot({...presets.long, bytes:1}).capacity, q.capacity / 2);
  assert.equal(snapshot({...presets.long, length:4097}).capacity, q.capacity + 16 * q.localBytes);
  assert.equal(snapshot({...presets.long, model:'mha'}).tokenBytes, 576 * 1024);
  assert.equal(snapshot({...presets.long, model:'mqa'}).tokenBytes, 18 * 1024);
  assert.equal(snapshot({...presets.long, model:'mla'}).tokenBytes, 36 * 576 * 2);
});

test('DCP shares one virtual block ID, but slot counts and reads differ across cards', () => {
  const r = snapshot(presets.split);
  assert.equal(r.span, 8);
  assert.deepEqual(r.cards.map(c => c.rows), [5, 4]);
  assert.deepEqual(r.cards.map(c => c.read), [2560, 2048]);
  assert.deepEqual(r.cards.map(c => c.tail), [1536, 2048]);
  assert.equal(r.total.capacity, 8192);
  assert.equal(r.total.payload, 4608);
  assert.equal(r.pageAt(r.groups[0], 1, 1).filled, 0);
  assert.equal(snapshot({...presets.split, dcp:1}).total.payload, 9216);
  const replicated = snapshot({...presets.long, tp:16});
  assert.equal(replicated.heads, 1);
  assert.equal(replicated.total.payload, 2 * snapshot(presets.long).total.payload);
  assert.equal(snapshot({...presets.long, tp:16, dcp:2}).total.payload, snapshot(presets.long).total.payload);
});

test('available options exclude incompatible DCP and out-of-range sizes', () => {
  assert.deepEqual(dcpOptions('gqa', 4), [1]);
  assert.deepEqual(dcpOptions('gqa', 16), [1, 2]);
  assert.deepEqual(dcpOptions('mha', 16), [1]);
  for (const edit of [{requests:0}, {prefix:9}, {block:0}, {length:2.2}, {model:'other'},
    {tp:16}, {dcp:2}, {bytes:0}]) {
    assert.throws(() => snapshot({...presets.shared, ...edit}), RangeError);
  }
  assert.throws(() => snapshot(presets.shared, steps.length), RangeError);
});

test('page IDs, occupancy, pending writes and tail space agree at every step and valid TP/DCP', () => {
  for (const model of Object.keys(shapes)) for (const tp of tpOptions(model)) {
    for (const dcp of dcpOptions(model,tp)) for (const length of [2, 8, 9, 10, 34]) {
      const c = {...presets.shared, model, tp, dcp, requests:3, length, prefix:length-1};
      for (let step = 0; step < steps.length; step++) {
        const s = snapshot(c, step);
        for (const [rank, r] of s.cards.entries()) {
          const pages = s.groups.flatMap(g => Array.from({length:g.count}, (_, j) => s.pageAt(g,j,rank)));
          assert.equal(new Set(pages.map(p => p.id)).size, pages.length);
          assert.equal(pages.filter(p => p.refs).length, s.held);
          assert.equal(pages.reduce((n,p) => n + p.filled, 0), r.liveRows);
          assert.equal(r.payload + r.reserved + r.tail, s.capacity);
          assert.ok(r.tail >= 0);
          if (step === 3) assert.equal(pages.reduce((n,p) => n + p.refs*p.filled, 0)*s.localBytes, r.read);
        }
        if (step === 3) {
          const copies = Math.max(1, tp / shapes[model].kv) / dcp;
          assert.equal(s.total.read, length * c.requests * s.tokenBytes * copies);
          assert.equal(s.total.payload, (length*c.requests - s.hit*(c.requests-1)) * s.tokenBytes * copies);
        }
      }
    }
  }
});

test('a 2048-token shared prefix saves capacity; both queries still use it', () => {
  const c = {...presets.long, requests:2, prefix:2048};
  const mib = 1024 ** 2;
  const both = snapshot(c);
  assert.equal(both.held, 384);
  assert.equal(both.capacity, 216 * mib);
  assert.equal(both.cards[0].read, 288 * mib);
  const packed = snapshot({...c, bytes:1});
  assert.equal(packed.capacity, 108 * mib);
  assert.equal(packed.cards[0].read, 144 * mib);
  const reused = snapshot(c, 6);
  assert.deepEqual(reused.groups.map(g => [g.owner, g.count, g.refs]),
    [['X',1,1],['前缀',127,0],['A',128,0],['B',128,0]]);
  assert.equal(reused.pageAt(reused.groups[1], 0, 0).id, 2);
});
