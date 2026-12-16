const test = require('node:test');
const assert = require('node:assert/strict');
const { timeline, at } = require('../dist/pool-timeline-model.js');

for (const backend of ['mooncake', 'memcache']) {
  for (const layerwise of [false, true]) {
    test(backend + (layerwise ? ' · per-layer waits and publication' : ' · whole-block waits and publication'), () => {
      for (const slow of [false, true]) {
        for (const warm of [false, true]) {
          const plan = timeline({ backend, layerwise, slow, warm });
          const event = id => plan.events.find(e => e.id === id);
          const completed = at(plan, plan.end);
          assert.equal(completed.storeKiB, 64);
          assert.equal(completed.pdKiB, 128);
          assert.equal(event('pd').start, event('proxy').end);
          assert.equal(event('proxy').start, event('compute1').end);
          assert.equal(at(plan, plan.received - 1).canDecode, false);
          assert.equal(at(plan, plan.received).canDecode, true);
          if (warm) {
            assert.equal(event('compute0').start, event('get0').end);
            assert.equal(event('compute1').start, Math.max(event('compute0').end, plan.secondReady));
            assert.equal(Boolean(event('wait1')), layerwise && slow);
            if (layerwise) assert.equal(event('get1').start, event('compute0').start);
          } else {
            assert.equal(at(plan, plan.published - 1).readable, false);
            assert.equal(at(plan, plan.published).readable, true);
            if (layerwise) {
              assert.equal(event('put0').start, event('compute0').end);
              const early = backend === 'memcache';
              assert.equal(Boolean(event('enqueue')), early);
              const ready = event('compute1').end - (early ? 1 : 0);
              if (early) assert.equal(event('enqueue').start, ready);
              assert.equal(event('put1').start, Math.max(ready, event('put0').end));
              assert.equal(plan.published, slow ? 11 : (early ? 7 : 8));
              if (slow) assert.equal(at(plan, plan.received).readable, false);
              assert.equal(event('commit').start, event('put1').end);
            } else {
              assert.equal(event('put').start, plan.forwardDone);
            }
          }
        }
      }
    });
  }
}

const { handoffTimeline, handoffAt } = require('../dist/pool-timeline-model.js');
test('resource queueing reduces true prefetch overlap while the gate and byte totals stay fixed', () => {
  for (const backend of ['mooncake', 'memcache']) {
    const options = {backend, warm: true, layerwise: true, slow: true};
    const immediate = timeline(options);
    const queued = timeline({...options, delayed: true});
    assert.equal(queued.firstReady, 5);
    assert.deepEqual([immediate.secondReady, queued.secondReady], [8,9]);
    assert.deepEqual([immediate.hidden, queued.hidden], [2,1]);
    assert.deepEqual([immediate.secondStart, queued.secondStart], [8,9]);
    assert.equal(at(queued, 5).active.some(e => e.id === 'queued'), true);
    assert.equal(at(queued, 5).storeKiB, 32);
    assert.equal(at(queued, 9).storeKiB, 64);
    assert.equal(queued.received - immediate.received, 1);
    const fast = timeline({...options, slow:false, delayed:true});
    assert.equal(fast.secondStart, fast.firstReady + 2);
    assert.equal(fast.hidden, 1);
    for (const override of [{warm:false}, {layerwise:false}]) {
      assert.deepEqual(timeline({...options,...override, delayed:true}), timeline({...options,...override}));
    }
  }
});

test('a full local first page skips all reads at 129 and only skips the full object at 130', () => {
  for (const layerwise of [false, true]) {
    for (const background of [false, true]) {
      const base = {layerwise, lag:true, background, local:true};
      const full = handoffTimeline({...base, tokens:129});
      assert.equal(full.saved, 66048);
      assert.equal(full.fetched, 0);
      assert.equal(full.missing, 0);
      assert.equal(full.readyA, full.published + 1);
      assert.equal(full.readyA, full.readyB);
      assert.equal(full.events.some(e => ['A', 'B', 'other'].includes(e.lane) || e.id === 'wait-d'), false);
      assert.equal(handoffAt(full, full.end).received, 0);
      assert.equal(handoffAt(full, full.published).canRun, false);
      assert.equal(handoffAt(full, full.published + 1).canRun, true);
      const tail = handoffTimeline({...base, tokens:130});
      assert.equal(tail.saved, 66560);
      assert.equal(tail.fetched, 1024);
      assert.equal(tail.missing, 1);
      assert.equal(handoffAt(tail, tail.readyA).received, 1024);
      assert.equal(handoffAt(tail, tail.end).received, 2048);
      assert.equal(tail.events.some(e => e.id === 'others'), background);
      assert.equal(tail.events.some(e => e.id === 'blocking'), !background);
      assert.equal(tail.events.find(e => e.id === 'getA').call.includes('receiver.submit'), background);
      assert.equal(tail.readyB - tail.readyA, 2);
    }
  }
});

for (const layerwise of [true, false]) {
  test('MemCache PD waits for publication and both TP ranks, layerwise=' + layerwise, () => {
    for (const tokens of [129, 130]) {
      for (const lag of [false, true]) {
        const plan = handoffTimeline({ layerwise, tokens, lag });
        const find = id => plan.events.find(e => e.id === id);
        assert.equal(plan.saved, tokens === 129 ? 66048 : 66560);
        assert.equal(plan.fetched, tokens === 129 ? 65536 : 66560);
        assert.equal(find('proxy').start, layerwise ? 7 : 9);
        assert.equal(find('proxy').start, plan.published);
        assert.equal(find('getA').start, find('proxy').end);
        assert.equal(find('getB').start, find('proxy').end);
        assert.equal(find('getB').end - find('getA').end, lag ? 2 : 0);
        assert.equal(handoffAt(plan, plan.readyA).ranks, lag ? 1 : 2);
        assert.equal(handoffAt(plan, plan.readyB - 1).canRun, false);
        assert.equal(handoffAt(plan, plan.readyB).canRun, true);
        assert.equal(find('resume').start, plan.readyB);
        assert.equal(handoffAt(plan, plan.end).received, plan.fetched * 2);
        if (layerwise) assert.equal(find('send0').start, find('layer1').start);
        else assert.equal(find('full').start, find('layer1').end);
      }
    }
  });
}
