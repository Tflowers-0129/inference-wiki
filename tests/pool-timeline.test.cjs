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
