const test = require('node:test');
const assert = require('node:assert/strict');
const {schedule, describe} = require('../dist/dbo-player.js');

for (const [gemm, expectedEnd] of [[7, 21], [10, 27]]) {
  test('小 GEMM 用 ' + gemm + ' 格时，泳道顺序、依赖和就绪点一致', () => {
    const plan = schedule(gemm);
    assert.equal(plan.wholeEnd, 26);
    assert.equal(plan.splitEnd, expectedEnd);
    const split = plan.events.filter(e => e.group === '拆批');
    for (const lane of ['通信', '计算']) {
      const events = split.filter(e => e.lane === lane).sort((a, b) => a.start - b.start);
      for (let i = 1; i < events.length; i++) assert.ok(events[i - 1].end <= events[i].start);
    }
    for (const batch of ['0','1']) {
      const operations = split.filter(e => e.batch === batch);
      const event = stage => operations.find(e => e.stage === stage);
      assert.ok(event('D').end <= event('G').start);
      assert.ok(event('G').end <= event('C').start);
    }
    assert.equal(plan.points[0], 0);
    assert.equal(plan.points.at(-1), Math.max(expectedEnd, 26));
    let overlap = 0;
    for (let t = 0; t < expectedEnd; t++) {
      const busy = split.filter(e => e.start <= t && t < e.end);
      if (busy.length === 2) overlap++;
      assert.ok(!describe(plan, '拆批', t).includes('已全部返回'));
    }
    assert.equal(overlap, 7);
    assert.match(describe(plan, '拆批', expectedEnd), /已全部返回/);
  });
}
