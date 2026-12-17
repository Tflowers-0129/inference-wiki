const {test} = require('node:test');
const assert = require('node:assert/strict');
const {schedule,state} = require('../dist/capacity-queue.js');
const {mergeCase} = require('../dist/cp-merge.js');

test('a permit is released at the previous completion; visible SLO uses the stated origin', () => {
  for (const [limit, sent] of [[1,[0,100,200]],[2,[0,20,100]],[3,[0,20,40]]]) {
    const {rows,points} = schedule(limit);
    assert.deepEqual(rows.map(r => r.sent),sent);
    assert.equal(rows.filter(r => r.first-r.arrival<=100).length,limit);
    assert.ok(rows.every(r => r.first-r.sent === 60 && (r.end-r.first)/4 === 10));
    assert.equal(points.at(-1), Math.max(...rows.map(r=>r.end)));
    for (const t of points) assert.ok(rows.filter(r=>t>=r.sent && t<r.end).length<=limit);
  }
  const {rows}=schedule(1);
  assert.equal(state(rows[0],100),'结束，已归还名额');
  assert.equal(state(rows[1],100),'已发送，等待首字');
  assert.equal(state(rows[2],100),'在客户端排队');
});

test('two local outputs reduce to full attention with masked and fully masked rows', () => {
  for (const [mode,value] of [['unequal',9.25],['equal',6.5],['empty',1],['none',0]]) {
    assert.ok(Math.abs(mergeCase(mode).output-value) < 1e-12);
  }
  assert.deepEqual(mergeCase('none').weights,[0,0]);
});
