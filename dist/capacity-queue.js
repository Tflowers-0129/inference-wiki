(function () {
  'use strict';
  function schedule(permits) {
    const released = Array(permits).fill(0);
    const rows = [0,20,40].map((arrival, i) => {
      const slot = released.indexOf(Math.min(...released));
      const sent = Math.max(arrival, released[slot]);
      released[slot] = sent + 100;
      return {name:['A','B','C'][i], arrival, sent, first:sent + 60, end:released[slot]};
    });
    const points = [...new Set(rows.flatMap(r => [r.arrival, r.sent, r.first, r.end]))].sort((a,b) => a-b);
    return {rows, points};
  }
  function state(row, time) {
    if (time < row.arrival) return '还未到达';
    if (time < row.sent) return '在客户端排队';
    if (time < row.first) return '已发送，等待首字';
    return time < row.end ? '已看到首字，继续接收' : '结束，已归还名额';
  }
  if (typeof module === 'object' && module.exports) module.exports = { schedule, state };
  if (typeof document === 'undefined') return;
  const root = document.getElementById('capacity-queue');
  const permits = root.querySelector('[name=permits]');
  const tracks = root.querySelector('[data-cap-rows]');
  const readout = root.querySelector('[data-readout]');
  let plan = schedule(Number(permits.value));
  function paint(step) {
    const time = plan.points[step];
    tracks.replaceChildren();
    tracks.style.setProperty('--cursor', time / 3 + '%');
    for (const row of plan.rows) {
      const label = document.createElement('div');
      label.textContent = row.name + ' · ' + state(row,time) + '（' + row.sent + ' ms 发送，' + row.first + ' ms 收到首字，' + row.end + ' ms 结束）';
      const track = document.createElement('div');
      track.className = 'cap-track';
      track.setAttribute('aria-hidden','true');
      for (const [kind, width] of [['before',row.arrival],['queue',row.sent-row.arrival],['first',60],['stream',40]]) {
        const segment = document.createElement('span');
        segment.className = 'cap-' + kind;
        segment.style.width = width / 3 + '%';
        track.append(segment);
      }
      tracks.append(label, track);
    }
    const waiting = plan.rows.filter(r => r.arrival <= time && time < r.sent).length;
    const active = plan.rows.filter(r => r.sent <= time && time < r.end).length;
    const onTime = plan.rows.filter(r => time >= r.first && r.first-r.arrival <= 100).length;
    readout.textContent = '第 ' + time + ' ms，' + waiting + ' 条在客户端排队，' + active + ' 条已发出、未结束。从到达客户端算，已有 ' + onTime + ' 条在 100 ms 内看到首字。';
  }
  const reset = window.WikiSteps.mount(root, () => plan.points.length-1, paint);
  permits.addEventListener('change', () => { plan = schedule(Number(permits.value)); reset(); });
})();
