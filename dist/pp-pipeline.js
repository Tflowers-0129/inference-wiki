(function () {
  'use strict';

  // B, when present, has no dependency on A. One forward per batch is tracked.
  function plan(batches, duration) {
    if (![1, 2].includes(batches) || ![1, 2].includes(duration)) {
      throw new RangeError('Expected one or two batches and stage-two slots.');
    }
    const jobs = [];
    let stageTwoFree = 2;
    for (let index = 0; index < batches; index += 1) {
      const name = index === 0 ? 'A' : 'B';
      const first = index + 1;
      const start = Math.max(first + 1, stageTwoFree);
      const end = start + duration - 1;
      jobs.push({ name, first, start, end });
      stageTwoFree = end + 1;
    }
    const length = jobs[jobs.length - 1].end;
    const slots = [];
    for (let slot = 1; slot <= length; slot += 1) {
      const first = jobs.find(job => job.first === slot);
      const second = jobs.find(job => job.start <= slot && slot <= job.end);
      const waiting = jobs.find(job => job.first < slot && slot < job.start);
      slots.push({
        first: first ? first.name : null,
        second: second ? second.name : null,
        part: second ? slot - second.start + 1 : 0,
        waiting: waiting ? waiting.name : null,
        aReady: slot >= jobs[0].end
      });
    }
    return { jobs, slots, duration, busy: batches * (1 + duration) };
  }

  function attach(root) {
    const select = key => root.querySelector('[data-pp-' + key + ']');
    const batches = select('batches');
    const duration = select('duration');
    const grid = select('grid');
    const prev = select('prev');
    const play = select('play');
    const next = select('next');
    let simulation;
    let index = 0;
    let timer = null;

    function stop() {
      clearInterval(timer);
      timer = null;
      play.textContent = '播放';
    }
    function drawGrid() {
      const head = grid.createTHead().insertRow();
      const body = grid.createTBody();
      function heading(row, scope, label) {
        const cell = document.createElement('th');
        cell.scope = scope;
        cell.textContent = label;
        row.append(cell);
      }
      heading(head, 'col', '教学格');
      simulation.slots.forEach((_, position) => heading(head, 'col', String(position + 1)));
      const lanes = [
        ['第一段', slot => [slot.first || '排空', slot.first]],
        ['第二段', slot => {
          if (!slot.second) return ['等输入', null];
          const part = simulation.duration === 1 ? '' : ' ' + slot.part + '/2';
          return [slot.second + part, slot.second];
        }],
        ['段间等候', slot => [slot.waiting ? slot.waiting + ' 等' : '—', slot.waiting ? 'wait' : null]]
      ];
      for (const [label, describe] of lanes) {
        const row = body.insertRow();
        heading(row, 'row', label);
        for (const slot of simulation.slots) {
          const [value, kind] = describe(slot);
          const cell = row.insertCell();
          cell.textContent = value;
          if (kind) cell.dataset.kind = kind;
        }
      }
    }
    function show() {
      const slot = simulation.slots[index];
      const now = index + 1;
      const count = simulation.slots.length;
      for (const row of grid.rows) {
        Array.from(row.cells).forEach((cell, col) => {
          cell.classList.toggle('pp-current', col === now);
        });
      }
      const first = slot.first ? '第一段运行 ' + slot.first : '第一段在本轮排空，已无独立小批可发';
      let second = '第二段等待 A 的中间张量';
      if (slot.second) {
        second = '第二段由 ' + slot.second + ' 占用';
        if (simulation.duration > 1) second += '（第 ' + slot.part + '/2 格）';
      }
      const waiting = slot.waiting ? '。' + slot.waiting + ' 的张量已就绪，须等第二段空出' : '';
      select('state').textContent = '第 ' + now + ' 格，' + first + '，' + second + waiting + '。';
      const aEnd = simulation.jobs[0].end;
      select('token').textContent = slot.aReady
        ? '第 ' + aEnd + ' 格末，A 的 Token 41 已可回传。若回传和状态更新不占时间，位置 7 最早能从第 ' + (aEnd + 1) + ' 格重新进入第一段。实际还要看接收队列、完成事件和调度结果。'
        : '到本格末，A 的位置 6 尚未走完第二段。第一段还拿不到位置 7 所需的 Token 41。';
      select('position').textContent = '第 ' + now + ' / ' + count + ' 格';
      prev.disabled = index === 0;
      next.disabled = index === count - 1;
      if (next.disabled) stop();
      if (!timer) play.textContent = next.disabled ? '重播' : '播放';
    }
    function reset() {
      stop();
      index = 0;
      simulation = plan(Number(batches.value), Number(duration.value));
      grid.replaceChildren();
      drawGrid();
      const length = simulation.slots.length;
      select('summary').textContent = '这一设置下，本轮 ' + length + ' 格排空。两段合计 ' +
        (2 * length) + ' 个可用格，其中 ' + simulation.busy + ' 格有计算。';
      show();
    }
    prev.addEventListener('click', () => { stop(); index -= 1; show(); });
    next.addEventListener('click', () => { stop(); index += 1; show(); });
    play.addEventListener('click', () => {
      if (timer) { stop(); return; }
      if (index === simulation.slots.length - 1) { index = 0; show(); }
      play.textContent = '暂停';
      timer = setInterval(() => { index += 1; show(); }, 1550);
    });
    batches.addEventListener('change', reset);
    duration.addEventListener('change', reset);
    document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
    reset();
    select('interactive').hidden = false;
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = { plan };
  if (typeof document !== 'undefined') {
    const root = document.getElementById('pp-pipeline');
    if (root) attach(root);
  }
}());
