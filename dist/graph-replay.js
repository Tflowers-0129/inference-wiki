(function () {
  'use strict';
  const phases = ['预热', '捕获', '选图', '填输入', '执行', '验证'];
  const blocks = [7, 2, 9, 10];
  const physicalSlot = pos => blocks[Math.floor(pos / 4)] * 4 + pos % 4;
  function plan(accepted, proposals) {
    const corrected = accepted === 2;
    const first = corrected ? 11 : 12;
    const tokens = [corrected ? 'x' : 'b'];
    for (let i = 1; i <= proposals; i++) tokens.push((corrected ? 'e' : 'f') + i);
    const rows = tokens.map((token, i) => {
      const pos = first + i;
      return { token, pos, slot: physicalSlot(pos) };
    });
    return { corrected, rows, length: first + rows.length, replay: rows.length === 4 };
  }
  // One ordinary speculative chain, with no early stop and no output truncation.
  function verify(input, acceptedNow) {
    const candidates = input.rows.length - 1;
    if (!Number.isInteger(acceptedNow) || acceptedNow < 0 || acceptedNow > candidates) {
      throw new RangeError('Invalid accepted prefix');
    }
    const kept = input.rows.slice(0, 1 + acceptedNow);
    const rejected = input.rows.slice(1 + acceptedNow);
    const nextPosition = input.length - rejected.length;
    const extra = rejected.length ? 'y' : 'z';
    const emitted = [...kept.slice(1).map(r => r.token), extra];
    return {kept, rejected, nextPosition, extra, emitted};
  }
  if (typeof module === 'object' && module.exports) module.exports = { plan, verify };
  if (typeof document === 'undefined') return;
  const root = document.getElementById('graph-replay');
  const accepted = root.querySelector('[name=accepted]');
  const proposals = root.querySelector('[name=proposals]');
  const acceptedNow = root.querySelector('[name=acceptedNow]');
  const phasesRow = root.querySelector('[data-gr-phases]');
  const slots = root.querySelector('[data-gr-slots]');
  function cell(label) {
    const elem = document.createElement('span');
    elem.textContent = label;
    return elem;
  }
  phasesRow.append(...phases.map(cell));
  function paint(step) {
    const input = plan(+accepted.value, +proposals.value);
    const { corrected, rows, length, replay } = input;
    const verified = step === phases.length - 1;
    acceptedNow.parentElement.hidden = !verified;
    const result = verify(input, Number(acceptedNow.value));
    const width = rows.length;
    const chosen = replay ? '命中四行图' : '没有两行档，走 eager';
    const positions = rows.map(r => r.pos).join(', ');
    const labels = [
      '启动期间用占位输入运行前向，准备缓冲和工作区。此时还没有请求 R。',
      '捕获一槽四行的前向操作和依赖，保留固定输入与输出地址。这里的槽位只在真实请求到达后才有意义。',
      'R 到来，起点和候选一共 ' + width + ' 行。' + chosen + '。' + (corrected ? '上轮 d3 被拒绝，槽 39 可以重写。' : '上轮 d3 被接受，槽 39 属于有效历史。'),
      (replay ? '将本轮值填入图绑定的输入缓冲。' : '按本轮两行准备输入。') + '写槽表现在只是计划，设备尚未为本轮写 KV。',
      (replay ? '回放同一张图。' : '逐个提交本轮前向算子。') + '起点和新候选的 KV 写进指定的物理槽。候选还要经过验证。',
      '图外投影和采样。本轮新增输出 [' + result.emitted.join(', ') + ']。起点 ' + rows[0].token +
      ' 上轮已确认，这次只补算它的 KV。本轮写了 ' + width + ' 行，保留 ' + result.kept.length +
      ' 行，有效 KV 长度为 ' + length + ' − ' + result.rejected.length + ' = ' + result.nextPosition +
      '。' + (result.rejected.length ? '校正 Token ' : '额外的 bonus Token ') + result.extra + '@' +
      result.nextPosition + ' 要到下一次前向才有自己的 KV。'
    ];
    [...phasesRow.children].forEach((node, i) => node.classList.toggle('gr-highlight', i === step));
    const text = step < 2 ? '启动档位 · 请求槽 1，Query 宽度 4'
      : '本轮 ' + chosen + ' · q_len=' + width + '，query_start_loc=[0, ' + width + ']';
    root.querySelector('[data-gr-plan]').textContent = text + (step < 3 ? '' : '，positions=[' + positions + ']，seq_lens=[' + length + ']');
    slots.replaceChildren();
    for (let pos = 11; pos <= 15; pos++) {
      const item = document.createElement('div');
      const row = rows.find(r => r.pos === pos);
      const kept = pos === 11 && !corrected;
      let value = '—';
      if (step >= 2 && kept) value = '留 d3';
      if (step === 2 && corrected && pos === 11) value = '已失效';
      if (step >= 3 && row) {
        value = (step === 3 ? '拟写 ' : '已写 ') + row.token;
        item.className = step === 3 ? 'gr-pending' : 'gr-written';
      }
      if (verified && row) {
        const stale = result.rejected.includes(row);
        value = (stale ? '弃 ' : '留 ') + row.token;
        item.className = stale ? 'gr-rejected' : 'gr-kept';
      }
      if (kept && step >= 2) item.className = 'gr-kept';
      item.append(cell('位 ' + pos), cell('槽 ' + physicalSlot(pos)), cell(value));
      slots.append(item);
    }
    root.querySelector('[data-readout]').textContent = labels[step];
  }
  function choices() {
    const n = +proposals.value;
    acceptedNow.replaceChildren(...Array.from({length:n + 1}, (_,i) =>
      new Option(i + ' 个' + (i === n ? '，全接受' : ''), String(i))));
    acceptedNow.value = '1';
  }
  choices();
  const reset = window.WikiSteps.mount(root, () => phases.length - 1, paint);
  accepted.addEventListener('change', reset);
  proposals.addEventListener('change', () => { choices(); reset(); });
  acceptedNow.addEventListener('change', () => paint(phases.length - 1));
})();
