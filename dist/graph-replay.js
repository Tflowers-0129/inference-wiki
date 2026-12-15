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
  if (typeof module === 'object' && module.exports) module.exports = { plan };
  if (typeof document === 'undefined') return;
  const root = document.getElementById('graph-replay');
  const accepted = root.querySelector('[name=accepted]');
  const proposals = root.querySelector('[name=proposals]');
  const phasesRow = root.querySelector('[data-gr-phases]');
  const slots = root.querySelector('[data-gr-slots]');
  function cell(label) {
    const elem = document.createElement('span');
    elem.textContent = label;
    return elem;
  }
  phasesRow.append(...phases.map(cell));
  function paint(step) {
    const { corrected, rows, length, replay } = plan(+accepted.value, +proposals.value);
    const width = rows.length;
    const chosen = replay ? '命中四行图' : '没有两行档，走 eager';
    const positions = rows.map(r => r.pos).join(', ');
    const labels = [
      '启动期间用占位输入运行前向，准备缓冲和工作区。此时还没有请求 R。',
      '捕获一槽四行的前向操作和依赖，保留固定输入与输出地址。这里的槽位只在真实请求到达后才有意义。',
      'R 到来，起点和候选一共 ' + width + ' 行。' + chosen + '。' + (corrected ? '上轮 d3 被拒绝，槽 39 可以重写。' : '上轮 d3 被接受，槽 39 属于有效历史。'),
      (replay ? '将本轮值填入图绑定的输入缓冲。' : '按本轮两行准备输入。') + '写槽表现在只是计划，设备尚未为本轮写 KV。',
      (replay ? '回放同一张图。' : '逐个提交本轮前向算子。') + '起点和新候选的 KV 写进指定的物理槽。候选还要经过验证。',
      '本例在图外做词表投影和采样。起点已经确认，新候选还要由本轮验证决定去留。seq_lens 包含本轮参与前向的行，不能用它推断接受数。'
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
      if (kept && step >= 2) item.className = 'gr-kept';
      item.append(cell('位 ' + pos), cell('槽 ' + physicalSlot(pos)), cell(value));
      slots.append(item);
    }
    root.querySelector('[data-readout]').textContent = labels[step];
  }
  const reset = window.WikiSteps.mount(root, () => phases.length - 1, paint);
  accepted.addEventListener('change', reset);
  proposals.addEventListener('change', reset);
})();
