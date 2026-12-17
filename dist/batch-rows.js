(function () {
  'use strict';
  // The physical page list covers the touched logical pages, not all history.
  const inputs = {
    A: { state: 6, prior: 4127, count: 1, prompt: 4096, pages: [81] },
    B: { state: 2, prior: 8255, count: 1, prompt: 8192, pages: [93] },
    C: { state: 9, prior: 4096, count: 2048, pages: Array.from({length:16}, (_, i) => 110 + i) }
  };
  function batch(order, prompt) {
    const offsets = [0];
    const rows = [...order].map(name => {
      const r = inputs[name];
      const start = offsets[offsets.length - 1];
      const end = start + r.count;
      offsets.push(end);
      const length = r.prior + r.count;
      const partial = length < (r.prompt ?? prompt);
      const slot = pos => r.pages[Math.floor(pos / 128) - Math.floor(r.prior / 128)] * 128 + pos % 128;
      return { name, start, end, state:r.state, prior:r.prior, length, first:slot(r.prior), last:slot(length-1),
        logits:end-1, sampled:partial ? 0 : 1, rejected:0, delta:r.count,
        next:name.toLowerCase()+length, source:partial ? '原输入' : '采样 ID' };
    });
    return { rows, offsets };
  }
  if (typeof module === 'object' && module.exports) module.exports = { batch };
  if (typeof document === 'undefined') return;
  window.WikiRows.mount('batch-rows', 6, (step, get, field) => {
    const prompt = +field('length');
    const { rows, offsets } = batch(field('order'), prompt);
    const list = key => '[' + rows.map(row => row[key]).join(', ') + ']';
    get('order').textContent = 'idx_mapping = ' + list('state');
    const table = get('batch');
    table.replaceChildren();
    function fieldRow(label, value, heading = false) {
      const tr = table.insertRow();
      const name = document.createElement('th');
      name.textContent = label;
      name.scope = heading ? 'col' : 'row';
      tr.append(name);
      for (const r of rows) {
        const cell = document.createElement(heading ? 'th' : 'td');
        if (heading) {
          cell.scope = 'col';
          cell.className = step < 4 ? 'row-input' : r.sampled ? 'row-ready' : 'row-wait';
        }
        cell.textContent = value(r);
        tr.append(cell);
      }
    }
    fieldRow('本轮顺序', r => '请求 ' + r.name, true);
    fieldRow('状态数组下标', r => r.state);
    fieldRow('此前已算的 Token 数', r => r.prior);
    if (step >= 1) {
      fieldRow('批内行号', r => r.end === r.start + 1 ? r.start : r.start + '～' + (r.end - 1));
      fieldRow('最后一个 Token 的位置', r => r.length - 1);
    }
    if (step >= 2) {
      fieldRow('第一行的 slot', r => r.first);
      fieldRow('最后一行的 slot', r => r.last);
    }
    if (step >= 3) fieldRow('用于计算 logits 的行号', r => r.logits);
    if (step >= 4) fieldRow('有效输出数', r => r.sampled);
    if (step === 5) {
      fieldRow('下一轮输入', r => r.next);
      fieldRow('输入来源', r => r.source);
    }
    get('arrays').textContent = ['批内请求顺序 ' + rows.map(r => r.name).join(' → '),
      'query_start_loc = [' + offsets.join(', ') + ']',
      'seq_lens = ' + list('length'), 'logits_indices = ' + list('logits'),
      'num_sampled = ' + list('sampled') + '，num_rejected = ' + list('rejected'),
      '每条请求本轮计算的位置数 ' + list('delta')][step];
    get('readout').textContent = [
      '看 A。它在本批输入的第 ' + field('order').indexOf('A') + ' 行，。引擎查请求状态数组时，仍用下标 6 找到 A 的进度和页表。',
      '每条请求的起点加上本轮长度，就得到下一条的起点。C 从第 2 行开始，一直到第 2049 行，最后一个输入是 c6143。',
      '每页 128 个位置。A 写到物理页 81，页内偏移是 31，所以 slot = 81 × 128 + 31 = 10399。B 写到页 93，偏移是 63。C 用物理页 110～125。',
      '每段的结束下标减 1，就是这一段的最后一行。用这一行的隐藏状态算词表分数。交换 A、B 后，第 0 行和第 1 行分别属于谁？',
      prompt === 8192 ? 'C 已经算出 6144 个位置，还没到输入末尾。采样数和拒绝数都置零，C 的 2048 行计算全部有效。' :
        'C 的 6144 个输入都算完了。它也能提交一个新输出，三个请求各得到一个 ID。',
      prompt === 8192 ? 'C 还有 2048 个输入没读完。下一轮的 c6144 直接取自原输入。' :
        'C 已读完全部输入。下一轮的 c6144 是模型刚采样得到的 Token。两种情况下位置都是 6144，ID 可以不同。'
    ][step];
    get('function').textContent = '源码入口 · ' + ['prepare_inputs', 'prepare_pos_seq_lens', 'compute_slot_mappings',
      'logits_indices → LM Head', '_get_num_sampled_and_rejected_kernel', 'postprocess_sampled → post_update'][step];
  });
})();
