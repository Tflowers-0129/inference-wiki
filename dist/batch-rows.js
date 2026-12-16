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
  window.WikiRows.mount('batch-rows', 6, (step, get, field, card) => {
    const prompt = +field('length');
    const { rows, offsets } = batch(field('order'), prompt);
    const list = key => '[' + rows.map(row => row[key]).join(', ') + ']';
    get('order').textContent = 'idx_mapping = ' + list('state');
    get('batch').replaceChildren(...rows.map(r => {
      const lines = ['状态槽 ' + r.state, '已有 ' + r.prior];
      if (step >= 1) lines.push('行 ' + (r.start === r.end-1 ? r.start : r.start + '～' + (r.end-1)), '末位 ' + (r.length-1));
      if (step >= 2) lines.push('末写槽 ' + r.last);
      if (step >= 3) lines.push('取行 ' + r.logits);
      if (step >= 4) lines.push('输出 ' + r.sampled + ' 个');
      if (step === 5) lines.push('下轮读 ' + r.next, '取自' + r.source);
      return card('请求 ' + r.name, lines, step < 4 ? 'row-input' : r.sampled ? 'row-ready' : 'row-wait');
    }));
    get('arrays').textContent = ['批内请求顺序 ' + rows.map(r => r.name).join(' → '),
      'query_start_loc = [' + offsets.join(', ') + ']',
      'seq_lens = ' + list('length'), 'logits_indices = ' + list('logits'),
      'num_sampled = ' + list('sampled') + '，num_rejected = ' + list('rejected'),
      '计算进度增量 ' + list('delta')][step];
    get('readout').textContent = [
      '跟住 A。它排在第 ' + field('order').indexOf('A') + ' 行，但始终从状态槽 6 取出自己的进度和页表。',
      '每条请求的起点加上本轮长度，就得到下一条的起点。C 占 [2,2050)，第 2049 行是 c6143。',
      '每页 128 个位置。A 写物理页 81 的第 31 格，B 写页 93 的第 63 格。C 的 16 页用物理页 110～125。',
      '取各段右边界减 1 对应的隐藏状态去算词表分数。换序只改变这些行各属于谁。',
      prompt === 8192 ? 'C 已经算出 6144 个位置，还没到输入末尾。采样数和拒绝数都置零，C 的 2048 行计算全部有效。' :
        'C 的 6144 个输入都算完了。它也能提交一个新输出，三个请求各得到一个 ID。',
      '两种长度下 C 都从位置 6144 继续。一种从原输入读取，另一种从最后一次采样读取。它们的 ID 可以不同。'
    ][step];
    get('function').textContent = '源码入口 · ' + ['prepare_inputs', 'prepare_pos_seq_lens', 'compute_slot_mappings',
      'logits_indices → LM Head', '_get_num_sampled_and_rejected_kernel', 'postprocess_sampled → post_update'][step];
  });
})();
