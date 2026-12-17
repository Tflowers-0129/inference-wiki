(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const kind = $('offloadKind');
  if (!kind || !window.OffloadModel) return;
  const pageState = $('offloadPageState');
  const round = $('offloadRound');
  const slotList = slots => '[' + slots.map(value => value === null ? '空' : value).join(', ') + ']';
  let phase = 0;
  const phases = Array.from(document.querySelectorAll('[data-offload-phase]'));
  function render() {
    const hi = kind.value === 'hisparse';
    const pageReused = hi && pageState.value === 'reused';
    $('offloadPageControl').hidden = !hi;
    $('offloadRoundControl').hidden = hi;
    const plan = OffloadModel.example(kind.value, pageReused, round.value);
    $('offloadSetup').textContent = hi
      ? '历史位置 0…22。两种情况都从同一轮开始，均已写回第 0 页，保留第 4、5 页，Hot 起初只缓存位置 6。切换第 0 页的状态，看同一组 TopK 会从哪里读。'
      : round.value === 'first'
        ? '工作集第 0…5 行原有 [2,5,9,11,18,21]，行号从 0 开始，源码把工作集中的存储位置称为 slot。第 0 行最久未用。本轮选择 [5,9,13,20]，请求未变，所有旧内容均属于稳定前缀。'
        : '从上轮复制完成后的 [13,5,9,20,18,21] 出发，仍选 [5,9,13,20]。' +
          (round.value === 'verify' ? '总长 23，末尾 3 个位置一起验证，从 20 起可能被改写。' : '总长 23，本次只算位置 22，前面的 22 个位置不变。');
    phases.forEach(button => button.setAttribute('aria-pressed', String(Number(button.dataset.offloadPhase) === phase)));
    const resident = plan.rows.filter(r => r.source === 'resident').length;
    const hot = plan.rows.filter(r => r.source === 'hot').length;
    const fromHost = phase === 2 ? '已从 Host 搬回' : '需从 Host 搬回';
    const counts = hi
      ? [['驻留页命中', resident], ['Hot 命中', hot], [fromHost, plan.misses.length]]
      : [['工作集命中', hot], [fromHost, plan.misses.length], ['主 KV 载荷 (B)', plan.misses.length * (512 + 64) * 2]];
    $('offloadCounts').innerHTML = `<span>选中行数<b>${plan.topk.length}</b></span>` +
      counts.map(([label, n]) => `<span>${label}<b>${phase ? n : '—'}</b></span>`).join('');
    const labels = { resident: '驻留页 Resident', hot: hi ? 'Hot 缓存' : '命中设备工作集', host: fromHost };
    $('offloadRows').innerHTML = plan.rows.map(row => `<tr class="${phase ? row.source : ''}"><td>${row.token}</td><td>${phase ? labels[row.source] : '尚未查找'}</td><td>${phase && row.source === 'host' ? row.hostSlot : '—'}</td><td>${phase === 2 || (phase === 1 && row.source !== 'host') ? row.slot : '—'}</td></tr>`).join('');
    const hiLookup = pageReused
      ? '物理块 7 已复用，位置 1、2 失去驻留，Hot 里也没有。连同 10、14，共有四行要从 Host 搬回。位置 17、20、21 仍读驻留页。'
      : '物理块 7 已解除分配引用，但内容仍在。位置 1、2 继续读驻留页，只有 10、14 从 Host 搬到 Hot。';
    const lruLookup = hi ? '' : round.value === 'first'
      ? '5、9 命中工作集第 1、2 行，先保护它们。位置 13、20 的 KV 将写入第 0、3 行。位置 13 的 Host 行号是 block_table[3]×4+1=21。要等复制完成，才能读取刚写入的两行。'
      : round.value === 'verify'
        ? '清掉旧 20、21 的映射后，工作集为 ' + slotList(plan.beforeFill) + '。按上轮留下的顺序先选中第 4 行，准备从 Host 第 24 行重新取回位置 20 的 KV。'
        : '四个历史位置都在稳定前缀内。位置 13、20 的 KV 可以直接从工作集第 0、3 行读取。';
    const filled = hi ? '本层必须等缺少的数据搬完。' : '本轮从 Host 搬回 ' + plan.misses.length + ' 行。工作集变为 ' + slotList(plan.slots) + '。';
    $('offloadExplanation').textContent = phase === 0
      ? 'Indexer 只选出了请求中的历史位置。下一步还要查：它们是否已在设备上，若没有，应从 Host 哪里搬回。'
      : phase === 1
        ? (hi ? hiLookup : lruLookup)
        : `${filled}Attention 按原 TopK 顺序读取设备位置 [${plan.rows.map(r => r.slot).join(', ')}]。`;
  }
  kind.addEventListener('change', () => { phase = 0; render(); });
  pageState.addEventListener('change', render);
  round.addEventListener('change', render);
  phases.forEach(button => button.addEventListener('click', () => { phase = Number(button.dataset.offloadPhase); render(); }));
  render();
})();
