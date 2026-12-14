(function () {
  'use strict';
  const $ = id => document.getElementById(id);
  const kind = $('offloadKind');
  if (!kind || !window.OffloadModel) return;
  const pageState = $('offloadPageState');
  let phase = 0;
  const phases = Array.from(document.querySelectorAll('[data-offload-phase]'));
  function render() {
    const hi = kind.value === 'hisparse';
    const pageReused = hi && pageState.value === 'reused';
    $('offloadPageControl').hidden = !hi;
    const plan = OffloadModel.example(kind.value, pageReused);
    $('offloadSetup').textContent = hi
      ? '历史位置 0…22。两种工况从同一轮开始，均已写回第 0 页，保留第 4、5 页，Hot 起初只缓存位置 6。切换第 0 页的状态，看同一组 TopK 会从哪里读。'
      : '工作集第 0…5 行原有 [2,5,9,11,18,21]，第 0 行最久未用。本轮选择 [5,9,13,20]；请求未变，所有旧内容均属于稳定前缀。';
    phases.forEach(button => button.setAttribute('aria-pressed', String(Number(button.dataset.offloadPhase) === phase)));
    const resident = plan.rows.filter(r => r.source === 'resident').length;
    const hot = plan.rows.filter(r => r.source === 'hot').length;
    $('offloadCounts').innerHTML = `<span>选中 <b>${plan.topk.length}</b> 行</span><span>驻留页命中 <b>${phase ? resident : '—'}</b></span><span>${hi ? 'Hot' : '设备工作集'} <b>${phase ? hot : '—'}</b></span><span>需从 Host 搬回 <b>${phase ? plan.misses.length : '—'}</b></span>`;
    const labels = { resident: '驻留页 Resident', hot: hi ? 'Hot 缓存' : '命中设备工作集', host: hi ? 'Host Source' : '需从 Host 搬回' };
    $('offloadRows').innerHTML = plan.rows.map(row => `<tr class="${phase ? row.source : ''}"><td>${row.token}</td><td>${phase ? labels[row.source] : '尚未查找'}</td><td>${phase && row.source === 'host' ? row.hostSlot : '—'}</td><td>${phase === 2 || (phase === 1 && row.source !== 'host') ? row.slot : '—'}</td></tr>`).join('');
    const hiLookup = pageReused
      ? '物理块 7 已复用，位置 1、2 失去驻留，Hot 里也没有。连同 10、14，共有四行要从 Host 搬回。位置 17、20、21 仍读驻留页。'
      : '物理块 7 已解除分配引用，但内容仍在。位置 1、2 继续读驻留页，只有 10、14 从 Host 搬到 Hot。';
    $('offloadExplanation').textContent = phase === 0
      ? 'Indexer 只选出了请求中的历史位置。下一步还要查：它们是否已在设备上，若没有，应从 Host 哪里搬回。'
      : phase === 1
        ? (hi ? hiLookup : '5、9 命中工作集第 1、2 行，保留这两行；13、20 替换最旧的第 0、3 行。位置 13 对应的 Host 行号是 block_table[3]×4+1=21，和设备目标位置不同。')
        : `搬运完成后，Attention 按原 TopK 顺序读取设备位置 [${plan.rows.map(r => r.slot).join(', ')}]。${hi ? '地址查找同时处理 Resident 和 Hot；本层必须等缺少的数据搬完。' : '仅搬入位置 13、20；工作集变为 [' + plan.slots.join(', ') + ']。'}`;
  }
  kind.addEventListener('change', () => { phase = 0; render(); });
  pageState.addEventListener('change', render);
  phases.forEach(button => button.addEventListener('click', () => { phase = Number(button.dataset.offloadPhase); render(); }));
  render();
})();
