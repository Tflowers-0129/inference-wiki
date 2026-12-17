(function () {
  'use strict';
  function element(tag, text, className) {
    const node = document.createElement(tag);
    node.textContent = text;
    if (className) node.className = className;
    return node;
  }

  function prefixScenario(root, field) {
    const plan = window.PoolTimeline.timeline({
      backend: field('backend'), layerwise: field('mode') === 'layer',
      warm: field('round') === 'warm', slow: field('speed') === 'slow', delayed: field('queue') === 'late'
    });
    const { p, d, warm, layerwise, api } = plan;
    root.querySelector('[name="queue"]').closest('label').hidden = !(layerwise && warm);
    root.querySelector('[data-plan-label]').textContent =
      api.name + ' · ' + (layerwise ? '逐层' : '整块') + ' · ' + (warm ? '池 → ' + p : p + ' → 池') +
      ' 64 KiB，' + p + ' → ' + d + ' 128 KiB';
    const names = { host: '控制', compute: p + ' 计算', store: warm ? '池 → ' + p : p + ' → 池', pd: p + ' → ' + d, decode: d + ' 计算' };
    const conclusion = root.querySelector('[data-pool-conclusion]');
    let note;
    if (warm) {
      const wait = plan.secondStart - (plan.firstReady + 2);
      note = layerwise ? '第 1 层读取与第 0 层计算重叠 ' + plan.hidden + ' 格，接下来还等 ' + wait + ' 格。'
        : '本次请求等了 ' + (plan.firstReady - 2) + ' 格才开始算第 0 层。两层的读取都在计算之前。';
    } else {
      note = (layerwise ? '向池中写入第 0 层 KV 与计算第 1 层重叠 ' + plan.hidden + ' 格。' : '整块在两层算完后交给发送线程。') +
        (plan.earlyTail ? '末层在时刻 5 提交，' + (field('speed') === 'slow' ? '排队到 7 才能写。' : '写入与末层剩余计算重叠 1 格。') : '') +
        '池中对象在时刻 ' + plan.published + ' 可读。';
    }
    conclusion.textContent = note + d + ' 在时刻 ' + plan.received + ' 收齐两页。';
    return { plan, names, snapshot: window.PoolTimeline.at, showStatus, finish };
    function showStatus(status, state) {
      status.replaceChildren(
        element('span', '池副本' + (state.readable ? '可读' : '尚未发布')),
        element('span', (plan.warm ? '已读回 ' : '已写入 ') + state.storeKiB + ' KiB'),
        element('span', plan.d + ' 已收 ' + state.pdKiB + ' KiB')
      );
    }
    function finish(readout) {
      readout.textContent = plan.warm ? '前缀读回与 PD 交接都已完成。' : '本轮交接和前缀发布都已完成，之后到达的 R2 可以查询这份副本。';
      if (plan.layerwise && plan.warm) readout.append(element('code', '本轮读取后解除保护 · ' + plan.api.close));
    }
  }

  function handoffScenario(root, field) {
    const plan = window.PoolTimeline.handoffTimeline({
      layerwise: field('mode') === 'layer', tokens: Number(field('tokens')), lag: field('lag') === 'late',
      local: field('local') === 'hit', background: field('receive') === 'background'
    });
    const names = { p: 'P 两片', store: 'P → 池', control: '代理', A: '池 → A', B: '池 → B', other: 'D 其他', d: 'D 本次' };
    for (const fieldName of ['lag', 'receive']) {
      root.querySelector('[name="' + fieldName + '"]').disabled = !plan.missing;
    }
    root.querySelector('[data-plan-label]').textContent =
      '每个分片 · P 写 ' + plan.saved + ' B，D 读 ' + plan.fetched + ' B，' +
      plan.description + '。重算最后一个输入位置之前，还需补 ' + plan.missing + ' 个位置。';
    root.querySelector('[data-pool-conclusion]').textContent =
      'P 在时刻 ' + plan.published + ' 完成发布。' + (plan.missing
        ? 'A 在 ' + plan.readyA + ' 收齐，B 在 ' + plan.readyB + ' 收齐。'
        : 'D 处理交接信息即可，两片都不用从池读取，接收轨道留空。') +
      '本次请求从 ' + plan.readyB + ' 开始重算位置 ' + (plan.tokens - 1) + '。';
    return { plan, names, snapshot: window.PoolTimeline.handoffAt, showStatus, finish };
    function showStatus(status, state) {
      status.replaceChildren(
        element('span', state.published ? 'P 已全部发布' : 'P 尚未全部发布'),
        element('span', 'D 就绪 ' + state.ranks + ' / 2'),
        element('span', 'D 从池合计已收 ' + state.received + ' B')
      );
    }
    function finish(readout) {
      readout.textContent = plan.missing
        ? '两片已补齐本次所需的历史，最后一个输入位置已重算。读取完成不会删除尾块。'
        : '本地 128 个位置已足够。D 没有发起 GET，已经用原输入重算位置 128。';
    }
  }

  function drawTracks(chart, {plan, names}) {
    const {end} = plan;
    chart.replaceChildren();
    chart.style.setProperty('--span', end);
    for (const [lane, name] of Object.entries(names)) {
      const track = element('div', '', 'pc-track');
      for (const event of plan.events.filter(item => item.lane === lane)) {
        const bar = element('span', event.label, 'pc-bar pc-' + event.kind);
        bar.style.gridColumn = (event.start + 1) + ' / ' + (event.end + 1);
        if (event.end === event.start + 1 && event.label.length > 1) bar.classList.add('pc-tight');
        bar.dataset.start = event.start;
        bar.dataset.end = event.end;
        bar.setAttribute('aria-label', name + '，' + event.label + '，从时刻 ' + event.start + ' 到时刻 ' + event.end + '');
        track.append(bar);
      }
      chart.append(element('div', name, 'pc-label'), track);
    }
    const axis = element('div', '', 'pc-axis');
    for (let tick = 0; tick <= end; tick++) {
      const label = element('span', tick);
      if (end % 2 && tick === end - 1) label.className = 'pc-penultimate';
      label.style.left = (100 * tick / end) + '%';
      axis.append(label);
    }
    chart.append(element('div', '时刻', 'pc-label'), axis);
  }

  function mount(root, scenario) {
    const chart = root.querySelector('[data-pool-chart]');
    const status = root.querySelector('[data-pool-state]');
    const readout = root.querySelector('[data-readout]');
    const field = name => root.querySelector('[name="' + name + '"]').value;
    let scene;
    function configure() {
      scene = scenario(root, field);
      drawTracks(chart, scene);
    }
    function paint(tick) {
      const {plan, snapshot, showStatus, finish} = scene;
      const state = snapshot(plan, tick);
      chart.style.setProperty('--now', (tick / plan.end * 100) + '%');
      for (const bar of chart.querySelectorAll('.pc-bar')) {
        bar.classList.toggle('pc-future', tick < Number(bar.dataset.start));
        bar.classList.toggle('pc-active', Number(bar.dataset.start) <= tick && tick < Number(bar.dataset.end));
      }
      root.querySelector('[data-time-position]').textContent = '时刻 ' + tick + ' / ' + plan.end;
      showStatus(status, state);
      readout.replaceChildren();
      for (const event of state.active) {
        const detail = element('div', event.note);
        detail.append(element('code', event.call));
        readout.append(detail);
      }
      if (tick === plan.end) finish(readout);
    }
    configure();
    const reset = window.WikiSteps.mount(root, () => scene.plan.end, paint);
    for (const select of root.querySelectorAll('select')) {
      select.addEventListener('change', () => { configure(); reset(); });
    }
  }

  mount(document.getElementById('pool-timeline'), prefixScenario);
  mount(document.getElementById('pool-handoff-clock'), handoffScenario);
})();
