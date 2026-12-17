(function () {
  'use strict';
  const root = document.getElementById('kv-cache-lab');
  if (!root) return;
  const model = window.KVCacheModel;
  const one = selector => root.querySelector(selector);
  const out = name => one(`[data-out="${name}"]`);
  const field = name => one(`[name="${name}"]`);
  const settings = one('.kvl-settings');
  if (window.matchMedia('(max-width: 600px)').matches) settings.open = false;
  const stage = one('[data-stage]');
  const seek = one('[data-step-seek]');
  const names = Object.keys(model.presets.shared);
  const examples = root.querySelectorAll('[data-example]');
  let current, rank;
  const number = n => n.toLocaleString('en-US');
  const format = n => {
    if (n === null) return '—';
    let i = 0;
    while (n >= 1024 && i < 4) { n /= 1024; i++; }
    return `${Number(n.toFixed(2))} ${['B', 'KiB', 'MiB', 'GiB', 'TiB'][i]}`;
  };
  function element(tag, css, text) {
    const el = document.createElement(tag);
    if (css) el.className = css;
    if (text !== undefined) el.textContent = text;
    return el;
  }
  function choices(control, options, selected) {
    control.replaceChildren(...options.map(n => new Option(String(n), String(n))));
    control.value = options.includes(selected) ? selected : options[0];
  }
  function setTopology(tp, dcp, rank) {
    const key = field('model').value;
    choices(field('tp'), model.tpOptions(key), tp);
    const size = Number(field('tp').value);
    choices(field('dcp'), model.dcpOptions(key, size), dcp);
    choices(field('rank'), Array.from({length: size}, (_, i) => i), rank);
  }
  function config() {
    return Object.fromEntries(names.map(key => [key,
      key === 'model' ? field(key).value : Number(field(key).value)]));
  }
  function loadSettings(c) {
    current = c;
    rank = 0;
    names.forEach(name => { field(name).value = c[name]; });
    setTopology(c.tp, c.dcp, 0);
    field('prefix').max = c.length - 1;
    field('prefix').disabled = c.requests === 1;
    one('.kvl-error').hidden = true;
  }

  // Draw one bar segment per kind of data. A long prefix costs no extra DOM nodes.
  function segment(css, amount) {
    const el = element('i', 'kvl-' + css);
    el.style.flex = String(amount);
    return el;
  }
  function drawUsage(s, card) {
    const common = s.active > 0 ? s.hitPages * s.pageBytes : 0;
    const items = [
      ['common', '前缀', common], ['used', '私有', card.payload - common],
      ['pending', '待写', card.reserved], ['gap', '页尾空位', card.tail],
    ];
    const bar = one('.kvl-meter'), legend = out('legend');
    bar.replaceChildren();
    legend.replaceChildren();
    for (const [key, label, amount] of items) {
      if (!amount && (key === 'pending' || key === 'common')) continue;
      if (amount) bar.append(segment(key, amount));
      const entry = element('span');
      entry.append(element('i', 'kvl-' + key), label + ' ' + format(amount));
      entry.title = number(amount) + ' B';
      legend.append(entry);
    }
  }
  function pageNode(page, c, step, shared) {
    const tile = element('div', 'kvl-page');
    const live = page.refs > 0;
    const newPage = page.owner === 'X';
    tile.dataset.state = !live ? 'free' : newPage || page.append ? 'new' : shared ? 'common' : 'private';
    const top = element('div');
    top.append(element('b', '', `页 ${page.id}`), element('small', '', `引用 ${page.refs}`));
    const cells = element('div', 'kvl-cells');
    cells.setAttribute('aria-hidden', 'true');
    cells.style.setProperty('--cell', c.block <= 16 ? `${100 / c.block}%` : '100%');
    const pending = Number(page.append);
    const filled = page.filled - Number(page.append && step === 3);
    cells.append(segment(shared && !newPage ? 'common' : 'used', filled),
      segment('pending', pending), segment('', c.block - filled - pending));
    const mark = page.append ? step === 2 ? ' 待写' : ' 新写' : '';
    const caption = live ? `${page.filled}/${c.block}${mark}` : '可复用';
    tile.append(top, cells, element('small', '', caption));
    return tile;
  }
  function drawMap(s, rank, c, step) {
    const groups = s.groups;
    out('map').style.setProperty('--pages', Math.min(3, Math.max(...groups.map(g => g.count))));
    const rows = groups.map(g => {
      const row = element('div', 'kvl-row');
      const page = j => pageNode(s.pageAt(g, j, rank), c, step, g.shared);
      row.append(element('strong', '', g.owner), page(0));
      if (g.count > 3) {
        row.append(element('div', 'kvl-fold', `另 ${number(g.count - 2)} 页 · 各引用 ${g.refs}`));
      } else if (g.count === 3) row.append(page(1));
      if (g.count > 1) row.append(page(g.count - 1));
      return row;
    });
    out('map').replaceChildren(...rows);
  }
  function describe(s, c, card, step) {
    const newBlock = s.prompt % s.span === 0;
    const admitted = c.requests === 1 ? '只有 A 一条请求，改大并发数可以观察前缀共享。' :
      `其余 ${c.requests - 1} 条请求依次加入，各命中 ${s.hit} 个位置，还需算 ${s.prompt - s.hit} 行。`;
    const hitRule = c.requests === 1 ? '单条请求不计跨请求命中。' :
      `后续请求可复用的前缀长度取 min(${c.prefix}, ${s.prompt} − 1) 向下取 ${s.span} 的倍数，得到 ${s.hit} 行。`;
    const events = [
      `A 算完 ${s.prompt} 行，已采样出位置 ${s.prompt} 的 ID。它的 KV 要等下一轮前向才写入。`,
      admitted,
      `下一行在位置 ${s.prompt}。${newBlock ? '每条请求都要再拿一个页号。' : '尾页还有位置，沿用原页号。'}此时有效 KV 还没增加。`,
      `每条请求新写 1 行，再用自己的 Q 看 ${number(c.length)} 个位置。本卡每条可见 ${number(card.rows)} 行，共 ${c.requests} 条请求。`,
      `A 完成且相关操作已结束。${s.active && s.hit ? `前缀页还被 ${s.active} 条请求引用。` : 'A 独占的页都已归还。'}`,
      '原请求均已结束，也没有传输或计算占用。引用归零，页面可复用。旧前缀若仍登记，后来的请求还有机会命中。',
      `假设 X 取到了空闲的页 7。前缀不同，移除这页的旧登记后，X 写满 ${s.span} 个位置。`,
    ];
    out('event').textContent = events[step];
    const saved = s.saved ? `共享少占 ${format(s.saved)}。` : '';
    if (step === 3) {
      out('summary').textContent = `本卡去重后存 ${number(card.liveRows)} 行，按请求读 ${c.requests} × ${number(card.rows)} = ${number(c.requests * card.rows)} 行。${saved}`;
    } else {
      out('summary').textContent = step >= 5 ?
        `原请求占用已归零。${step === 6 ? 'X 重新占用一页。' : ''}服务启动时分给整个页池的显存仍然保留。` :
        `${hitRule}${saved}`;
    }
    const perHead = s.shape.latent ? '(512 + 64)' : `2 × ${s.shape.width}`;
    const data = `${s.shape.layers} 层 × ${s.heads} 份 × ${perHead} × ${c.bytes} B = ${number(s.localBytes)} B`;
    const read = step === 3 ? `本轮逻辑读量 ${c.requests} × ${card.rows} × ${s.localBytes} = ${number(card.read)} B。` : '';
    out('equation').textContent = `每个本地位置 ${data}。每卡一页 ${c.block} × ${number(s.localBytes)} = ${number(s.pageBytes)} B。${hitRule}当前占用 ${s.held} 页，共 ${number(s.capacity)} B，有效 ${number(card.payload)} B。${read}表中按二进制单位换算，最多保留两位小数。`;
  }
  function paint(step) {
    const c = current;
    const s = model.snapshot(c, step), card = s.cards[rank];
    stage.value = step;
    one('[data-first]').disabled = step === 0;
    seek.setAttribute('aria-valuetext', model.steps[step]);
    examples.forEach(button => button.setAttribute('aria-pressed',
      names.every(k => c[k] === model.presets[button.dataset.example][k])));
    const shape = s.shape;
    const record = shape.latent ? '每层一份 512 + 64 维记录' :
      `${shape.kv} 个 KV 头，头宽 ${shape.width}，每卡 ${s.heads} 个 KV 头`;
    one('.kvl-settings summary').textContent = `调整参数 · T=${number(c.length)} · 并发 ${c.requests} · TP${c.tp} / DCP${c.dcp}`;
    out('config').textContent = `${shape.layers} 层，${shape.q} 个 Q 头，${record}。每个 Token 共 ${format(s.tokenBytes)}（不计副本）。${c.dcp > 1 ? `每 ${s.span} 个位置共用一个页号，逐行轮换。` : ''}`;
    out('shard').textContent = c.dcp === 1 ? `全部位置 · ${c.tp} 卡合计占 ${format(s.total.capacity)}` :
      `位置除以 ${c.dcp} 余 ${card.index} · ${c.tp} 卡合计占 ${format(s.total.capacity)}`;
    for (const [name, value] of Object.entries({
      local: s.localBytes, capacity: s.capacity, payload: card.payload, read: card.read,
    })) {
      out(name).textContent = format(value);
      out(name).title = value === null ? '只有 Decode 步统计读量' : number(value) + ' B';
    }
    out('counts').textContent = `本卡占 ${number(s.held)} 页 · 已归还未复用 ${number(s.released)} 页`;
    drawUsage(s, card);
    drawMap(s, rank, c, step);
    describe(s, c, card, step);
    const rows = [...s.cards, s.total].map((r, i) => {
      const row = element('tr');
      if (i === rank) row.dataset.current = '';
      const total = i === c.tp;
      const cells = [total ? '合计' : i, format(total ? r.capacity : s.capacity), format(r.payload), format(r.read)];
      row.append(...cells.map(text => element('td', '', text)));
      return row;
    });
    out('table').replaceChildren(...rows);
  }
  function jump(step) {
    seek.value = step;
    seek.dispatchEvent(new Event('input'));
  }
  model.steps.forEach((label, i) => stage.add(new Option(`${i + 1} / ${model.steps.length}　${label}`, i)));
  loadSettings(model.presets.shared);
  window.WikiSteps.mount(root, () => model.steps.length - 1, paint);
  jump(3);
  one('[data-first]').addEventListener('click', () => jump(0));
  stage.addEventListener('change', () => jump(stage.value));
  examples.forEach(button => button.addEventListener('click', () => {
    loadSettings(model.presets[button.dataset.example]);
    jump(3);
  }));
  function edit(event) {
    const control = event.target;
    const error = one('.kvl-error');
    const length = field('length'), prefix = field('prefix');
    let message = '';
    if (!length.validity.valid) {
      message = '长度应为 2 至 131072 的整数。';
    } else {
      prefix.max = length.valueAsNumber - 1;
      if (control === length && event.type === 'change' && prefix.validity.rangeOverflow) prefix.value = prefix.max;
      if (!prefix.validity.valid) message = `相同前缀应为 0 至 ${prefix.max} 的整数。`;
    }
    error.hidden = !message;
    error.textContent = message ? message + '下方仍显示上次有效的推算。' : '';
    if (message) return;
    const c = config();
    prefix.disabled = c.requests === 1;
    setTopology(c.tp, c.dcp, Number(field('rank').value));
    current = config();
    rank = Number(field('rank').value);
    jump(seek.value);
  }
  root.querySelectorAll('[name]').forEach(control => {
    control.addEventListener('change', edit);
    if (control.type === 'number') control.addEventListener('input', edit);
  });
  one('[data-kvl-body]').hidden = false;
})();
