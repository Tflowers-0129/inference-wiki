(function () {
  'use strict';

  const player = document.getElementById('kv-decode-player');
  const { MAX_STEP, stateAt, byteView } = window.KVDecodeModel;
  const delay = 2200;
  const steps = [
    ['前八个位置已占满两页', 'a8 是本轮输入。位置 0～7 的 K/V 已在物理页 7、2。'],
    ['分配物理页 9', '把物理页号 9 填到页表下标 2 的位置。位置 8 的页内偏移为 0，KV 写入位置的编号（slot）是 9×4+0 = 36。Runner 把它保存在 slot_mapping 中。'],
    ['写入 a8 的 K/V', '写入页内偏移 0 后，有效长度为 9。物理页 9 的其余三个位置还没有这条请求的 KV。'],
    ['按页表读取位置 0～3', '页表下标 0 指向物理页 7，四个位置都有效。'],
    ['按页表读取位置 4～7', '页表下标 1 指向物理页 2，继续读取位置 4～7。'],
    ['按页表读取位置 8', '页表下标 2 指向物理页 9。有效长度为 9，尾页只读页内偏移 0。'],
    ['生成 Attention 输出', '用 a8 的 Q 分别给九个位置的 K 打分，再用 softmax 把分数转成权重，对相应的 V 加权求和。']
  ];

  const field = name => player.querySelector(`[data-field="${name}"]`);
  const region = name => player.querySelector(`[data-region="${name}"]`);
  const control = name => player.querySelector(`[data-control="${name}"]`);
  const previous = control('prev');
  const next = control('next');
  const play = control('play');
  const seek = control('seek');
  const layout = control('layout');
  const finalState = stateAt(MAX_STEP);
  const physicalOrder = finalState.pages.map(page => page.physicalBlock).sort((a, b) => a - b);

  region('table').innerHTML = finalState.blockTable.map((_, index) =>
    `<div class="kv-decode-entry" role="listitem" data-logical="${index}">
       <span>下标 ${index}</span><b></b>
     </div>`
  ).join('');

  region('routes').innerHTML = finalState.blockTable.map((block, index) => {
    const x = 50 + index * 100;
    const target = 50 + physicalOrder.indexOf(block) * 100;
    return `<g data-route="${index}">
      <path d="M${x} 0 C${x} 19 ${target} 22 ${target} 38"/>
      <path d="M${target - 2.2} 36 L${target} 42 L${target + 2.2} 36"/>
    </g>`;
  }).join('');

  region('pages').innerHTML = physicalOrder.map(block =>
    `<div class="kv-decode-page" role="listitem" data-page="${block}">
       <div class="kv-decode-page-label">物理页 <b>${block}</b></div>
       <ol class="kv-decode-slots" aria-label="物理页 ${block} 的各个位置">
         ${Array.from({ length: finalState.blockSize }, () => '<li data-slot><span></span></li>').join('')}
       </ol>
       <div class="kv-decode-page-state"></div>
     </div>`
  ).join('');

  const entries = [...region('table').children];
  const routes = [...region('routes').children];
  const pageViews = new Map([...region('pages').children].map(view => [
    Number(view.dataset.page),
    {
      view,
      slots: [...view.querySelectorAll('[data-slot]')],
      status: view.querySelector('.kv-decode-page-state')
    }
  ]));

  let step = 0;
  let timer = null;

  function draw() {
    const state = stateAt(step);
    const writing = step === 1 || step === 2;
    const readPositions = new Set(state.readPositions);
    const writeLogical = Math.floor(state.position / state.blockSize);
    const lastRead = state.readPositions.at(-1);
    const activeLogical = writing ? writeLogical
      : state.outputReady || lastRead === undefined ? -1 : Math.floor(lastRead / state.blockSize);
    const activeBlock = state.blockTable[activeLogical];

    player.dataset.step = String(step);
    player.dataset.outputReady = String(state.outputReady);
    field('step-title').textContent = steps[step][0];
    field('step-note').textContent = steps[step][1];
    field('progress').textContent = `${step + 1} / ${MAX_STEP + 1}`;
    field('write-slot').textContent = state.writeSlot ?? '待定位';
    field('kv-length').textContent = state.pages.reduce(
      (count, page) => count + page.slots.filter(position => position !== null).length, 0
    );
    field('read-count').textContent = readPositions.size;
    const bytes = byteView(state, layout.value);
    field('byte-count').textContent = `当前层分给 A 的容量 ${bytes.allocated} B，已写入的有效 KV ${bytes.valid} B。`;
    field('byte-address').textContent = bytes.offsets.length
      ? `slot ${state.writeSlot} 距存储起点的字节数（B）　` +
        bytes.offsets.map(({ k, v }, layer) => `第 ${layer} 层 K ${k}、V ${v}`).join('。') +
        `。同一层相邻页的起点相隔 ${bytes.blockStride} B。`
      : '还没给 a8 分配存放 KV 的空间。分配下一页后，可在同一步切换布局，比较两层的写入地址。';

    entries.forEach((entry, index) => {
      const block = state.blockTable[index];
      entry.querySelector('b').textContent = block === undefined ? '空' : '→ ' + block;
      entry.dataset.state = block === undefined ? 'empty' : 'mapped';
      entry.dataset.active = index === activeLogical ? (writing ? 'write' : 'read') : '';
      routes[index].dataset.state = entry.dataset.state;
      routes[index].dataset.active = entry.dataset.active;
    });

    for (const page of state.pages) {
      const { view, slots, status } = pageViews.get(page.physicalBlock);
      const valid = page.slots.filter(position => position !== null).length;
      const read = page.slots.filter(position => readPositions.has(position)).length;
      view.dataset.allocated = String(page.allocated);
      view.dataset.active = page.physicalBlock === activeBlock ? (writing ? 'write' : 'read') : '';
      status.textContent = read > 0 ? `已读 ${read} 个位置`
        : valid > 0 ? `${valid} 个位置有效` : page.allocated ? '已分配' : '未分配';
      slots.forEach((slot, offset) => {
        const position = page.slots[offset];
        const tone = position === null ? 'empty'
          : readPositions.has(position) ? 'read' : position === state.position ? 'new' : 'valid';
        slot.dataset.state = tone;
        slot.firstElementChild.textContent = position === null ? '·' : `a${position}`;
        if (position === null) delete slot.dataset.position;
        else slot.dataset.position = String(position);
        const label = position === null ? '本请求无有效 KV' : `a${position}${tone === 'read' ? '，已读' : ''}`;
        slot.setAttribute('aria-label', `页内偏移 ${offset}，${label}`);
      });
    }

    seek.value = String(step);
    seek.setAttribute('aria-valuetext', `第 ${step + 1} 步，${steps[step][0]}`);
    previous.disabled = step === 0;
    next.disabled = step === MAX_STEP;
    play.textContent = timer !== null ? '暂停' : step === MAX_STEP ? '重播' : '播放';
  }

  function pause() {
    window.clearTimeout(timer);
    timer = null;
  }

  function goTo(target) {
    pause();
    step = target;
    draw();
  }

  function advance() {
    step += 1;
    timer = step === MAX_STEP ? null : window.setTimeout(advance, delay);
    draw();
  }

  previous.addEventListener('click', () => goTo(step - 1));
  next.addEventListener('click', () => goTo(step + 1));
  seek.addEventListener('input', () => goTo(Number(seek.value)));
  layout.addEventListener('change', () => goTo(step));
  play.addEventListener('click', () => {
    if (timer !== null) {
      pause();
    } else {
      if (step === MAX_STEP) step = 0;
      timer = window.setTimeout(advance, delay);
    }
    draw();
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && timer !== null) goTo(step);
  });

  draw();
  region('interactive').hidden = false;
})();
