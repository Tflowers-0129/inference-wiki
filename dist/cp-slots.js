(function () {
  'use strict';
  // One fixed KV head, two DCP participants. Each page contains four positions.
  const blocks = [7, 3];
  const pageSize = 4;
  const values = [2, 2, 11, 11, 2, 2, 11, 11, 2];
  function snapshot(position, interleave) {
    if (!Number.isInteger(position) || position < 0 || position >= values.length ||
        ![1, 2, 4].includes(interleave)) throw new RangeError('Invalid DCP example');
    const ranks = [0, 1].map(() => ({slots:{}, length:0, sum:0, write:-1}));
    let current;
    for (let p = 0; p <= position; p++) {
      const block = Math.floor(p / (2 * pageSize));
      const u = p % (2 * pageSize);
      const owner = Math.floor(u / interleave) % 2;
      const offset = Math.floor(u / (2 * interleave)) * interleave + u % interleave;
      const slot = blocks[block] * pageSize + offset;
      const rank = ranks[owner];
      rank.slots[slot] = p;
      rank.length++;
      rank.sum += values[p];
      if (p === position) {
        rank.write = slot;
        current = {block, u, owner, offset, slot, page:blocks[block]};
      }
    }
    return {current, ranks, output:(ranks[0].sum + ranks[1].sum) / (position + 1)};
  }
  if (typeof module === 'object' && module.exports) module.exports = { snapshot };
  if (typeof document === 'undefined') return;
  const root = document.getElementById('cp-slots');
  if (!root) return;
  const rounds = root.querySelector('[name=interleave]');
  const seek = root.querySelector('[data-step-seek]');
  const mount = root.querySelector('[data-cs-ranks]');
  function element(tag, name, text) {
    const node = document.createElement(tag);
    node.className = name;
    if (text !== undefined) node.textContent = text;
    return node;
  }
  function rankCard(rank, idx) {
    const writes = rank.write >= 0;
    const item = element('div', 'cs-rank' + (writes ? ' cs-current' : ''));
    item.append(element('strong', '', 'rank ' + idx + (writes ? ' · 写入 slot ' + rank.write : ' · −1，跳过写入')));
    for (const page of blocks) {
      const row = element('div', 'cs-page');
      row.append(element('span', '', '页 ' + page));
      for (let i = 0; i < pageSize; i++) {
        const slot = page * pageSize + i;
        const pos = rank.slots[slot];
        const style = slot === rank.write ? ' cs-written' : pos === undefined ? '' : ' cs-filled';
        const cell = element('div', 'cs-slot' + style);
        cell.append(element('span', '', 'slot ' + slot), element('span', '', pos === undefined ? '—' : '位置 ' + pos));
        row.append(cell);
      }
      item.append(row);
    }
    item.append(element('span', 'cs-total', '可读 ' + rank.length + ' 行，V 合计 ' + rank.sum));
    return item;
  }
  function paint(step) {
    const interleave = Number(rounds.value);
    const {current:c, ranks, output} = snapshot(step, interleave);
    root.querySelector('[data-cs-position]').textContent = step;
    mount.replaceChildren(...ranks.map(rankCard));
    root.querySelector('[data-readout]').textContent =
      '位置 ' + step + ' 在虚拟块 ' + c.block + ' 的偏移 ' + c.u +
      '。每 ' + interleave + ' 个位置换卡，轮到 rank ' + c.owner +
      '。查块表得到页号 ' + c.page + '，所以 slot = ' + c.page + ' × 4 + ' + c.offset + ' = ' + c.slot + '。';
    root.querySelector('[data-cs-value]').textContent =
      '全局均值 (' + ranks[0].sum + ' + ' + ranks[1].sum + ') ÷ (' +
      ranks[0].length + ' + ' + ranks[1].length + ') ' + (Number.isInteger(output) ? '= ' : '≈ ') +
      Number(output.toFixed(3)) + '。';
  }
  window.WikiSteps.mount(root, () => values.length - 1, paint);
  // Keep the current logical position while changing the entire storage layout.
  rounds.addEventListener('change', () => seek.dispatchEvent(new Event('input')));
})();
