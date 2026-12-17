/* One full-attention group. No padding, scales, speculative slots or in-flight references. */
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  else root.KVCacheModel = api;
})(globalThis, function () {
  'use strict';

  // The GQA row uses Qwen3-8B's geometry. The other shapes are teaching examples.
  const shapes = {
    toy: {layers: 2, q: 8, kv: 1, width: 64},
    mha: {layers: 36, q: 32, kv: 32, width: 128},
    gqa: {layers: 36, q: 32, kv: 8, width: 128},
    mqa: {layers: 36, q: 32, kv: 1, width: 128},
    mla: {layers: 36, q: 32, kv: 1, latent: 512, key: 64},
  };
  const presets = {
    shared: {model: 'toy', length: 9, requests: 2, prefix: 4, block: 4, bytes: 2, tp: 1, dcp: 1},
    long: {model: 'gqa', length: 4096, requests: 1, prefix: 0, block: 16, bytes: 2, tp: 4, dcp: 1},
    split: {model: 'toy', length: 9, requests: 1, prefix: 0, block: 4, bytes: 2, tp: 2, dcp: 2},
  };
  const steps = ['A 读完提示词', '其余请求接入', '预留本轮位置', '写入并做 Attention', 'A 归还页', '全部归还', 'X 覆盖页 7'];
  const powers = [1, 2, 4, 8, 16];

  function tpOptions(model) {
    return powers.filter(n => shapes[model].q % n === 0);
  }
  function dcpOptions(model, tp) {
    // Ordinary replicated-head layout, within each TP group. No PCP.
    const {kv, q} = shapes[model];
    return powers.filter(n => n === 1 ||
      (n <= tp / kv && tp % n === 0 && (q / kv) % n === 0));
  }
  function validate(c, step) {
    if (!Object.hasOwn(shapes, c.model) ||
        !tpOptions(c.model).includes(c.tp) || !dcpOptions(c.model, c.tp).includes(c.dcp) ||
        ![4, 8, 16, 32, 64, 128].includes(c.block) || ![1, 2].includes(c.bytes) ||
        !Number.isInteger(c.length) || c.length < 2 || c.length > 131072 ||
        !Number.isInteger(c.requests) || c.requests < 1 || c.requests > 8 ||
        !Number.isInteger(c.prefix) || c.prefix < 0 || c.prefix >= c.length ||
        !Number.isInteger(step) || step < 0 || step >= steps.length) {
      throw new RangeError('Invalid KV Cache lab configuration');
    }
  }

  // Keep page identities fixed across admission and release. These are example IDs,
  // not the ordering policy of a real free queue. A starts with [7, 2, 9].
  function pageId(ordinal) {
    return [7, 2, 9][ordinal] ?? ordinal + 7;
  }
  function snapshot(c, step = 3) {
    validate(c, step);
    const {model, length, requests, prefix, block, bytes, tp, dcp} = c;
    const shape = shapes[model];
    const heads = Math.max(1, shape.kv / tp);
    const width = shape.latent ? shape.latent + shape.key : 2 * shape.width;
    const localBytes = width * bytes * shape.layers * heads;
    const tokenBytes = width * bytes * shape.layers * shape.kv;
    const pageBytes = block * localBytes;
    const span = block * dcp;
    const prompt = length - 1;
    const hitPages = requests === 1 ? 0 : Math.floor(Math.min(prefix, prompt - 1) / span);
    const hit = hitPages * span;
    const perRequest = Math.ceil((step < 2 ? prompt : length) / span);
    const privatePages = perRequest - hitPages;
    const valid = step < 3 ? prompt : length;
    const active = step === 0 ? 1 : step < 4 ? requests : step === 4 ? requests - 1 : 0;
    const reused = step === 6;
    const held = reused ? 1 : active ? hitPages + active * privatePages : 0;
    const pages = hitPages + (step === 0 ? 1 : requests) * privatePages;
    const capacity = held * pageBytes;
    const saved = Math.max(0, active - 1) * hitPages * pageBytes;

    // Interleave = 1. The last virtual block can be empty on some participants.
    const participants = Array.from({length: dcp}, (_, i) => {
      const rows = Math.floor(valid / dcp) + Number(i < valid % dcp);
      const liveRows = reused ? block : active * rows - Math.max(0, active - 1) * hitPages * block;
      const pending = step === 2 && prompt % dcp === i ? active : 0;
      const empty = held * block - liveRows - pending;
      return {
        index: i, rows, liveRows,
        payload: liveRows * localBytes, reserved: pending * localBytes, tail: empty * localBytes,
        read: step === 3 ? active * rows * localBytes : null,
      };
    });
    const cards = Array.from({length: tp}, (_, rank) => participants[rank % dcp]);
    const sum = key => cards.reduce((n, card) => n + card[key], 0);

    // Store ranges, not an array of every slot in a long context.
    const groups = [];
    if (hitPages) groups.push({owner: '前缀', start: 0, count: hitPages, refs: active, shared: true});
    for (let i = 0; i < (step === 0 ? 1 : requests); i++) {
      const refs = Number(step < 4 || (step === 4 && i !== 0));
      const start = hitPages + i * (Math.ceil(length / span) - hitPages);
      groups.push({owner: String.fromCharCode(65 + i), start, count: privatePages, refs, shared: false});
    }

    if (reused) {
      // X owns just the first page. Keep any other released pages under their old labels.
      const first = groups.shift();
      if (first.count > 1) groups.unshift({...first, start: 1, count: first.count - 1});
      groups.unshift({owner: 'X', start: 0, count: 1, refs: 1, shared: false});
    }

    function pageAt(group, j, rank) {
      if (!Number.isInteger(j) || j < 0 || j >= group.count || !cards[rank]) {
        throw new RangeError('Invalid page index or rank');
      }
      const id = pageId(group.start + j);
      if (group.owner === 'X') return {id, owner: 'X', refs: 1, filled: block, append: false};
      const card = cards[rank];
      const filled = group.shared ? block : Math.max(0, Math.min(block, card.rows - (hitPages + j) * block));
      const append = !group.shared && (step === 2 || step === 3) &&
        j === group.count - 1 && card.index === prompt % dcp;
      return {id, owner: group.owner, refs: group.refs, filled: group.refs ? filled : 0, append};
    }

    return {
      shape, heads, width, tokenBytes, localBytes, pageBytes, span, prompt, hit, hitPages,
      active, held, released: pages - held, perRequest, capacity, saved, cards, groups, pageAt,
      total: {capacity: tp * capacity, payload: sum('payload'), read: step === 3 ? sum('read') : null},
    };
  }
  return {shapes, presets, steps, tpOptions, dcpOptions, snapshot};
});
