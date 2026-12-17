(function () {
  'use strict';
  // A single ordinary attention shard. Counts are completed logical payloads per hop.
  function transferPlan({ tokens, layers, remote, staged, hostHit }) {
    const pageKiB = 32 * layers;
    const pages = Math.ceil(tokens / 128);
    const missingHostPages = pages - (hostHit ? 1 : 0);
    const all = pages * pageKiB;
    const steps = [];
    function event(label, route, cross, local, detail) {
      const prev = steps.at(-1);
      steps.push({ label, route, cross, local, detail,
        totalCross: (prev?.totalCross || 0) + cross,
        totalLocal: (prev?.totalLocal || 0) + local });
    }
    event('查前缀', 'P1 调度器 → Store 元数据', 0, 0,
      '本地显存未命中。Store 找到第一个完整块，返回 128 个位置可复用。查询结果里还没有可供 Attention 读取的字节。');
    event('取前缀', remote ? 'A 的池 DRAM → B 的 P1 HBM · rH2D' : 'B 的池 DRAM → B 的 P1 HBM · H2D',
      remote ? pageKiB : 0, remote ? 0 : pageKiB,
      'P1 已分配目标页。GET 完成，第一块 ' + pageKiB + ' KiB 前缀就位。这里统计 R2，R1 写入该块的流量属于上一次请求。');
    event('补算输入', 'P1 HBM · 产生缺失位置的 KV', 0, 0,
      '已有 128 个位置，P1 为剩下的 ' + (tokens - 128) + ' 个位置计算 KV。这些输入在 ' + pages + ' 页内有效，每层共 ' + (tokens * 256).toLocaleString('en-US') + ' B。等待本次交接的源页就绪。');
    if (staged) {
      event('补 Host 页', 'B 的 P1 HBM → D 机 DRAM · D2rH', missingHostPages * pageKiB, 0,
        (hostHit ? 'D 的主机暂存区已保留第一块的有效副本。' : 'D 的主机暂存区起初为空。') +
        'D 发起读取，跨机补 ' + missingHostPages + ' 页。第一跳完成后可通知 P 释放源页。此时 D 的显存仍未得到本次交接的数据。');
      event('装入 D 卡', 'D 机 DRAM → 同机 D1 HBM · H2D', 0, all,
        'D1 显存里没有前缀，要从主机暂存区把 ' + pages + ' 页全部装入。主机命中只会减少第一跳的传输量，本地 H2D 仍要搬 ' + all + ' KiB。');
    } else {
      event('直接交接', 'B 的 P1 HBM → D1 HBM · D2D', all, 0,
        'D1 依据本次请求的 P 端点和源页表发起 READ。D1 本地显存为空，收到 ' + pages + ' 个整页。数据没有经过 D 的主机暂存区。');
    }
    event('进入 Decode', 'D1 的就绪检查 → 本地 Attention', 0, 0,
      '本次所需传输均已完成，D1 可以使用 ' + tokens + ' 个有效输入位置。末页剩余容量不参与 Attention。计数合并所有选定层，仅含 KV 的有效传输片段或约定的整页填充。');
    return steps;
  }
  if (typeof module === 'object' && module.exports) module.exports = { transferPlan };
  if (typeof document === 'undefined') return;
  const root = document.getElementById('pool-transfer');
  const field = name => root.querySelector('[name="' + name + '"]');
  const handoff = field('handoff'), placement = field('placement'), length = field('tokens'), layers = field('layers');
  const timeline = root.querySelector('[data-pool-events]');
  const status = root.querySelector('[data-readout]');
  let plan;
  function configure() {
    plan = transferPlan({ tokens: Number(length.value), layers: Number(layers.value),
      remote: placement.value === 'remote', staged: handoff.value !== 'direct', hostHit: handoff.value === 'warm' });
    timeline.replaceChildren(...plan.map(item => {
      const li = document.createElement('li');
      li.textContent = item.label;
      return li;
    }));
  }
  function paint(step) {
    [...timeline.children].forEach((li, index) => {
      if (index === step) li.setAttribute('aria-current', 'step');
      else li.removeAttribute('aria-current');
      li.classList.toggle('completed', index < step);
    });
    const state = plan[step];
    root.querySelector('[data-pool-leg]').textContent = state.route;
    root.querySelector('[data-pool-counts]').textContent =
      '本步完成：跨机 ' + state.cross + ' KiB，同机 ' + state.local + ' KiB。累计：跨机 ' + state.totalCross + ' KiB，同机 ' + state.totalLocal + ' KiB。';
    status.textContent = '第 ' + (step + 1) + ' / ' + plan.length + ' 步。' + state.detail;
  }
  configure();
  const reset = window.WikiSteps.mount(root, () => plan.length - 1, paint);
  for (const select of [handoff, placement, length, layers]) select.addEventListener('change', () => { configure(); reset(); });
})();
