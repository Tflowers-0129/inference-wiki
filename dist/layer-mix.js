(function () {
  'use strict';
  const keys = [[1,0], [0,1], [1,1]];
  const sum = values => values.reduce((a, b) => a + b, 0);
  const combine = (vectors, weights) => [0, 1].map(d => sum(vectors.map((v, i) => v[d] * weights[i])));
  function mix(query, value) {
    const q = [0, 0];
    q[query] = Math.SQRT2 * Math.LN2;
    const values = [value ? [0,5] : [5,0], [0,5], [5,5]];
    const exps = keys.map(k => Math.exp((q[0]*k[0] + q[1]*k[1]) / Math.SQRT2));
    const weights = exps.map(x => x / sum(exps));
    const h = combine(values, weights);
    const delta = h[0] - h[1];
    const scores = [delta, -delta, 0]; // in units of ln 2
    const selected = [0,1,2].sort((i,j) => scores[j] - scores[i]).slice(0,2);
    const factors = scores.map((s, i) => selected.includes(i) ? 2 ** s : 0);
    const router = factors.map(x => x / sum(factors));
    const results = [[2*h[0], h[1]], [h[0], 2*h[1]], h];
    return { q, values, exps, weights, h, scores, selected, router, factors, results, out: combine(results, router) };
  }
  if (typeof module === 'object' && module.exports) module.exports = { mix };
  if (typeof document === 'undefined') return;
  const fmt = x => Number(x.toFixed(3));
  const pair = v => '[' + v.map(fmt).join(', ') + ']';
  window.WikiRows.mount('layer-mix', 6, (step, get, field, card) => {
    const {q, values, exps, weights, h, scores, selected, factors, results, out} =
      mix(+field('query'), +field('value'));
    get('mix-positions').replaceChildren(...keys.map((k, i) => {
      const lines = ['K ' + pair(k), 'V ' + pair(values[i])];
      if (step >= 1) lines.push('分数 ' + (k[q[0] ? 0 : 1] ? 'ln 2' : '0'));
      if (step >= 2) lines.push('权重 ' + fmt(exps[i]) + '/5');
      if (step >= 3) lines.push('加权后 ' + pair(values[i].map(x => x * weights[i])));
      return card('位置 ' + i, lines, 'row-input');
    }));
    get('mix-weighted').textContent = step >= 3 ? '注意力输出 h = ' + pair(h) : '查询 Q ≈ ' + pair(q) + '，只能看到位置 0～2。';
    get('mix-experts').replaceChildren(...scores.map((s,i) => {
      const used = selected.includes(i);
      const lines = step < 4 ? ['等待 h'] : [fmt(s) + ' × ln 2', used ? '权重 ' + fmt(factors[i]) + '/' + fmt(sum(factors)) : '未选中'];
      if (step === 5 && used) lines.push('返回 ' + pair(results[i]));
      return card('专家 E' + i, lines, step >= 4 && used ? 'row-ready' : 'row-idle');
    }));
    get('mix-out').textContent = step === 5 ? '专家合并结果 ≈ ' + pair(out) : '专家合并结果待计算';
    get('readout').textContent = [
      '位置 2 拿 Q 来查询。K 用来打分，V 是各位置会贡献的内容。',
      '逐个做 Q 与 K 的点积，再除以 √2。即使位置 3 同批输入，也不能参与这一行的归一化。',
      '对三个分数取指数，再除以总和 5。只改位置 0 的 V，看看这三个权重是否会变。',
      '把各位置的 V 乘以自己的权重，分别累加两列。这里先让 h 直接进入路由器。',
      '分数最高的是 E' + selected[0] + ' 和 E' + selected[1] + '。对这两个专家的分数取指数，再除以它们的总和。',
      '两个专家各自收到完整的 ' + pair(h) + '。将各自的返回值乘路由权重，再把两个结果相加。显示值最多保留三位小数。'
    ][step];
  });
})();
