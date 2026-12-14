(function () {
  'use strict';
  function mergeCase(mode) {
    const z = [mode === 'none' ? 0 : 2, {unequal:6, equal:2, empty:0, none:0}[mode]];
    const parts = z.map((mass, i) => ({mass, value: mass ? [1, 12][i] : null}));
    const peak = Math.max(...z);
    // exp(LSE_i - max LSE) is Z_i / max Z for these small, known denominators.
    const weights = z.map(mass => peak ? mass / peak : 0);
    const weightSum = weights[0] + weights[1];
    const weighted = weights.map((weight,i) => weight ? weight * parts[i].value : 0);
    const output = weightSum ? (weighted[0] + weighted[1]) / weightSum : 0;
    return {parts, weights, output, weightSum};
  }
  if (typeof module === 'object' && module.exports) module.exports = { mergeCase };
  if (typeof document === 'undefined') return;
  const root = document.getElementById('cp-merge');
  const mode = root.querySelector('[name=mergeCase]');
  const readout = root.querySelector('[data-readout]');
  const labels = root.querySelectorAll('[data-part]');
  function render(step) {
    const {parts, weights, output, weightSum} = mergeCase(mode.value);
    const pretty = x => x === 1 / 3 ? '1/3' : String(x);
    parts.forEach(({mass, value}, i) => {
      const input = mass === 0 ? '本行无有效历史' : i === 0 ? '分数 [0, 0]，值 [0, 2]' :
        (mass === 6 ? '分数 [ln 3, ln 3]' : '分数 [0, 0]') + '，值 [10, 14]';
      const local = mass ? 'O = ' + value + '，LSE = ln ' + mass : 'LSE = −∞，本地输出无有效贡献';
      labels[i].textContent = step === 0 ? input : step === 1 ? local : local + '，稳定权重 ' + pretty(weights[i]);
    });
    const states = [
      '1 / 4　同一行 query 到达两侧，各自按掩码选可读的历史。',
      '2 / 4　两边只计算本地的 O 和 LSE。各自只保存本地 O 和 LSE，归并时才计入另一片的权重。',
      weightSum ? '3 / 4　归并端收到两份 O、LSE，用共同的最大有限 LSE 作基准，两个权重为 ' + weights.map(pretty).join('、') + '。' :
        '3 / 4　两份 LSE 都是 −∞，没有有限基准。无效分片的权重与贡献都取 0。',
      weightSum ? '4 / 4　按权重把有效 O 加起来，再除以权重之和，得 ' + Number(output.toFixed(6)) + '。' :
        '4 / 4　分母为 0。此处核查的融合归并内核使用安全分母，返回零输出。',
    ];
    readout.textContent = states[step];
  }
  const reset = window.WikiSteps.mount(root, () => 3, render);
  mode.addEventListener('change', reset);
})();
