(function () {
  'use strict';

  const tokens = ['OK', 'NO', '?'];
  const ids = [11380, 15285, 30];
  // The fixed scores are ln(6), ln(3), ln(1), already in descending order.
  function draw(temperature, topK, topP, ticket) {
    const greedy = temperature === 0;
    const weights = greedy ? [1, 0, 0] : [6, 3, 1].map(value => value ** (1 / temperature));
    const sum = values => values.reduce((total, value) => total + value, 0);
    const originalTotal = sum(weights);
    const selectedWeights = weights.slice(0, topK);
    const afterK = sum(selectedWeights);
    let kept = 1;
    let total = selectedWeights[0];
    while (kept < topK && total < topP * afterK) {
      total += selectedWeights[kept++];
    }
    // Draw against the original retained weights, before rounding for display.
    const target = ticket / 100 * total;
    let index = 0;
    let upper = selectedWeights[0];
    while (index + 1 < kept && upper <= target) {
      upper += selectedWeights[++index];
    }
    return {
      greedy, kept, index, afterTemperature: weights.map(value => value / originalTotal),
      afterK: selectedWeights.map(value => value / afterK),
      probabilities: weights.map((value, i) => i < kept ? value / total : 0),
    };
  }

  if (typeof module === 'object' && module.exports) module.exports = { draw };
  if (typeof document === 'undefined') return;
  const root = document.getElementById('sampling-draw-lab');
  if (!root) return;
  const controls = root.querySelector('[data-draw-controls]');
  const ticket = root.querySelector('#draw-ticket');
  const mark = root.querySelector('[data-draw-mark]');
  const bands = root.querySelectorAll('[data-band]');
  const labels = root.querySelectorAll('[data-prob]');
  function pct(probability) {
    return Number((probability * 100).toFixed(2)) + '%';
  }
  function render() {
    const topP = Number(root.querySelector('[name=topP]').value);
    const topK = Number(root.querySelector('[name=topK]').value);
    const temperature = Number(root.querySelector('[name=temperature]').value);
    const model = draw(temperature, topK, topP, ticket.valueAsNumber);
    const shown = (ticket.valueAsNumber / 100).toFixed(2);
    root.querySelector('[data-draw-ticket]').textContent = model.greedy ? '—（贪心模式无需随机数）' : shown;
    ticket.disabled = model.greedy;
    ticket.setAttribute('aria-valuetext', model.greedy ? '贪心模式无需随机数' : shown);
    mark.hidden = model.greedy;
    mark.style.left = ticket.value + '%';
    model.probabilities.forEach((probability, i) => {
      bands[i].style.width = probability * 100 + '%';
      labels[i].textContent = pct(probability);
    });
    const selected = tokens.slice(0, model.kept).join('、');
    const details = model.greedy ? '温度为 0 时直接取原始分数最高的候选。' :
      '温度处理后为 ' + model.afterTemperature.map(pct).join('、') + '。' +
      (topK === 2 ? 'top-k 留下两项，重新归一化为 ' + model.afterK.map(pct).join('、') + '。' : '') +
      (topP === 1 ? 'top-p 关闭。' : 'top-p 按从大到小的顺序累加到阈值，保留 ' + selected + '。');
    root.querySelector('[data-draw-math]').textContent = details;
    const pick = tokens[model.index];
    const cause = model.greedy ? '最高分属于 ' + pick : '随机数 ' + shown + ' 落入 ' + pick + ' 的区间';
    root.querySelector('[data-draw-result]').textContent = cause + '，输出 ID ' + ids[model.index] + '。';
  }
  controls.addEventListener('input', render);
  controls.addEventListener('change', render);
  controls.hidden = false;
  render();
})();
