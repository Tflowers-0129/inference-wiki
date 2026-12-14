(function () {
  'use strict';

  const grid = 60;
  const tokens = ['d3', 'x', 'y'];
  // Probabilities in twelfths at position 11 after the same accepted prefix.
  const draft = [9, 3, 0];
  const target = [6, 4, 2];
  const residual = target.map((weight, index) => Math.max(0, weight - draft[index]));

  function draw(weights, tick) {
    const total = weights.reduce((sum, weight) => sum + weight, 0);
    let cumulative = 0;
    return weights.findIndex(weight => {
      cumulative += weight;
      return tick * total < cumulative * grid;
    });
  }

  function samplePosition(draftTick, acceptTick, correctionTick) {
    const candidate = draw(draft, draftTick);
    const accepted = acceptTick * draft[candidate] < grid * Math.min(target[candidate], draft[candidate]);
    const output = accepted ? candidate : draw(residual, correctionTick);
    return { proposal: tokens[candidate], accepted, output: tokens[output] };
  }

  function sampleTarget(tick) {
    return tokens[draw(target, tick)];
  }

  if (typeof module === 'object' && module.exports) module.exports = { samplePosition, sampleTarget };
  if (typeof document === 'undefined') return;
  const root = document.getElementById('rejection-lab');
  if (!root) return;
  const input = name => root.querySelector('#reject-' + name);
  const draftInput = input('draft');
  const acceptInput = input('accept');
  const correctionInput = input('residual');
  const targetInput = input('target');

  function showTick(control) {
    const value = control.value + '/60';
    root.querySelector('output[for="' + control.id + '"]').textContent = value;
    control.setAttribute('aria-valuetext', value);
    return value;
  }

  function renderPosition() {
    const result = samplePosition(draftInput.valueAsNumber, acceptInput.valueAsNumber, correctionInput.valueAsNumber);
    const draftValue = showTick(draftInput);
    const acceptValue = showTick(acceptInput);
    const correctionValue = showTick(correctionInput);
    root.querySelector('[data-reject-proposal]').textContent = result.proposal;
    const action = result.accepted ? '接受' : '拒绝';
    root.querySelector('[data-reject-decision]').textContent = action + ' ' + result.proposal;
    root.querySelector('[data-reject-threshold]').textContent = result.proposal === 'd3'
      ? 'd3 的接受概率是 (1/2) ÷ (3/4) = 2/3。抽数小于 40/60 就接受。'
      : 'x 的概率比是 (1/3) ÷ (1/4) = 4/3。接受概率取上限 1，60 格都会接受。';
    correctionInput.disabled = result.accepted;
    root.querySelector('[data-reject-correction]').classList.toggle('reject-skipped', result.accepted);
    root.querySelector('[data-reject-recovery]').textContent = result.accepted ? '本次跳过' : '补回 ' + result.output;
    root.querySelector('[data-reject-residual]').textContent = result.accepted
      ? '候选已经接受，本次不取校正抽数。'
      : '正差额是 [0, 1/12, 2/12]。在这 3/12 中，x 占 1/3，y 占 2/3。抽数小于 20/60 就选 x，其余选 y。';
    const path = result.accepted ? '，跳过校正' : '，' + correctionValue + ' 补回 ' + result.output;
    const prefix = draftValue + ' 提议 ' + result.proposal + '，' + acceptValue + ' ' + action + '它' + path;
    const conclusion = result.accepted
      ? '。位置 11 确认 ' + result.output + '。三个候选全被接受，接着从读入 ' + result.output + ' 的最后一行 Target 分数抽 bonus。'
      : '。本轮提交 [d1, d2, ' + result.output + ']。';
    root.querySelector('[data-reject-result]').textContent = prefix + conclusion;
  }

  function renderTarget() {
    const value = showTick(targetInput);
    const token = sampleTarget(targetInput.valueAsNumber);
    const intervals = { d3: '[0, 30/60)', x: '[30/60, 50/60)', y: '[50/60, 1)' };
    root.querySelector('[data-reject-direct]').textContent =
      value + ' 落在 ' + intervals[token] + '，普通 Target 选 ' + token + '。';
  }

  for (const control of [draftInput, acceptInput, correctionInput]) control.addEventListener('input', renderPosition);
  targetInput.addEventListener('input', renderTarget);
  renderPosition();
  renderTarget();
  for (const control of root.querySelectorAll('[data-reject-control]')) control.hidden = false;
})();
