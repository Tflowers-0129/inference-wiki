(function () {
  'use strict';
  const rows = {a: [1.27, -0.64], b: [12.70, -0.64]};
  const weights = [0.50, 0.25];
  const f32 = Math.fround;

  function roundEven(value) {
    const lower = Math.floor(value);
    if (value - lower === 0.5) return lower % 2 === 0 ? lower : lower + 1;
    return Math.round(value);
  }

  function calibrate(calibration, input) {
    const seen = calibration === 'ab' ? [...rows.a, ...rows.b] : rows.a;
    const minimum = f32(Math.min(...seen));
    const maximum = f32(Math.max(...seen));
    const scale = f32(Math.max(-minimum, maximum) / 127);
    const values = rows[input].map(f32);
    const ratios = values.map(v => f32(v / scale));
    const rounded = ratios.map(roundEven);
    const codes = rounded.map(q => Math.max(-127, Math.min(127, q)));
    const restored = codes.map(q => f32(q * scale));
    const terms = restored.map((v, i) => f32(v * weights[i]));
    const output = f32(terms[0] + terms[1]);
    const reference = f32(f32(values[0] * weights[0]) + f32(values[1] * weights[1]));
    return {minimum, maximum, scale, values, ratios, rounded, codes, restored, terms,
            output, reference, error: f32(output - reference)};
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {calibrate, roundEven};
  if (typeof document === 'undefined') return;
  const root = document.getElementById('quant-calibration');
  if (!root) return;
  const get = key => root.querySelector('[data-qcal="' + key + '"]');
  const phaseNames = ['观察器读到了哪些值？', '测试 A 和 B 会用同一个尺度吗？',
    '两个特征分别量化成了哪个整数？', '量化前后的点积差了多少？'];
  let step = 0;
  let timer = null;

  function format(number, digits = 3) {
    return number.toFixed(digits).replace('-', '−');
  }
  function card(title, value) {
    const box = document.createElement('div');
    const name = document.createElement('strong');
    name.textContent = title;
    const text = document.createElement('span');
    text.textContent = value;
    box.append(name, text);
    return box;
  }
  function render() {
    const calibration = get('calibration').value;
    const input = get('input').value;
    const s = calibrate(calibration, input);
    const values = get('values');
    const name = input.toUpperCase();
    let message;
    get('title').textContent = phaseNames[step];
    if (step === 0) {
      values.replaceChildren(card('先读 A [1.27, −0.64]', '范围 [−0.64, 1.27]'),
        calibration === 'ab' ? card('再读 B [12.70, −0.64]', '范围 [−0.64, 12.70]') :
          card('本次只读 A', 'B 没有参与本次校准。'));
      message = '观察器累计已见校准输入的最小值、最大值。下方计算使用有符号对称范围 [−127, 127]。';
    } else if (step === 1) {
      values.replaceChildren(card('最大绝对值', 'max(' + format(-s.minimum, 2) + ', ' + format(s.maximum, 2) + ')'),
        card('固定尺度，零点 0', format(s.maximum, 2) + ' ÷ 127 = ' + format(s.scale)));
      message = '测试时无论输入 A 还是 B，都用同一个尺度。换一组校准样本，看看重新算出的尺度是多少。';
    } else if (step === 2) {
      values.replaceChildren(...s.values.map((v, i) => card(name + ' 的特征 ' + i,
        format(v, 2) + ' ÷ ' + format(s.scale) + ' ≈ ' + format(s.ratios[i], 1) +
        ' → 舍入 ' + format(s.rounded[i], 0) + ' → 限幅 ' + format(s.codes[i], 0))));
      message = '先按 torch.round 取最近整数，恰在正中时取偶数，如 12.5 → 12、−13.5 → −14。再把越界的整数截在 [−127, 127]。';
    } else {
      values.replaceChildren(...s.codes.map((q, i) => card('特征 ' + i + ' 对点积的贡献',
        format(q, 0) + ' × ' + format(s.scale) + ' ≈ ' + format(s.restored[i], 2) +
        '，再乘 ' + format(weights[i], 2) + ' 得 ' + format(s.terms[i]))));
      const difference = (s.error > 0 ? '+' : '') + format(s.error);
      message = name + ' 量化后的点积为 ' + format(s.output) + '。量化前为 ' + format(s.reference) +
        '，相差（量化后减量化前）' + difference + '。';
    }
    get('explanation').textContent = message;
    root.querySelectorAll('.qcal-progress li').forEach((item, i) => {
      if (i === step) item.setAttribute('aria-current', 'step');
      else item.removeAttribute('aria-current');
    });
    get('prev').disabled = step === 0;
    get('next').disabled = step === phaseNames.length - 1;
    get('play').textContent = timer ? '暂停' : get('next').disabled ? '重播' : '播放';
  }
  function stop() {
    clearInterval(timer);
    timer = null;
  }
  for (const key of ['calibration', 'input']) {
    get(key).addEventListener('change', () => { stop(); render(); });
  }
  get('prev').addEventListener('click', () => { stop(); step--; render(); });
  get('next').addEventListener('click', () => { stop(); step++; render(); });
  get('play').addEventListener('click', () => {
    if (timer) stop();
    else {
      if (step === phaseNames.length - 1) step = 0;
      timer = setInterval(() => {
        step++;
        if (step === phaseNames.length - 1) stop();
        render();
      }, 2400);
    }
    render();
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && timer) { stop(); render(); }
  });
  render();
  get('interactive').hidden = false;
  get('fallback').hidden = true;
})();
