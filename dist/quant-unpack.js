(function () {
  'use strict';
  // Raw cells from RedHatAI/Qwen3-0.6B-quantized.w4a16 @ c4f20ac9,
  // model.layers.0.self_attn.o_proj. Columns are input words 7, 8 and scales 0, 1.
  const rows = [
    [0xca796a93, 0x97238707, 0.006011962890625, 0.005828857421875],
    [0x69d81957, 0x4728259c, 0.002532958984375, 0.0024261474609375],
    [0xa5666896, 0x96859e05, 0.00616455078125, 0.006622314453125],
    [0x5b57b053, 0xfb449823, 0.005096435546875, 0.005828857421875],
    [0x80caa956, 0x5ac88a88, 0.0040283203125, 0.004791259765625],
    [0x558d6b6a, 0x3a768737, 0.00439453125, 0.0045166015625],
    [0x93586ad6, 0x77a48356, 0.00494384765625, 0.006866455078125],
    [0x9facdc85, 0xb93a8333, 0.005157470703125, 0.00408935546875],
    [0x568e926a, 0x70a8a76c, 0.0052490234375, 0.00469970703125],
  ];
  // weight_zero_point[0:2, 0:2] packs along the output axis.
  const zeroWords = [[0x98987768, 0x77775867], [0x68898887, 0x78697888]];
  function nibble(word, index) {
    return (word >>> (4 * (index % 8))) & 15;
  }
  function unpack(j, k) {
    if (!Number.isInteger(j) || j < 0 || j >= rows.length || !Number.isInteger(k) || k < 56 || k > 71) {
      throw new RangeError('只收录输出通道 0～8、输入特征 56～71。');
    }
    const wordIndex = Math.floor(k / 8);
    const group = Math.floor(k / 64);
    const zeroIndex = Math.floor(j / 8);
    const word = rows[j][wordIndex - 7];
    const zeroWord = zeroWords[zeroIndex][group];
    const code = nibble(word, k);
    const zero = nibble(zeroWord, j);
    const scale = rows[j][2 + group];
    return {wordIndex, group, zeroIndex, word, zeroWord, code, zero, scale, value: (code - zero) * scale};
  }
  if (typeof module === 'object' && module.exports) module.exports = {unpack};
  if (typeof document === 'undefined') return;
  const root = document.getElementById('quant-unpack');
  if (!root) return;
  const get = name => root.querySelector('[data-unpack-' + name + ']');
  const select = root.querySelector('select');
  rows.forEach((_, i) => select.add(new Option(String(i), String(i))));
  const hex = n => n.toString(16).toUpperCase();
  const fields = [];
  let selected = 63;
  for (const word of [7, 8]) {
    const label = document.createElement('div');
    const row = document.createElement('div');
    row.className = 'qu-row';
    get('words').append(label, row);
    const buttons = [];
    for (let k = word * 8 + 7; k >= word * 8; k--) {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.k = k;
      button.addEventListener('click', () => { selected = k; render(); });
      row.append(button);
      buttons.push(button);
    }
    fields.push({label, buttons, word});
  }
  function setCell(cell, value, index) {
    const number = document.createElement('small');
    number.textContent = index;
    cell.replaceChildren(hex(value), number);
  }
  function render() {
    const j = Number(select.value), k = selected;
    const {group, zeroIndex, zeroWord, code, zero, scale, value} = unpack(j, k);
    for (const {label, buttons, word} of fields) {
      label.textContent = '权重编码 [' + j + ',' + word + '] · 输入特征 k';
      for (const button of buttons) {
        const index = Number(button.dataset.k);
        const digit = unpack(j, index).code;
        setCell(button, digit, index);
        button.setAttribute('aria-label', '输入特征 ' + index + '，权重编码 ' + hex(digit));
        button.setAttribute('aria-pressed', String(index === k));
      }
    }
    get('zero-label').textContent = '零点编码 [' + zeroIndex + ',' + group + '] · 输出通道 j';
    const zeroRow = get('zero');
    zeroRow.replaceChildren();
    for (let index = 8 * zeroIndex + 7; index >= 8 * zeroIndex; index--) {
      const cell = document.createElement('span');
      setCell(cell, nibble(zeroWord, index), index);
      if (index === j) cell.className = 'qu-mark';
      zeroRow.append(cell);
    }
    get('target').textContent = '输出 ' + j + ' · 输入 ' + k + ' · 第 ' + group + ' 组';
    get('shifts').textContent = '存权重的整数右移 ' + (4 * (k % 8)) + ' 位，存零点的整数右移 ' + (4 * (j % 8)) +
      ' 位，各取最低四位。尺度读 [' + j + ',' + group + ']。';
    get('result').textContent = '还原权重　(' + code + ' − ' + zero + ') × ' + scale + ' = ' + value;
  }
  select.addEventListener('change', render);
  render();
  get('controls').hidden = false;
})();
