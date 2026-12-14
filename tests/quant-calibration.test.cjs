const {test} = require('node:test');
const assert = require('node:assert/strict');
const {calibrate, roundEven} = require('../dist/quant-calibration.js');

test('对称的正负半整点都就近取偶', () => {
  assert.deepEqual([12.5, 13.5, -12.5, -13.5, -6.4].map(roundEven), [12, 14, -12, -14, -6]);
});

test('复算 PyTorch 观察器的四种校准与部署组合', () => {
  const examples = [
    ['a', 'a', 0.01, [127, -64], [127, -64], 0.475, 0],
    ['a', 'b', 0.01, [1270, -64], [127, -64], 0.475, -5.715],
    ['ab', 'a', 0.10, [13, -6], [13, -6], 0.500, 0.025],
    ['ab', 'b', 0.10, [127, -6], [127, -6], 6.200, 0.010],
  ];
  for (const [sample, input, scale, rounded, codes, output, error] of examples) {
    const s = calibrate(sample, input);
    assert.ok(Math.abs(s.scale - scale) < 1e-7);
    assert.deepEqual(s.rounded, rounded);
    assert.deepEqual(s.codes, codes);
    assert.ok(Math.abs(s.output - output) < 1e-6);
    assert.ok(Math.abs(s.error - error) < 1e-6);
  }
});
