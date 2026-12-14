const test = require('node:test');
const assert = require('node:assert/strict');
const { samplePosition, sampleTarget } = require('../dist/rejection-lab.js');

test('default path proposes d3, rejects it and corrects to x', () => {
  assert.deepEqual(samplePosition(36, 48, 12), { proposal: 'd3', accepted: false, output: 'x' });
});

test('proposal, decision, and correction use half-open bins at each boundary', () => {
  assert.deepEqual(samplePosition(44, 39, 59), { proposal: 'd3', accepted: true, output: 'd3' });
  assert.deepEqual(samplePosition(44, 40, 19), { proposal: 'd3', accepted: false, output: 'x' });
  assert.deepEqual(samplePosition(44, 40, 20), { proposal: 'd3', accepted: false, output: 'y' });
  assert.deepEqual(samplePosition(45, 59, 59), { proposal: 'x', accepted: true, output: 'x' });
  assert.deepEqual(samplePosition(59, 0, 0), { proposal: 'x', accepted: true, output: 'x' });
  assert.deepEqual([0, 29, 30, 49, 50, 59].map(sampleTarget), ['d3', 'd3', 'x', 'x', 'y', 'y']);
});

test('all equally weighted triples give exactly the direct Target distribution', () => {
  const direct = { d3: 0, x: 0, y: 0 };
  const accept = { d3: 0, x: 0, y: 0 };
  const correct = { d3: 0, x: 0, y: 0 };
  for (let d = 0; d < 60; d++) {
    direct[sampleTarget(d)]++;
    for (let a = 0; a < 60; a++) {
      for (let r = 0; r < 60; r++) {
        const { accepted, output } = samplePosition(d, a, r);
        (accepted ? accept : correct)[output]++;
      }
    }
  }
  // Of each twelve units of probability, nine pass and three are redistributed.
  const unit = 60 ** 3 / 12;
  assert.deepEqual(accept, { d3: 6 * unit, x: 3 * unit, y: 0 });
  assert.deepEqual(correct, { d3: 0, x: unit, y: 2 * unit });
  for (const token of Object.keys(direct)) {
    assert.equal(accept[token] + correct[token], direct[token] * 60 ** 2);
  }
});
