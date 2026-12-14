const { test } = require('node:test');
const assert = require('node:assert/strict');
const { draw } = require('../dist/sampling-draw.js');

test('draws on a CDF boundary enter the interval on the right', () => {
  const counts = [0, 0, 0];
  for (let ticket = 0; ticket < 100; ticket++) counts[draw(1, 3, 1, ticket).index]++;
  assert.deepEqual(counts, [60, 30, 10]);
  assert.equal(draw(1, 3, 1, 60).index, 1);
  assert.equal(draw(1, 3, 1, 90).index, 2);
});

test('nucleus filtering uses probabilities after temperature and top-k', () => {
  assert.deepEqual(draw(1, 3, .75, 67).probabilities, [2 / 3, 1 / 3, 0]);
  assert.equal(draw(1, 3, .65, 95).index, 1);
  assert.equal(draw(1, 2, .65, 95).index, 0);
  assert.deepEqual(draw(.5, 3, .75, 95).probabilities, [1, 0, 0]);
  assert.deepEqual(draw(0, 3, 1, 99).probabilities, [1, 0, 0]);
});
