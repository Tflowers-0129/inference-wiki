const test = require('node:test');
const assert = require('node:assert/strict');
const { compareRoutes } = require('../dist/pool-routing.js');

test('the same request can finish first on any of the three P instances', () => {
  for (const [wait, get, winner, totals] of [
    [18, 8, 'P1', [25, 19, 22]],
    [5, 8, 'P0', [12, 19, 22]],
    [18, 12, 'P2', [25, 23, 22]],
  ]) {
    const result = compareRoutes(wait, get);
    assert.deepEqual(result.winners.map(route => route.name), [winner]);
    assert.deepEqual(result.routes.map(route => route.total), totals);
  }
});

test('all routes tied for first remain visible at each crossover', () => {
  for (const [wait, get, winners, next] of [
    [10, 6, ['P0', 'P1'], 22],
    [15, 12, ['P0', 'P2'], 23],
    [18, 11, ['P1', 'P2'], 25],
    [15, 11, ['P0', 'P1', 'P2'], null],
  ]) {
    const result = compareRoutes(wait, get);
    assert.deepEqual(result.winners.map(route => route.name), winners);
    assert.equal(result.next, next);
  }
});
