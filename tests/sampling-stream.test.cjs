const test = require('node:test');
const assert = require('node:assert/strict');
const {trace} = require('../dist/sampling-stream.js');

for (const [ending, lastId, deltas, reason] of [
  ['text', 8575, ['', 'O', 'K'], 'stop'],
  ['include', 8575, ['OK', 'E', 'ND'], 'stop'],
  ['eos', 50256, ['', 'O', 'KE'], 'stop'],
  ['length', 30, ['', 'O', 'KE?'], 'length'],
  ['both', 8575, ['', 'O', 'K'], 'stop']
]) {
  test('ordinary completion events and KV boundary · ' + ending, () => {
    const frames = trace(ending);
    assert.equal(frames.length, 12);
    assert.equal(frames[0].written, 0);
    assert.deepEqual(frames[0].ids, []);
    for (let i=0; i<3; i++) {
      const [sample, decode, sent] = frames.slice(1+3*i, 4+3*i);
      for (const f of [sample, decode, sent]) {
        assert.equal(f.written, 5 + i);
        assert.deepEqual(f.ids.map(t => t.id), [11380,36,lastId].slice(0,i+1));
        assert.equal(f.screen + f.pending + f.held, f.decoded);
      }
      assert.equal(sample.screen, decode.screen);
      assert.equal(decode.pending, deltas[i]);
      assert.equal(sent.screen, deltas.slice(0,i+1).join(''));
      assert.equal(sent.log.length, i+1);
      assert.deepEqual(sent.log[i], {text:deltas[i], finish_reason:i === 2 ? reason : null});
    }
    assert.equal(frames[7].reason, ending === 'both' || ending === 'length' ? 'length' : ending === 'eos' ? 'stop' : null);
    const last = frames.at(-1);
    assert.equal(last.stop, lastId === 8575 ? 'END' : null);
    assert.equal(last.held, '');
    assert.deepEqual(last.log.slice(3), [{completion_tokens:3}, '[DONE]']);
    assert.equal(last.written,7);
  });
}
test('a first event can have an ID with all text buffered', () => {
  const f = trace('text');
  assert.equal(f[3].held, 'OK');
  assert.equal(f[6].held, 'KE');
  assert.deepEqual(f[3].log, [{text:'', finish_reason:null}]);
  assert.equal(f[8].pending,'K');
  assert.throws(() => trace('unknown'), RangeError);
});
