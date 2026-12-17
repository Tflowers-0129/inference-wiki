(function () {
  'use strict';
  // Fixed GPT-2 IDs for one ordinary request. No tokenizer or server is run in the browser.
  const endings = {
    text: [8575, 'ND'], include: [8575, 'ND'], eos: [50256, 'EOS'],
    length: [30, '?'], both: [8575, 'ND']
  };
  function trace(ending) {
    if (!Object.hasOwn(endings, ending)) throw new RangeError('未知停止条件');
    const tokens = [[11380, 'OK'], [36, 'E'], endings[ending]];
    const include = ending === 'include';
    const cap = ending === 'length' || ending === 'both' ? 3 : 8;
    const ids = [], log = [], frames = [];
    let written = 0, decoded = '', screen = '', held = '', pending = '';
    let reason = null, stop = null;
    function frame(title, note) {
      frames.push({title, note, ids: ids.slice(), written, decoded, screen, held, pending,
        reason, stop, log: log.slice()});
    }
    frame('等待首轮前向', '前两轮固定选 OK 和 E。' + (include ? '匹配 END 时保留它，运行时不用暂存字符。' :
      '匹配 END 时隐去它，运行中保留最后两个字符。') + '本次最多生成 ' + cap + ' 个 ID。');
    tokens.forEach(([id, label], i) => {
      const round = '第 ' + (i + 1) + ' 轮 · ';
      written = 5 + i;
      ids.push({id, label});
      const input = i === 0 ? '位置 0～4 的提示词' : '位置 ' + (4 + i) + ' 的 ' + tokens[i - 1][1];
      const scheduler = id === 50256 ? 'stop' : ids.length === cap ? 'length' : null;
      reason = scheduler;
      frame(round + '采样', '读入' + input + '，选中位置 ' + written + ' 的 ' + label + '（' + id + '）。' +
        (scheduler ? '调度器已标记 ' + scheduler + '，输出端还要检查文本。' : '解码器还没处理这个 ID。'));
      const raw = decoded + (id === 50256 ? '' : label);
      const offset = raw.indexOf('END');
      let why;
      if (offset >= 0) {
        stop = 'END';
        reason = 'stop';
        decoded = raw.slice(0, offset + (include ? stop.length : 0));
        why = '在 ' + raw + ' 的字符偏移 ' + offset + ' 匹配 END，' + (include ? '保留' : '截去') +
          '停止串。' + (scheduler ? '输出端把 length 改为 stop。' : '输出端标记 stop。');
      } else {
        decoded = raw;
        if (scheduler === 'length') why = '本轮解出问号，已达到长度上限。结束时一并发出暂存的字符。';
        else if (scheduler === 'stop') why = 'EOS 占一个输出 ID，不增加字符。结束时发出暂存的 KE。';
        else why = include ? '停止串也允许显示，不必暂存最后两个字符。' : '先暂存最后两个字符，等下一轮再检查是否拼出了 END。';
      }
      const boundary = reason || include ? decoded.length : Math.max(0, decoded.length - 2);
      pending = decoded.slice(screen.length, boundary);
      held = decoded.slice(boundary);
      frame(round + '解码', why + ' 从偏移 ' + screen.length + ' 取到 ' + boundary + '（不含）。');
      const delta = pending;
      screen += delta;
      pending = '';
      log.push({text: delta, finish_reason: reason});
      frame(round + '发送', delta === '' ? '本次有 ID，text 却为空。客户端收到一个事件，屏幕还没有字。' :
        '客户端只追加 ' + delta + '。' + (reason ? '这一条带结束原因 ' + reason + '，随后还有用量与流结束标记。' : '下一轮模型读取的是本轮选中的 ID。'));
    });
    log.push({completion_tokens: ids.length});
    frame('发送 usage', '模型共选出三个输出 ID。即使最后一个 ID 没有对应的可见文字，它仍计入 completion_tokens。');
    log.push('[DONE]');
    frame('流结束', '客户端拼出了 ' + screen + '。前面一共三次前向，最后一份 KV 写到位置 6。这里省略结束后的资源回收。');
    return frames;
  }
  if (typeof module === 'object' && module.exports) module.exports = {trace};
  if (typeof document === 'undefined') return;
  const root = document.getElementById('sampling-stream');
  if (!root) return;
  const get = key => root.querySelector('[data-ss-' + key + ']');
  const select = root.querySelector('select');
  const readout = root.querySelector('[data-readout]');
  let frames = trace(select.value);
  function node(tag, text) {
    const element = document.createElement(tag);
    element.textContent = text;
    return element;
  }
  function render(step) {
    const f = frames[step];
    get('heading').textContent = f.title;
    root.querySelector('[data-step-seek]').setAttribute('aria-valuetext', f.title);
    const positions = get('positions');
    positions.replaceChildren();
    for (const start of [0,5,6,7]) {
      const token = f.ids[start - 5];
      const label = start === 0 ? '提示词' : (token ? token.label : '—');
      const box = node('div','');
      box.dataset.state = start < f.written ? 'written' : token ? 'sampled' : 'empty';
      box.append(node('span', '位置 ' + (start || '0～4')), node('b', label),
        node('small', token ? token.id : start === 0 ? '5 个 ID' : '待采样'));
      positions.append(box);
    }
    for (const [key, value] of Object.entries({text:f.decoded, held:f.held, pending:f.pending, screen:f.screen})) {
      get(key).textContent = value || '空';
    }
    const records = f.log.map((item, i) => {
      if (typeof item === 'string') return item;
      if ('completion_tokens' in item) return 'usage · completion_tokens=' + item.completion_tokens;
      return (i + 1) + ' · text="' + item.text + '" · finish_reason=' + item.finish_reason;
    });
    get('log').replaceChildren(...(records.length ? records : ['等待首个 SSE 事件']).map(line => node('div', line)));
    readout.textContent = f.title + '。' + f.note;
  }
  const reset = window.WikiSteps.mount(root, () => frames.length - 1, render);
  select.addEventListener('change', () => { frames = trace(select.value); reset(); });
})();
