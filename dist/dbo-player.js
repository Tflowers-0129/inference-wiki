(function () {
  'use strict';

  function schedule(gemm, secondDispatch = 4) {
    if (gemm !== 7 && gemm !== 10) throw new RangeError('每个微批的矩阵乘用时须为 7 格或 10 格');

    if (secondDispatch !== 4 && secondDispatch !== 9) throw new RangeError('微批 1 的分发须为 4 格或 9 格');
    const events = [];
    function add(group, stage, batch, start, duration) {
      const end = start + duration;
      events.push({group, stage, batch, start, end, lane: stage === 'G' ? '计算' : '通信'});
      return end;
    }
    const wholeDispatch = add('整批', 'D', '', 0, 8);
    const wholeGemm = add('整批', 'G', '', wholeDispatch, 12);
    const wholeEnd = add('整批', 'C', '', wholeGemm, 6);

    const dispatch0 = add('拆批', 'D', '0', 0, 4);
    const dispatch1 = add('拆批', 'D', '1', dispatch0, secondDispatch);
    const gemm0 = add('拆批', 'G', '0', dispatch0, gemm);
    const gemm1 = add('拆批', 'G', '1', Math.max(dispatch1, gemm0), gemm);
    const combine0 = add('拆批', 'C', '0', Math.max(gemm0, dispatch1), 3);
    const splitEnd = add('拆批', 'C', '1', Math.max(gemm1, combine0), 3);

    const points = [...new Set(events.flatMap(event => [event.start, event.end]))].sort((a, b) => a - b);
    const exposed = Math.max(0, dispatch1 - gemm0);
    const covered = secondDispatch - 4 - exposed;
    return {events, points, wholeEnd, splitEnd, exposed, covered};
  }

  function describe(schedule, group, time) {
    const names = {D: '分发', G: '专家计算', C: '结果回传'};
    const current = schedule.events.filter(e => e.group === group && e.start <= time && time < e.end);
    const end = group === '整批' ? schedule.wholeEnd : schedule.splitEnd;
    if (time >= end) return '四行的专家结果已全部返回（第 ' + end + ' 格）。';
    const active = current.map(e => (e.batch ? '微批 ' + e.batch + ' 的' : '') +
      names[e.stage] + ' [' + e.start + ',' + e.end + ')');
    if (group === '整批') return active[0] + '。';
    if (active.length === 2) return active.join('，同时进行') + '。';
    const event = current[0];
    const reason = {
      D: event.batch === '0' ? '计算轨道等第一批专家输入。' :
        'G0 已完成。G1 还在等输入，C0 也要等 D1 用完通信轨道。',
      G: event.batch === '0' ? '两批均已分发，通信轨道等第一批计算完。' : '第 0 批已回传，通信轨道等第 1 批计算完。',
      C: '两批计算均已完成，最后一批回传结束后四行才全部就绪。'
    };
    return active[0] + '。' + reason[event.stage];
  }

  if (typeof module !== 'undefined' && module.exports) module.exports = {schedule, describe};
  if (typeof document === 'undefined') return;
  const root = document.getElementById('dbo-player');
  if (!root) return;
  const get = name => root.querySelector('[data-dbo-' + name + ']');
  const chart = get('chart');
  const select = get('duration');
  const dispatch = get('dispatch');
  const prev = get('prev');
  const next = get('next');
  const play = get('play');
  const limit = 27;
  let plan = schedule(Number(select.value), Number(dispatch.value));
  let step = 0;
  let timer = null;

  function element(tag, className, text) {
    const node = document.createElement(tag);
    node.className = className;
    if (text) node.textContent = text;
    return node;
  }

  function drawChart() {
    chart.replaceChildren();
    const ticks = element('div', 'dbo-axis');
    for (const t of [0, 4, 8, 12, 16, 20, 24, 27]) {
      const tick = element('span', 'dbo-tick', String(t));
      tick.style.left = (100 * t / limit) + '%';
      ticks.append(tick);
    }
    chart.append(element('span', 'dbo-unit', '格'), ticks);
    for (const group of ['整批', '拆批']) {
      for (const lane of ['通信', '计算']) {
        chart.append(element('span', 'dbo-label', group + ' · ' + lane));
        const track = element('div', 'dbo-track');
        for (const e of plan.events.filter(e => e.group === group && e.lane === lane)) {
          const label = e.stage + e.batch;
          const bar = element('span', 'dbo-bar dbo-' + e.stage);
          bar.append(element('span', 'dbo-bar-text', label));
          bar.setAttribute('aria-label', group + lane + ' ' + label + ' 第' + e.start + '至' + e.end + '格');
          bar.dataset.start = e.start;
          bar.dataset.end = e.end;
          bar.style.left = (100 * e.start / limit) + '%';
          bar.style.width = (100 * (e.end - e.start) / limit) + '%';
          track.append(bar);
        }
        track.append(element('span', 'dbo-marker'));
        chart.append(track);
      }
    }
  }
  function render() {
    const t = plan.points[step];
    chart.style.setProperty('--dbo-position', (100 * t / limit) + '%');
    for (const bar of chart.querySelectorAll('.dbo-bar')) {
      bar.classList.toggle('dbo-current', Number(bar.dataset.start) <= t && t < Number(bar.dataset.end));
    }
    get('time').textContent = '第 ' + t + ' 格';
    get('whole').textContent = '整批　' + describe(plan, '整批', t);
    get('split').textContent = '拆批　' + describe(plan, '拆批', t);
    get('delay').textContent = plan.exposed + plan.covered
      ? 'D1 多用 5 格，G0 覆盖其中 ' + plan.covered + ' 格，两批结果全部返回的时间推迟 ' + plan.exposed + ' 格。'
      : '拆批后，第 ' + plan.splitEnd + ' 格两批全部就绪。把 D1 调到 9 格，看看这个时点怎么变。';
    prev.disabled = step === 0;
    next.disabled = step === plan.points.length - 1;
    play.textContent = timer ? '暂停' : next.disabled ? '重播' : '播放';
  }
  function stop() {
    clearInterval(timer);
    timer = null;
  }
  function move(delta) {
    stop();
    step = Math.max(0, Math.min(plan.points.length - 1, step + delta));
    render();
  }
  function updateSchedule() {
    stop();
    plan = schedule(Number(select.value), Number(dispatch.value));
    step = 0;
    drawChart();
    render();
  }
  select.addEventListener('change', updateSchedule);
  dispatch.addEventListener('change', updateSchedule);
  prev.addEventListener('click', () => move(-1));
  next.addEventListener('click', () => move(1));
  play.addEventListener('click', () => {
    if (timer) {
      stop();
    } else {
      if (step === plan.points.length - 1) step = 0;
      timer = setInterval(() => {
        step += 1;
        if (step === plan.points.length - 1) stop();
        render();
      }, 1800);
    }
    render();
  });
  document.addEventListener('visibilitychange', () => {
    if (document.hidden && timer) { stop(); render(); }
  });
  drawChart();
  render();
  get('fallback').hidden = true;
  get('interactive').hidden = false;
})();
