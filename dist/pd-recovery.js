(function () {
  'use strict';

  const promptLength = 385;
  const blockSize = 128;
  const pageTable = [7, 2, 9, 4];
  const modes = {
    whole: { name: '四页任务失败', invalid: pageTable, report: '2/2，报告四个坏块' },
    fail: { name: '四页任务失败，终止请求', invalid: pageTable, report: '2/2，报告四个坏块' },
    partial: { name: '只报告坏块 2（对照）', invalid: [2], report: '2/2，只报告块 2' },
    success: { name: '两份 READ 都成功', invalid: [], report: '2/2，读取成功' },
    cancel: { name: '收到第一份通知后取消', invalid: [], report: '2/2，读写已结束' },
  };

  function recoveryPath(mode) {
    const config = modes[mode];
    const cancelled = mode === 'cancel';
    const failed = mode === 'fail';
    const firstBad = pageTable.findIndex(id => config.invalid.includes(id));
    const valid = cancelled ? null : firstBad === -1 ? promptLength : firstBad * blockSize;
    // Full prompt hits replay one token to produce logits, even when all pages arrived.
    const start = cancelled || failed ? null : Math.min(valid, promptLength - 1);
    const chunks = [];
    if (start !== null) {
      for (let pos = start; pos < promptLength; pos += blockSize) {
        chunks.push(Math.min(blockSize, promptLength - pos));
      }
    }
    const local = start === null ? '终止，无前向' : '从位置 ' + start + (firstBad === -1 ? ' 重算' : ' 补算');
    const allocation = { whole: '归还原四页', partial: '保留 128 位置前缀', success: '进度从 385 退到 384', cancel: '归还目标页', fail: '失败，清理目标页' };
    const lanes = [
      ['保留引用', '只到一份 DONE', '两份 DONE', '可归还', '无需再读 P'],
      ['0/2 完成', '1/2 完成', config.report, '任务已结束', start === null ? '无新读取' : '本地计算'],
      ['预留四页', cancelled ? '已取消，保留目标页' : '等待接收', cancelled ? '处理完成通知' : '处理完成及错误', allocation[mode], local],
    ];
    const wait = cancelled
      ? '客户端此时取消。D 标记请求结束，另一个 rank 的 READ 仍可能写入，目标页暂时保留。'
      : '整条请求仍缺一份完成通知。D 本轮没有可交给 Attention 的远端前缀。';
    const errors = {
      fail: '和重算场景一样，第二个 rank 的任务失败，7、2、9、4 都登记无效。此时能确认的是没有连续的有效前缀。',
      whole: '第二个 rank 的任务抛错，本次任务涉及的 7、2、9、4 全部登记无效。第一个坏块就在页表下标 0，可保留 0 个位置。',
      partial: '给调度器的无效集合只有 {2}。块 2 在页表下标 1，于是连续有效长度截到 1×128=128。后面的块 9、4 不能越过缺口。',
      success: '两份 READ 都成功，四页合起来覆盖 385 个位置。D 可以处理该请求的完成通知。',
      cancel: '最后一个接收任务已结束，D 可处理已终止请求的完成通知。',
    };
    const releases = {
      fail: '失败策略为 fail。D 把受影响的请求标为 FINISHED_ERROR，走结束和清理路径，不再安排补算。',
      whole: 'D 没有有效前缀，归还原来四页。再次调度时从位置 0 重新取得空间。',
      partial: 'D 保留 128 个有效位置，从位置 128 开始本地补算。',
      success: 'D 已取得 385 个位置的 KV。要得到最后一个输入位置的 logits，普通 Attention 路径把本地计算进度从 385 退到 384。',
      cancel: 'D 的 Scheduler 发现请求已结束，将目标页交还分配器。',
    };
    const end = failed ? '该请求以错误结束。本例的引擎输出中 new_token_ids 为空。若改成 recompute，同样四个坏块会让 D 从 0 补算。'
      : cancelled ? 'D 不再为这条请求运行前向，也没有发给客户端的输出。'
      : 'D 从位置 ' + start + ' 起还要算 ' + (promptLength - start) + ' 个输入。按预算依次算 ' +
        chunks.join('、') + ' 个。末轮处理位置 384，为位置 385 采样。';
    const notes = [
      'D 已分配四个目标页。385 是预计能加载的位置数，接收完成前不能拿它作为可读取的 KV 长度。本次失败策略为 ' + (failed ? 'fail。' : 'recompute。'),
      '第一个 rank 读完自己的 KV，发出 DONE。' + wait,
      errors[mode] + ' 在本演示中两份 DONE 此时也到达 P；DONE 表示读取任务已结束。',
      releases[mode] + ' P 独立收齐本端 finished_sending，允许释放源页引用。',
      end,
    ];
    return { name: config.name, valid, start, chunks, lanes, notes };
  }

  if (typeof module === 'object' && module.exports) module.exports = { recoveryPath };
  if (typeof document === 'undefined') return;
  const root = document.getElementById('pd-recovery');
  if (!root) return;
  const mode = root.querySelector('[data-recover-mode]');
  const previous = root.querySelector('[data-recover-prev]');
  const next = root.querySelector('[data-recover-next]');
  const table = root.querySelector('table');
  let step = 0;

  function render() {
    const path = recoveryPath(mode.value);
    table.caption.textContent = path.name + '。横向是教学事件顺序。';
    const headings = table.tHead.rows[0].cells;
    for (let index = 0; index < path.notes.length; index++) {
      headings[index + 1].classList.toggle('recover-current', index === step);
    }
    [...table.tBodies[0].rows].forEach((row, lane) => {
      path.lanes[lane].forEach((status, index) => {
        const cell = row.cells[index + 1];
        cell.classList.toggle('recover-current', index === step);
        cell.textContent = index > step ? '待推进' : status;
      });
    });
    const phase = headings[step + 1].textContent;
    root.querySelector('[data-recover-state]').textContent = '第 ' + (step + 1) + '/5 步 · ' + phase + '。' + path.notes[step];
    previous.disabled = step === 0;
    next.disabled = step === path.notes.length - 1;
  }

  mode.addEventListener('change', () => { step = 0; render(); });
  previous.addEventListener('click', () => { step--; render(); });
  next.addEventListener('click', () => { step++; render(); });
  render();
  root.classList.add('recover-interactive');
  root.querySelector('[data-recover-controls]').hidden = false;
})();
