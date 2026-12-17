/* Logical intervals with explicit dependencies, not device measurements. */
(function () {
  'use strict';
  const profiles = {
    mooncake: {
      name: 'Mooncake',
      bulkRead: 'MooncakeBackend.get → batch_get_into_multi_buffers',
      bulkWrite: 'MooncakeBackend.put → batch_put_from_multi_buffers',
      openRead: 'BlockKeyDataPlane → batch_get_start → batch_get_session_start',
      openWrite: 'BlockKeyDataPlane → batch_put_start → batch_put_session_start',
      read: 'batch_copy_get → batch_get_into_multi_buffer_ranges',
      write: 'batch_copy_put → batch_put_from_multi_buffer_ranges',
      publish: 'batch_commit → batch_put_session_end',
      close: 'finish_sessions → batch_get_end → batch_get_session_end',
      addressing: '用同一个块键和本层在对象内的偏移、长度定位字节。'
    },
    memcache: {
      name: 'MemCache',
      bulkRead: 'MemcacheBackend.get → batch_get_into_layers · COPY_G2L',
      bulkWrite: 'MemcacheBackend.put → batch_put_from_layers · COPY_L2G',
      openRead: 'GvaDataPlane → batch_add_lease → batch_get_key_info',
      openWrite: 'GvaDataPlane → _alloc_gvas_for_save → batch_alloc',
      read: '_copy_gva_layers → batch_copy · G2L (1)',
      write: '_copy_gva_layers → batch_copy · L2G (0)',
      publish: 'batch_write_finish · WRITE_OK',
      close: 'get_finished → batch_remove_lease',
      addressing: '用池中全局虚拟地址（GVA）、本卡地址和本层字节数组织复制。'
    }
  };

  function timeline({ backend, layerwise, warm, slow, delayed = false }) {
    const api = profiles[backend];
    const unit = slow ? 3 : 1;
    const earlyTail = !warm && layerwise && backend === 'memcache';
    const events = [];
    const p = warm ? 'P1' : 'P0';
    const d = warm ? 'D1' : 'D0';
    const read = warm ? '读' : '写';
    function add(id, lane, start, duration, label, note, call, kind, bytes = 0) {
      const end = start + duration;
      events.push({ id, lane, start, end, label, note, call, kind, bytes });
      return end;
    }
    const query = layerwise && backend === 'memcache'
      ? 'MemCacheLayerwiseKVPoolScheduler.get_num_new_matched_tokens → _run_async_lookup'
      : 'get_num_new_matched_tokens → _lookup_external_hit_tokens';
    add('lookup', 'host', 0, 1, '查', warm
      ? '本地显存没有命中，池中连续命中 128 个位置。调度器已经知道能复用多长的前缀，KV 还没传回来。'
      : '没有前缀副本。P0 要计算 129 个位置，只有前 128 个构成可发布的完整块。', query, 'control');
    let prepare = warm ? '分配本地页，把对象键、目标地址和长度交给整块 GET。' : '为 129 个位置分配两页，记下本轮要保存的完整块。';
    if (layerwise) {
      prepare = backend === 'mooncake' ? '为完整块建立' + read + '会话。' :
        (warm ? '取得读租约和副本地址，避免复制期间读到被复用的空间。' : '为整块申请全局写入地址，地址可用时内容尚未发布。');
      prepare += api.addressing;
    }
    const prepared = add('prepare', 'host', 1, 1, '备', prepare,
      layerwise ? (warm ? api.openRead : api.openWrite) : 'bind_connector_metadata → KVPoolWorker', 'control');

    function transfer(id, start, layer) {
      const bulk = layer === null;
      const size = bulk ? 64 : 32;
      const label = bulk ? read + '整块' : read + layer;
      const note = bulk
        ? (warm ? '两层共 64 KiB 在同一次整块读取中交付。本例同步等待，第一层还不能开算。'
          : '后台线程等本轮设备写入事件，再提交覆盖两层的 64 KiB。这里把成功返回与发布都画在最后一格结束时。')
        : (warm ? '取回第 ' + layer + ' 层的 32 KiB。' + (layer === 0
          ? '本层完成后，P 才能使用这段历史。'
          : '计算流已到达允许预取的事件，复制可以与第 0 层计算重叠。')
          : '第 ' + layer + ' 层的写入事件满足后，发送线程才读取该层 32 KiB。' + (layer === 0
          ? '第一层写完，整块仍在写。' : '本层复制成功后还要发布。'));
      const call = bulk ? (warm ? api.bulkRead : api.bulkWrite) : (warm ? api.read : api.write);
      return add(id, 'store', start, size / 32 * unit, label, note, call, 'copy', size);
    }

    let firstReady = prepared;
    let secondReady = prepared;
    let prefetchStart = prepared;
    if (warm) {
      firstReady = transfer('get0', prepared, layerwise ? 0 : null);
      prefetchStart = layerwise && delayed
        ? add('queued', 'store', firstReady, 1, '排', '第 1 层已安排预取。这里假定计算流事件满足后，复制还要等 1 格才能取得传输资源，此时还没有复制第 1 层的 KV。',
          'LayerLoadTask.load_gate → 等待可用资源（教学假设）', 'wait')
        : firstReady;
      secondReady = layerwise ? transfer('get1', prefetchStart, 1) : firstReady;
      add('wait0', 'compute', prepared, firstReady - prepared, layerwise ? '等0' : '等整块',
        layerwise ? '第 0 层的历史 KV 还没到。即使第 1 层的预取任务已经排队，也要等第 0 层的计算流到达指定事件。' : '第 0 层须等整个 GET 成功。这里使用 load_async=false。',
        layerwise ? 'wait_for_layer_load → layer_load_finished_events[0]' : 'start_load_kv → m_store.get', 'wait');
    }
    function compute(layer, start) {
      const note = warm
        ? '利用本层 128 个旧位置，计算后缀 500 的 KV。' + (layer === 0 ? '本层输出的隐藏状态要交给第 1 层。' : '算完这一层，两层就都具备 129 个有效位置。')
        : '为 129 个位置算第 ' + layer + ' 层。' + (layerwise ? '该层写好后记录保存事件，后续读源页的线程等这个事件。' : '本次整块保存要等前向完成后再提交。');
      if (layer === 1 && earlyTail) {
        // This illustrative boundary is inside the final layer, after reshape_and_cache.
        return add('compute1', 'compute', start, 2, '算1',
          '末层先写本卡 KV。本例在这一层的两格之间触发提前保存。发送线程要等源数据可读，还得等上一笔写完。',
          'reshape_and_cache → attention_transfer_window → _submit_tail_save_at_attention', 'compute');
      }
      return add('compute' + layer, 'compute', start, 2, '算' + layer, note,
        layerwise ? 'wait_for_layer_load → Attention → save_kv_layer' : 'Attention → 本层后续计算', 'compute');
    }
    const firstDone = compute(0, firstReady);
    const secondStart = Math.max(firstDone, secondReady);
    if (secondStart > firstDone) {
      add('wait1', 'compute', firstDone, secondStart - firstDone, '等1',
        '第 0 层的隐藏状态已经交出，第 1 层旧 KV 还在路上。只等剩余的 ' + (secondStart - firstDone) + ' 格。',
        'wait_for_layer_load → layer_load_finished_events[1]', 'wait');
    }
    const forwardDone = compute(1, secondStart);
    let published = 0;
    if (!warm) {
      if (layerwise) {
        const written0 = transfer('put0', firstDone, 0);
        const tailReady = earlyTail ? secondStart + 1 : forwardDone;
        if (earlyTail) {
          add('enqueue', 'host', tailReady, 1, '提', '在末层 Attention 入口提交一次。' +
            (written0 > tailReady ? '写第 0 层还占着发送线程，末层得排队。' : '第 0 层已写完，末层复制可以和剩下的计算并行。'),
            '_submit_layer_save → sync_save_events[1].record → add_request', 'control');
        }
        const written1 = transfer('put1', Math.max(tailReady, written0), 1);
        published = add('commit', 'store', written1, 1, '发', '两层写入均成功，发布后其他请求才可命中整块。', api.publish, 'control');
      } else {
        published = transfer('put', forwardDone, null);
      }
    }
    const handoff = add('proxy', 'host', forwardDone, 1, '交', '代理把本次请求的源端点和页表信息交给 ' + d + '。直接拉取依赖 P 的源页就绪，池中副本有自己的发布条件。',
      'request_finished → kv_transfer_params → Proxy', 'control');
    const received = add('pd', 'pd', handoff, 2, '拉页', d + ' 发起 READ。两层各传两页，共 128 KiB。每层第二页只有一个位置有效。传完才能确认本次 PD 读取结束。',
      'MooncakeConnectorV1 → batch_transfer_sync_read', 'pd', 128);
    add('decode', 'decode', received, 1, '算', d + ' 收齐两页。本例满命中后进度从 129 退到 128，重算最后一个输入 ' + (warm ? '500' : '100') + ' 来取得 logits。',
      'get_transfer_results → 恢复调度 → 重算最后一个位置', 'compute');
    const end = Math.max(received + 1, published);
    // Warm: overlap GET1 with compute0. Cold: count only PUT0 vs compute1.
    // MemCache's early tail PUT1, if any, is explained separately.
    const hidden = !layerwise ? 0 : warm
      ? Math.max(0, Math.min(firstDone, secondReady) - prefetchStart)
      : Math.min(2, unit);
    return { events, end, published, received, firstReady, secondReady, secondStart, forwardDone, hidden, earlyTail, p, d, api, warm, layerwise };
  }

  function at(plan, tick) {
    const complete = plan.events.filter(event => event.end <= tick);
    const active = plan.events.filter(event => event.start <= tick && tick < event.end);
    const completedSize = lane => complete.filter(event => event.lane === lane).reduce((sum, event) => sum + event.bytes, 0);
    return { active, storeKiB: completedSize('store'), pdKiB: completedSize('pd'),
      readable: plan.warm || tick >= plan.published, canDecode: tick >= plan.received };
  }

  // Separate contract: LayerwisePoolConnector, two independent TP shards.
  // Times are illustrative. Each per-shard count excludes control messages.
  function handoffTimeline({ layerwise, tokens, lag, local = false, background = true }) {
    const events = [];
    const tail = tokens - 128;
    const missing = Math.max(0, tokens - 1 - (local ? 128 : 0));
    const readTail = missing > 0 && tokens - 1 > 128;
    const saved = 65536 + tail * 512;
    const fetched = (local ? 0 : 65536) + (readTail ? tail * 512 : 0);
    const description = !missing ? '本地已有全部所需历史，跳过 GET'
      : local ? '只读含两个位置的尾块' : readTail ? '读完整块和尾块' : '只读完整块，跳过只含一个位置的尾块';
    function add(id, lane, start, end, label, note, call, kind) {
      events.push({ id, lane, start, end, label, note, call, kind });
    }
    for (let i = 0; i < 2; i++) {
      add('layer' + i, 'p', i * 2, i * 2 + 2, '算' + i,
        '两个 P 分片分别计算本分片的第 ' + i + ' 层。' + (layerwise
          ? '这层算完就提交它在完整块和尾块中的片段。' : '两层算完才复制完整块和尾块。'),
        layerwise ? 'save_kv_layer → PoolPDWorker.save_layer → SharedPoolTransfer.save_layer' : 'Attention → 返回本层输出', 'compute');
    }
    const published = layerwise ? 7 : 9;
    if (layerwise) {
      for (let i = 0; i < 2; i++) {
        add('send' + i, 'store', 2 + i * 2, 4 + i * 2, '写' + i,
          '发送线程等设备事件，再复制第 ' + i + ' 层。每个分片含完整页 32768 B 和尾部 ' + tail * 256 + ' B。',
          'StoreLayerTask → 本层范围复制', 'copy');
      }
      add('publish', 'store', 6, published, '发', '发送队列已排空。逐个确认完整块和尾块的写入，全部成功后才可交接。',
        'finish_step → io.finish → 尾块 io.finish', 'control');
    } else {
      add('full', 'store', 4, 7, '整块', '等本轮源数据就绪，各分片复制并发布自己的完整块。还需完成尾块。',
        'SharedPoolTransfer.finish_step → io.copy → io.finish', 'copy');
      add('tail', 'store', 7, published, '尾块', 'P 发布含 ' + tail + ' 个位置的尾块。即使 D 会跳过只含一个位置的尾块，P 在这里仍会写它。',
        'PoolPDWorker.finish → io.copy → io.finish', 'copy');
    }
    add('wait-p', 'p', 4, published, '等发布', 'P 的前向计算已结束，收尾还要等' +
      (layerwise ? '发送队列排空和全部发布成功。' : '整块与尾部依次复制、发布。'),
      'wait_for_save → PoolPDWorker.finish', 'wait');
    const start = published + 1;
    add('proxy', 'control', published, start, '交', '代理转交协议、长度和交接标识。D 用本地布局重建对象键。',
      'PoolPDScheduler.request_finished → kv_transfer_params', 'control');
    const readyA = missing ? start + 2 : start;
    const readyB = readyA + (missing && lag ? 2 : 0);
    if (missing) {
      for (const [lane, end] of [['A', readyA], ['B', readyB]]) {
        add('get' + lane, lane, start, end, readTail && !local ? '两件' : '一件',
          'D 分片 ' + lane + ' ' + description + '，共 ' + fetched + ' B。整次读取成功返回后再报完成。',
          'start_load → ' + (background ? 'receiver.submit → ' : '') + '_restore → _plans → backend.get → take_results', 'copy');
      }
      if (background) {
        add('others', 'other', start, readyA, '可算', '若已有就绪请求，D 可以在后台接收期间继续为它们计算。这一行只示意可用的机会。',
          'background_pd_receive=true → receiver.submit', 'compute');
      } else {
        add('blocking', 'other', start, readyB, '等读', 'D 的两个执行线程各自直接进入读取。假设下一批也需要两片，较慢的线程返回前不能由两端一起提交这批工作。已提交的设备工作仍可进行。',
          'background_pd_receive=false → start_load → _restore', 'wait');
      }
      add('wait-d', 'd', start, readyB, '等待', 'D 必须等两个分片都接收成功，才能为本次请求执行前向计算。',
        'WAITING_FOR_REMOTE_KVS → 汇总 finished_recving', 'wait');
    }
    add('resume', 'd', readyB, readyB + 1, '算',
      (missing ? '' : 'D 已在本地命中 128 个位置，跳过接收，只处理交接引用。') +
      '新请求以 ' + (tokens - 1) + ' 个位置为历史，重算位置 ' + (tokens - 1) + '，得到用于采样的 logits。',
      missing ? 'Scheduler → 模型前向' : 'count=0 → releases → _release_handoff · 本地前向', 'compute');
    return { events, end: readyB + 1, readyA, readyB, published, saved, fetched, readTail, tokens, layerwise, local, background, missing, description };
  }

  function handoffAt(plan, tick) {
    const ranks = Number(tick >= plan.readyA) + Number(tick >= plan.readyB);
    return { active: plan.events.filter(e => e.start <= tick && tick < e.end),
      published: tick >= plan.published, ranks, canRun: ranks === 2, received: ranks * plan.fetched };
  }

  const model = { timeline, at, handoffTimeline, handoffAt };
  if (typeof module === 'object' && module.exports) module.exports = model;
  if (typeof window !== 'undefined') window.PoolTimeline = model;
})();
