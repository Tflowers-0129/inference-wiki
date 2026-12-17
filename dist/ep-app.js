(function () {
  'use strict';
  const M = window.EPCommunicationModel;
  const byId = id => document.getElementById(id);
  const lab = byId('ep-lab');
  if (!M || !lab) return;
  const locality = byId('ep-locality');
  const sendRule = byId('ep-send-rule');
  const nodeLayout = byId('ep-node-layout');
  const source = byId('ep-source');
  function payload(bytes) { return `${bytes / 1024} KiB`; }
  function matrixTable(title, data, label, selected = -1) {
    const crossNode = M.crossNodeCopies(data, nodeLayout.value);
    const head = Array.from({length: M.RANKS}, (_, rank) => `<th scope="col">目标 <span>${rank}</span></th>`).join('');
    const rows = data.matrix.map((row, rank) => {
      const cells = row.map((value, destination) => {
        const classes = [rank === destination && 'ep-local',rank === selected && 'ep-sending',
          destination === selected && 'ep-receiving'].filter(Boolean).join(' ');
        return `<td class="${classes}">${value}</td>`;
      }).join('');
      return `<tr><th scope="row">源 ${rank}</th>${cells}</tr>`;
    }).join('');
    return `<section class="ep-matrix"><h5>${title}</h5><div class="ep-table-scroll"><table aria-label="${label}"><thead><tr><th scope="col">激活份数</th>${head}</tr></thead><tbody>${rows}</tbody></table></div><p><strong>${data.remoteCopies}</strong> 份远端激活 · <strong>${payload(data.payloadBytes)}</strong><br>同机其他卡 ${data.remoteCopies - crossNode} 份，跨机 ${crossNode} 份（${payload(crossNode * M.HIDDEN_SIZE * M.BYTES_PER_ELEMENT)}）<br>对角线上的数据都在本地使用，共 ${data.localCopies} 份</p></section>`;
  }
  function render() {
    const result = M.compare(locality.value);
    const perExpert = sendRule.value === 'expert';
    const directed = perExpert ? result.perExpert : result.routed;
    const rule = perExpert ? '按专家展开' : '按目标 rank 去重';
    byId('ep-scenario').textContent = M.SCENARIOS[result.scenario].description;
    byId('ep-metrics').innerHTML = [
      ['真实输入', `${result.tokenCount} token`, '每 rank 十个'],
      ['有效专家任务', `${result.assignments} 次`, `rank 0～3：${result.rankTasks.join(' / ')}`],
      ['AllGather 远端副本', `${result.allGather.remoteCopies} 份`, payload(result.allGather.payloadBytes)],
      [`${rule}的远端副本`, `${directed.remoteCopies} 份`, payload(directed.payloadBytes)]
    ].map(([label, value, detail]) => `<div><span>${label}</span><strong>${value}</strong><small>${detail}</small></div>`).join('');
    byId('ep-matrices').innerHTML = matrixTable('AllGather：每个 rank 获得全部输入', result.allGather, 'AllGather 源到目标激活副本矩阵') + matrixTable(`定向路由 · ${rule}`, directed, `${rule}的激活副本矩阵`, Number(source.value));
    byId('ep-ledger').textContent = `本地专家任务 ${result.localTasks} ＋远端专家任务 ${result.remoteTasks} ＝ ${result.assignments}。激活${rule}后，远端数据量 ＝ ${directed.remoteCopies} × 4096 × 2 ＝ ${directed.payloadBytes.toLocaleString('en-US')} B。`;
    const rank = Number(source.value);
    const split = M.exchangeForRank(result, rank, perExpert);
    const sentLabel = perExpert ? '按目标读一行，input_splits' : '按目标读一行，去重后送出';
    const recvLabel = perExpert ? '按来源读一列，output_splits' : '按来源读一列，去重后接收';
    byId('ep-rank-splits').textContent = sentLabel + ' = [' + split.send.join(', ') + ']。' +
      recvLabel + ' = [' + split.receive.join(', ') + ']。共收到 ' + split.received +
      ' 行，其中 ' + split.fromPeers + ' 行来自其他卡。E' + (2*rank) + '、E' + (2*rank+1) +
      ' 的任务数分别是 ' + split.localExperts.join('、') + '。' +
      (perExpert ? '反向交换时，按刚才从各卡收到的行数发回结果。' : '按目标去重时，一行可交给多位本地专家。切到按专家发送可查看 AllToAllV 的分段长度。');
    const tokens = result.tokens.filter(token => token.sourceRank === rank);
    const tokenRows = tokens.map(token => {
      const expertRanks = token.experts.map(expert => Math.floor(expert / 2));
      const destinations = perExpert ? expertRanks : [...new Set(expertRanks)];
      const remoteCount = destinations.filter(rank => rank !== token.sourceRank).length;
      return `<tr><th scope="row">${token.id}</th><td>${token.experts.map(expert => `E${expert} → rank ${Math.floor(expert / 2)}`).join('；')}</td><td>${destinations.join('、')}</td><td>${remoteCount}</td></tr>`;
    }).join('');
    byId('ep-token-table').innerHTML = `<table><thead><tr><th scope="col">Token</th><th scope="col">两次专家任务</th><th scope="col">各份激活的目标 rank</th><th scope="col">远端副本</th></tr></thead><tbody>${tokenRows}</tbody></table>`;
  }
  locality.addEventListener('change', render);
  sendRule.addEventListener('change', render);
  nodeLayout.addEventListener('change', render);
  source.addEventListener('change', render);
  render();
})();
