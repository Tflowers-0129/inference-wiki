(() => {
  const panel = document.getElementById('goodput-lab');
  if (!panel) return;
  const requests = [
    { id: 'A', sent: 0, first: 80, last: 176, tokens: 5 },
    { id: 'B', sent: 250, first: 370, last: 466, tokens: 5 },
    { id: 'C', sent: 500, first: 578, last: 730, tokens: 5 },
    { id: 'D', failed: true },
  ];
  const ttft = panel.querySelector('[data-slo-ttft]');
  const tpot = panel.querySelector('[data-slo-tpot]');
  const result = panel.querySelector('[data-slo-result]');
  function update() {
    const passed = requests.filter(req => !req.failed &&
      req.first - req.sent <= Number(ttft.value) &&
      (req.last - req.first) / (req.tokens - 1) <= Number(tpot.value));
    const names = passed.map(req => req.id).join('、');
    result.textContent = `${ttft.value} ms / ${tpot.value} ms 下，${names} 达标。${requests.length} 条到达，${passed.length} 条同时达标，占 ${100 * passed.length / requests.length}%。`;
  }
  panel.addEventListener('change', update);
  panel.querySelector('[data-slo-controls]').hidden = false;
  update();
})();
