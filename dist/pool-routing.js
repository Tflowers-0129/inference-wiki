(function () {
  'use strict';

  function compareRoutes(localWait, remoteGet) {
    const routes = [
      { kind: 'local', name: 'P0', queue: localWait, read: 0, compute: 1 },
      { kind: 'remote', name: 'P1', queue: 4, read: remoteGet, compute: 1 },
      { kind: 'cold', name: 'P2', queue: 0, read: 0, compute: 16 },
    ];
    const decode = 6;
    for (const route of routes) {
      route.total = route.queue + route.read + route.compute + decode;
    }
    const first = Math.min(...routes.map(route => route.total));
    const winners = routes.filter(route => route.total === first);
    const later = routes.filter(route => route.total > first);
    const next = later.length ? Math.min(...later.map(route => route.total)) : null;
    return { routes, decode, first, winners, next };
  }

  if (typeof module === 'object' && module.exports) module.exports = { compareRoutes };
  if (typeof document === 'undefined') return;
  const root = document.getElementById('pool-routing');
  if (!root) return;
  const wait = root.querySelector('#route-local-wait');
  const get = root.querySelector('#route-remote-get');
  const scaleMs = 35;

  function render() {
    const model = compareRoutes(wait.valueAsNumber, get.valueAsNumber);
    root.querySelector('[data-route-local-output]').textContent = wait.value + ' ms';
    root.querySelector('[data-route-get-output]').textContent = get.value + ' ms';
    for (const route of model.routes) {
      const row = root.querySelector('[data-route-row="' + route.kind + '"]');
      row.style.setProperty('--queue', route.queue);
      row.style.setProperty('--read', route.read);
      row.style.setProperty('--compute', route.compute);
      row.style.setProperty('--decode', model.decode);
      row.style.setProperty('--remaining', scaleMs - route.total);
      row.querySelector('[data-route-total]').textContent = route.total + ' ms';
      row.querySelector('[data-route-math]').textContent =
        `排队 ${route.queue} + GET ${route.read} + 前向 ${route.compute} + 交接及 D ${model.decode} = ${route.total} ms`;
    }
    const names = model.winners.map(route => route.name).join('、');
    const ordering = model.winners.length === 1 ? '最先返回' : '并列最先返回';
    const difference = model.next === null ? '。' : `，比下一条路径早 ${model.next - model.first} ms。`;
    root.querySelector('[data-route-result]').textContent =
      `${names} ${ordering}，首个输出在第 ${model.first} ms 到达${difference}`;
  }

  wait.addEventListener('input', render);
  get.addEventListener('input', render);
  for (const button of root.querySelectorAll('[data-route-preset]')) {
    button.addEventListener('click', () => {
      const tie = button.dataset.routePreset === 'tie';
      wait.value = tie ? 15 : wait.defaultValue;
      get.value = tie ? 11 : get.defaultValue;
      render();
    });
  }
  root.querySelector('[data-route-controls]').hidden = false;
  render();
})();
