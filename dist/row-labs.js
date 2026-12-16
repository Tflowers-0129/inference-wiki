(function () {
  'use strict';
  function card(heading, lines, cls) {
    const box = document.createElement('div');
    box.className = cls;
    const label = document.createElement('strong');
    label.textContent = heading;
    box.append(label);
    for (const line of lines) {
      const span = document.createElement('span');
      span.textContent = line;
      box.append(span);
    }
    return box;
  }
  function mount(id, count, paint) {
    const root = document.getElementById(id);
    const get = key => root.querySelector('[data-' + key + ']');
    const field = name => root.querySelector('[name=' + name + ']').value;
    let current = 0;
    function show(step) {
      current = step;
      get('row-step').textContent = (step + 1) + ' / ' + count;
      paint(step, get, field, card);
    }
    window.WikiSteps.mount(root, () => count - 1, show);
    root.querySelectorAll('select').forEach(select => select.addEventListener('change', () => {
      const play = get('step-play');
      if (play.getAttribute('aria-pressed') === 'true') play.click();
      show(current);
    }));
  }
  window.WikiRows = { mount };
})();
