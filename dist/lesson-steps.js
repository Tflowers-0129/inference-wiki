/* Step through a finite teaching scenario. Pages provide the state and its rendering. */
window.WikiSteps = {
  mount(root, lastStep, paint) {
    const prev = root.querySelector('[data-step-prev]');
    const next = root.querySelector('[data-step-next]');
    const play = root.querySelector('[data-step-play]');
    const seek = root.querySelector('[data-step-seek]');
    let step = 0;
    let timer = null;
    function stop() {
      clearInterval(timer);
      timer = null;
      play.textContent = '播放';
      play.setAttribute('aria-pressed', 'false');
    }
    function render() {
      if (step === lastStep()) stop();
      prev.disabled = step === 0;
      next.disabled = step === lastStep();
      if (seek) {
        seek.max = lastStep();
        seek.value = step;
      }
      paint(step);
    }
    if (seek) seek.addEventListener('input', () => {
      stop();
      step = Number(seek.value);
      render();
    });
    prev.addEventListener('click', () => { stop(); step--; render(); });
    next.addEventListener('click', () => { stop(); step++; render(); });
    play.addEventListener('click', () => {
      if (timer !== null) { stop(); return; }
      if (step === lastStep()) { step = 0; render(); }
      play.textContent = '暂停';
      play.setAttribute('aria-pressed', 'true');
      timer = setInterval(() => { step++; render(); }, 1800);
    });
    document.addEventListener('visibilitychange', () => { if (document.hidden) stop(); });
    root.querySelector('[data-step-controls]').hidden = false;
    function reset() { stop(); step = 0; render(); }
    reset();
    return reset;
  },
};
