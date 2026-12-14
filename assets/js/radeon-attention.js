(() => {
  const post = document.querySelector('.radeon-attention-post');
  if (!post) return;

  const cards = post.querySelectorAll('.paired-card, .prompt-card');
  function selectTab(card, tab) {
    card.querySelectorAll('.tab-btn').forEach(button => {
      const active = button.dataset.tab === tab;
      button.classList.toggle('active', active);
      button.setAttribute('aria-selected', String(active));
      button.tabIndex = active ? 0 : -1;
    });
    card.querySelectorAll('.tab-panel').forEach(panel => {
      panel.classList.toggle('active', panel.dataset.panel === tab);
    });
  }

  cards.forEach(card => {
    const buttons = Array.from(card.querySelectorAll('.tab-btn'));
    buttons.forEach((button, index) => {
      button.addEventListener('click', () => selectTab(card, button.dataset.tab));
      button.addEventListener('keydown', event => {
        let next;
        if (event.key === 'ArrowRight') next = (index + 1) % buttons.length;
        if (event.key === 'ArrowLeft') next = (index + buttons.length - 1) % buttons.length;
        if (event.key === 'Home') next = 0;
        if (event.key === 'End') next = buttons.length - 1;
        if (next === undefined) return;
        event.preventDefault();
        selectTab(card, buttons[next].dataset.tab);
        buttons[next].focus();
      });
    });
  });
  post.classList.add('tabs-enabled');

  // Sandboxed frames have opaque origins; match the sending window instead.
  window.addEventListener('message', event => {
    const data = event.data;
    if (!data || data.type !== 'v7-anim-height' || !Number.isFinite(data.height)) return;
    post.querySelectorAll('iframe.anim-frame').forEach(frame => {
      if (frame.contentWindow !== event.source || frame.name !== data.id) return;
      frame.style.height = `${Math.max(360, Math.min(10000, Math.ceil(data.height) + 6))}px`;
    });
  });
})();
