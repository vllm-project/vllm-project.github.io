(() => {
  // vllm.ai runs this file once per page load, even if the reader leaves the post
  // and comes back, so listen on the document instead of on the post's elements.
  const CARD = '.radeon-attention-post .paired-card, .radeon-attention-post .prompt-card';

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

  document.addEventListener('click', event => {
    const button = event.target.closest('.tab-btn');
    const card = button && button.closest(CARD);
    if (card) selectTab(card, button.dataset.tab);
  });

  document.addEventListener('keydown', event => {
    const button = event.target.closest('.tab-btn');
    const card = button && button.closest(CARD);
    if (!card) return;
    const buttons = Array.from(card.querySelectorAll('.tab-btn'));
    const index = buttons.indexOf(button);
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

  // Links into a collapsed section (citations, for example) must open it first.
  function reveal(hash) {
    const target = hash.length > 1 && document.getElementById(decodeURIComponent(hash.slice(1)));
    if (!target || !target.closest('.radeon-attention-post')) return;
    let closed = target.closest('details:not([open])');
    if (!closed) return;
    for (; closed; closed = target.closest('details:not([open])')) closed.open = true;
    target.scrollIntoView();
  }
  document.addEventListener('click', event => {
    const link = event.target.closest('.radeon-attention-post a[href^="#"]');
    if (link) reveal(link.hash);
  });
  window.addEventListener('hashchange', () => reveal(location.hash));
  reveal(location.hash);

  // Sandboxed frames have opaque origins; match the sending window instead.
  // (On vllm.ai the site replaces these iframes and sizes them itself.)
  window.addEventListener('message', event => {
    const data = event.data;
    if (!data || data.type !== 'v7-anim-height' || !Number.isFinite(data.height)) return;
    document.querySelectorAll('.radeon-attention-post iframe.anim-frame').forEach(frame => {
      if (frame.contentWindow !== event.source || frame.name !== data.id) return;
      frame.style.height = `${Math.max(360, Math.min(10000, Math.ceil(data.height) + 6))}px`;
    });
  });
})();
