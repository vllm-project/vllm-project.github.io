// With scripts disabled, every clip has its own native playback controls.
document.querySelectorAll('.magi-demo').forEach(demo => {
  const options = [...demo.querySelectorAll('section')];
  const menu = demo.querySelector('nav');
  const controls = demo.querySelector('footer');
  const buttons = [...menu.querySelectorAll('button')];
  const status = controls.querySelector('span');
  const videos = [...demo.querySelectorAll('video')];

  function select(index) {
    videos.forEach(video => video.pause());
    options.forEach((option, i) => {
      option.hidden = i !== index;
      buttons[i].setAttribute('aria-pressed', String(i === index));
    });
  }

  buttons.forEach((button, i) => button.addEventListener('click', () => select(i)));
  controls.querySelectorAll('button').forEach(button => {
    button.addEventListener('click', () => {
      status.textContent = 'Unmute either player to hear its soundtrack.';
      for (const video of videos.filter(v => !v.closest('[hidden]'))) {
        video.muted = true;
        video.currentTime = Number(button.dataset.start || 0);
        video.play().catch(error => {
          if (error.name !== 'AbortError') {
            status.textContent = 'Use a player’s controls or open the MP4 from its caption.';
          }
        });
      }
    });
  });

  select(0);
  menu.hidden = controls.hidden = false;
});
