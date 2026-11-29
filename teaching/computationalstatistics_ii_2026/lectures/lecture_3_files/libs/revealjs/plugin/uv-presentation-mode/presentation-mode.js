// Quarto loads custom plugin scripts before calling Reveal.initialize().
// Apply student restrictions before notes can bind S or open via ?notes.
(() => {
  const initialise = Reveal.initialize;
  Reveal.initialize = function (options) {
    const mode = document.querySelector('meta[name="uv-presentation-mode"]')?.content || 'clean';
    if (mode !== 'draft' && mode !== 'teaching') {
      options.plugins = options.plugins.filter(plugin => plugin !== window.RevealNotes && plugin.id !== 'notes');
      options.showNotes = false;
      for (const panel of options.menu?.custom || []) {
        if (typeof panel.content !== 'string') continue;
        const template = document.createElement('template');
        template.innerHTML = panel.content;
        template.content.querySelectorAll('a[onclick]').forEach(link => {
          if (link.getAttribute('onclick').includes('RevealMenuToolHandlers.speakerMode(')) {
            link.closest('li')?.remove();
          }
        });
        // Reveal Menu uses consecutive item indices for keyboard navigation.
        template.content.querySelectorAll('.slide-tool-item').forEach((item, index) => {
          item.dataset.item = index;
        });
        panel.content = template.innerHTML;
      }
    }
    return initialise.call(this, options);
  };
  window.UVPresentationMode = { id: 'uv-presentation-mode' };
})();
