const navigationBars = [
  [document.querySelector(".masthead"), "--masthead-height"],
  [document.querySelector(".section-nav"), "--section-nav-height"],
];

for (const [bar, property] of navigationBars) {
  if (!bar) continue;
  const updateHeight = () => {
    document.documentElement.style.setProperty(property, `${bar.offsetHeight}px`);
  };
  updateHeight();
  new ResizeObserver(updateHeight).observe(bar);
}
