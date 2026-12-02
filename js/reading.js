function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderChartTable(canvas, config) {
  const card = canvas.closest(".chart-card");
  const { labels, datasets } = config.data;
  const heading = card.querySelector(".chart-title").textContent;
  const displayValue = (value) =>
    typeof value === "number" ? value.toLocaleString("pt-BR", { maximumFractionDigits: 5 }) : (value ?? "—");

  const isScatter = config.type === "scatter";
  const headings = isScatter
    ? ["Modelo", config.options.scales.x.title.text, config.options.scales.y.title.text]
    : ["Cenário", ...datasets.map((series) => series.label)];
  const records = isScatter
    ? datasets.flatMap((series) => series.data.map((point) => [point.label ?? series.label, point.x, point.y]))
    : labels.map((label, index) => [label, ...datasets.map((series) => series.data[index])]);

  let panel = card.querySelector(".chart-values");
  if (!panel) {
    panel = document.createElement("details");
    panel.className = "reading-panel chart-values";
    panel.innerHTML = '<summary>Dados do gráfico</summary><div class="reading-panel-content"></div>';
    card.append(panel);
  }
  panel.lastElementChild.innerHTML = `
    <div class="table-wrapper" tabindex="0" role="region" aria-label="${escapeHtml(heading)}">
      <table>
        <caption>${escapeHtml(heading)}</caption>
        <thead><tr>${headings.map((label) => `<th scope="col">${escapeHtml(label)}</th>`).join("")}</tr></thead>
        <tbody>${records.map(([label, ...values]) => `
          <tr><th scope="row">${escapeHtml(label)}</th>
          ${values.map((value) => `<td>${escapeHtml(displayValue(value))}</td>`).join("")}</tr>
        `).join("")}</tbody>
      </table>
    </div>`;
}

function revealReadingLocation() {
  const id = location.hash.slice(1);
  if (!id) return;
  const target = document.getElementById(id);
  if (!target) return;
  let expanded = false;
  for (let ancestor = target; ancestor; ancestor = ancestor.parentElement) {
    if (ancestor instanceof HTMLDetailsElement && !ancestor.open) {
      ancestor.open = true;
      expanded = true;
    }
  }
  if (expanded) requestAnimationFrame(() => target.scrollIntoView({ behavior: "instant" }));
}

function initReadingContents() {
  const toc = document.querySelector(".reading-toc details");
  if (!toc) return;

  const compact = matchMedia("(max-width: 840px)");
  const entries = Array.from(toc.querySelectorAll("a"), (link) => ({
    link,
    section: document.getElementById(link.hash.slice(1)),
  })).filter((entry) => entry.section);
  if (!entries.length) return;

  const currentLabel = toc.querySelector(".toc-current");
  const masthead = document.querySelector(".masthead");
  const ordered = entries.slice().sort((first, second) =>
    first.section.compareDocumentPosition(second.section) & Node.DOCUMENT_POSITION_FOLLOWING ? -1 : 1
  );
  let pending = false;

  function updateLocation() {
    pending = false;
    const top = masthead.offsetHeight + (compact.matches ? 110 : 145);
    let current = ordered[0];
    for (const entry of ordered) {
      if (entry.section.getBoundingClientRect().top > top) break;
      current = entry;
    }
    for (const entry of entries) {
      if (entry === current) entry.link.setAttribute("aria-current", "location");
      else entry.link.removeAttribute("aria-current");
    }
    currentLabel.textContent = current.link.textContent;
  }

  function queueLocationUpdate() {
    if (!pending) {
      pending = true;
      requestAnimationFrame(updateLocation);
    }
  }

  function syncView() {
    toc.open = !compact.matches;
    queueLocationUpdate();
  }

  toc.addEventListener("click", (event) => {
    const link = event.target.closest("a");
    if (link && compact.matches) {
      toc.querySelector("summary").focus({ preventScroll: true });
      toc.open = false;
    }
  });
  compact.addEventListener("change", syncView);
  window.addEventListener("scroll", queueLocationUpdate, { passive: true });
  window.addEventListener("resize", queueLocationUpdate);
  document.addEventListener("toggle", queueLocationUpdate, true);
  syncView();
}

revealReadingLocation();
initReadingContents();
window.addEventListener("hashchange", revealReadingLocation);
