const node = (tag, text = "") => Object.assign(document.createElement(tag), { textContent: text });

export function buildPdfPane(fiscalYear, report, section, stockCode) {
  const root = node("article");
  root.className = "report pdf-pane";
  const header = node("div");
  header.className = "report-header";
  const controls = node("div");
  controls.className = "report-tools pdf-tools";
  const first = section?.first ?? report.pages[0][0];
  const last = section?.last ?? report.pages.at(-1)[0];
  const pageSelect = node("select");
  pageSelect.setAttribute("aria-label", `${fiscalYear} 财年 PDF 页码`);
  for (let page = first; page <= last; page++) {
    const option = node("option", `第 ${page} 页`);
    option.value = String(page);
    pageSelect.append(option);
  }
  const originalURL = new URL(report.url);
  const excerptURL = new URL(`./pdfs/${stockCode}-${fiscalYear}.pdf`, import.meta.url);
  const original = node("a", "完整年报");
  const excerpt = node("a", "打开 MD&A PDF");
  const links = node("div");
  links.className = "pdf-links";
  for (const link of [excerpt, original]) {
    link.target = "_blank";
    link.rel = "noopener noreferrer";
    links.append(link);
  }
  const content = node("div");
  content.className = "report-text pdf-paper";
  content.tabIndex = 0;
  const previous = node("button", "上一页");
  const next = node("button", "下一页");
  for (const [control, increment] of [[previous, -1], [next, 1]]) {
    control.type = "button";
    control.className = "secondary";
    control.addEventListener("click", () => {
      const page = Number(pageSelect.value) + increment;
      if (page >= first && page <= last) {
        pageSelect.value = String(page);
        render();
      }
    });
  }
  const zoom = node("select");
  zoom.setAttribute("aria-label", `${fiscalYear} 财年原版页缩放`);
  for (const [value, label] of [["100", "适应宽度"], ["140", "放大 140%"], ["180", "放大 180%"], ["240", "放大 240%"]]) {
    const option = node("option", label);
    option.value = value;
    zoom.append(option);
  }
  let currentImage;
  function render() {
    const selected = Number(pageSelect.value);
    originalURL.hash = `page=${selected}`;
    excerptURL.hash = `page=${selected - first + 1}`;
    original.href = originalURL.href;
    excerpt.href = excerptURL.href;
    previous.disabled = selected === first;
    next.disabled = selected === last;
    content.scrollTop = 0;
    content.scrollLeft = 0;
    const status = node("p", "正在加载原版页…");
    status.className = "pdf-status muted";
    status.setAttribute("role", "status");
    const page = node("img");
    page.className = "pdf-page-image";
    page.alt = `${fiscalYear} 年年报 PDF 第 ${selected} 页`;
    page.decoding = "async";
    page.style.width = `${zoom.value}%`;
    currentImage = page;
    page.addEventListener("load", () => {
      if (currentImage !== page) return;
      status.hidden = true;
      if (selected === first && section?.startY && section?.firstHeight) {
        content.scrollTop = Math.max(0, page.height * section.startY / section.firstHeight - 12);
      }
    });
    page.addEventListener("error", () => {
      if (currentImage !== page) return;
      page.hidden = true;
      status.textContent = "原版页暂时无法显示，可点击上方「打开 MD&A PDF」。";
    });
    content.replaceChildren(status, page);
    page.src = new URL(`./previews/${stockCode}-${fiscalYear}-${selected}.webp`, import.meta.url);
  }
  pageSelect.addEventListener("change", render);
  zoom.addEventListener("change", () => {
    if (currentImage) {
      const ratio = currentImage.clientHeight ? content.scrollTop/currentImage.clientHeight : 0;
      currentImage.style.width = `${zoom.value}%`;
      content.scrollTop = currentImage.clientHeight * ratio;
    }
  });
  controls.append(previous, pageSelect, next, zoom);
  header.append(node("h2", `${fiscalYear} 财年`), controls, links);
  root.append(header, content);
  requestAnimationFrame(render);
  return root;
}
