const node = (tag, text = "") => Object.assign(document.createElement(tag), { textContent: text });

export function excerptPageURL(stockCode, year, page, firstPage) {
  const url = new URL(`./pdfs/${stockCode}-${year}.pdf`, import.meta.url);
  url.hash = `page=${page - firstPage + 1}`;
  return url.href;
}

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
  const excerpt = node("a", "打开 MD&A PDF 节选");
  excerpt.target = "_blank";
  excerpt.rel = "noopener noreferrer";
  const content = node("div");
  content.className = "report-text pdf-paper";
  content.tabIndex = 0;
  content.setAttribute("aria-label", `${fiscalYear} 财年 MD&A 原版连续页面`);
  const previous = node("button", "上一页");
  const next = node("button", "下一页");
  const zoom = node("select");
  zoom.setAttribute("aria-label", `${fiscalYear} 财年原版页缩放`);
  for (const [value, label] of [["100", "适应宽度"], ["140", "放大 140%"], ["180", "放大 180%"], ["240", "放大 240%"]]) {
    const option = node("option", label);
    option.value = value;
    zoom.append(option);
  }

  const pages = [];
  let firstImage;
  for (let page = first; page <= last; page++) {
    const option = node("option", `第 ${page} 页`);
    option.value = String(page);
    pageSelect.append(option);

    const frame = node("figure");
    frame.className = "pdf-page";
    frame.dataset.page = String(page);
    const heading = node("figcaption", `原 PDF 第 ${page} 页`);
    const image = node("img");
    image.className = "pdf-page-image";
    image.alt = `${fiscalYear} 财年原 PDF 第 ${page} 页`;
    image.loading = page === first ? "eager" : "lazy";
    image.decoding = "async";
    image.addEventListener("error", () => {
      const fallback = node("a", "打开该页的 MD&A PDF 节选");
      fallback.href = excerptPageURL(stockCode, fiscalYear, page, first);
      fallback.target = "_blank";
      fallback.rel = "noopener noreferrer";
      fallback.className = "pdf-status";
      image.replaceWith(fallback);
    });
    if (page === first) firstImage = image;
    image.src = new URL(`./previews/${stockCode}-${fiscalYear}-${page}.webp`, import.meta.url);
    frame.append(image, heading);
    pages.push(frame);
    content.append(frame);
  }

  function updateControls(page) {
    pageSelect.value = String(page);
    excerpt.href = excerptPageURL(stockCode, fiscalYear, page, first);
    previous.disabled = page === first;
    next.disabled = page === last;
  }

  function currentPage() {
    if (content.scrollTop > 0 && content.scrollTop + content.clientHeight >= content.scrollHeight - 2) return last;
    const fromTop = content.scrollTop + 12;
    let low = 0;
    let high = pages.length - 1;
    while (low < high) {
      const mid = Math.ceil((low + high) / 2);
      if (pages[mid].offsetTop <= fromTop) low = mid;
      else high = mid - 1;
    }
    return first + low;
  }

  function jump(page) {
    if (page < first || page > last) return;
    content.scrollTop = pages[page - first].offsetTop;
    updateControls(page);
  }

  previous.addEventListener("click", () => jump(Number(pageSelect.value) - 1));
  next.addEventListener("click", () => jump(Number(pageSelect.value) + 1));
  previous.type = next.type = "button";
  previous.className = next.className = "secondary";
  pageSelect.addEventListener("change", () => jump(Number(pageSelect.value)));
  content.addEventListener("scroll", () => updateControls(currentPage()), { passive: true });
  zoom.addEventListener("change", () => {
    const frame = pages[currentPage() - first];
    const ratio = frame.offsetHeight ? (content.scrollTop - frame.offsetTop) / frame.offsetHeight : 0;
    content.style.setProperty("--pdf-page-width", `${zoom.value}%`);
    content.scrollTop = frame.offsetTop + frame.offsetHeight * ratio;
  });

  function showSectionStart() {
    if (!root.isConnected || content.scrollTop !== 0 || !section?.startY || !section?.firstHeight) return;
    content.scrollTop = Math.max(0, firstImage.height * section.startY / section.firstHeight - 12);
  }
  firstImage.addEventListener("load", showSectionStart, { once: true });
  if (firstImage.complete && firstImage.naturalWidth) requestAnimationFrame(showSectionStart);
  updateControls(first);
  controls.append(previous, pageSelect, next, zoom);
  header.append(node("h2", `${fiscalYear} 财年`), controls, excerpt);
  root.append(header, content);
  return root;
}
