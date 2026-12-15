const base = new URL("./vendor/pdfjs/", import.meta.url);
let sdk;
const documents = new Map();

async function getPDF(url) {
  if (documents.has(url)) {
    const entry = documents.get(url);
    documents.delete(url);
    documents.set(url, entry);
    return entry.promise;
  }
  sdk ??= import(new URL("pdf.min.mjs", base)).then((module) => {
    module.GlobalWorkerOptions.workerSrc = new URL("pdf.worker.min.mjs", base).href;
    return module;
  });
  const pdfjs = await sdk;
  if (documents.has(url)) return documents.get(url).promise;
  const loading = pdfjs.getDocument({
    url, cMapUrl: new URL("cmaps/", base).href, cMapPacked: true,
    wasmUrl: new URL("wasm/", base).href, standardFontDataUrl: new URL("standard_fonts/", base).href,
    useSystemFonts: true, disableAutoFetch: true, enableXfa: false, isEvalSupported: false,
  });
  const promise = loading.promise.catch(async (err) => {
    if (documents.get(url)?.loading === loading) documents.delete(url);
    await loading.destroy().catch(() => {});
    throw err;
  });
  documents.set(url, { loading, promise });
  for (const [oldURL, entry] of documents) {
    if (documents.size <= 4) break;
    if (oldURL !== url) {
      documents.delete(oldURL);
      entry.loading.destroy().catch(() => {});
    }
  }
  return promise;
}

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
  for (let number = first; number <= last; number++) {
    const option = node("option", `第 ${number} 页`);
    option.value = String(number);
    pageSelect.append(option);
  }
  const original = node("a", "打开原年报");
  const url = new URL(report.url);
  const excerpt = new URL(`./pdfs/${stockCode}-${fiscalYear}.pdf`, import.meta.url);
  if (!["http:", "https:"].includes(url.protocol)) throw new Error("年报地址无效");
  original.target = "_blank";
  original.rel = "noopener noreferrer";
  const status = node("p", "正在加载原版 PDF…");
  status.className = "pdf-status muted";
  status.setAttribute("role", "status");
  const content = node("div");
  content.className = "report-text pdf-paper";
  content.tabIndex = 0;
  const canvas = node("canvas");
  canvas.hidden = true;
  content.append(status, canvas);
  let renderTask;
  let revision = 0;

  function movePage(increment) {
    const page = Number(pageSelect.value) + increment;
    if (page >= first && page <= last) {
      pageSelect.value = String(page);
      content.scrollTop = content.scrollLeft = 0;
      render();
    }
  }
  const previous = node("button", "上一页");
  const next = node("button", "下一页");
  for (const [control, increment] of [[previous, -1], [next, 1]]) {
    control.type = "button";
    control.className = "secondary";
    control.addEventListener("click", () => movePage(increment));
  }
  const zoom = node("select");
  zoom.setAttribute("aria-label", `${fiscalYear} 财年 PDF 缩放`);
  for (const [value, label] of [["1", "适应宽度"], ["1.4", "放大 140%"], ["1.8", "放大 180%"], ["2.4", "放大 240%"]]) {
    const option = node("option", label);
    option.value = value;
    zoom.append(option);
  }

  async function render() {
    const selected = Number(pageSelect.value);
    const token = ++revision;
    url.hash = `page=${selected}`;
    original.href = url.href;
    previous.disabled = selected === first;
    next.disabled = selected === last;
    renderTask?.cancel();
    canvas.hidden = true;
    status.hidden = false;
    status.textContent = "正在加载原版 PDF…";
    try {
      let page;
      try {
        const pdf = await getPDF(excerpt.href);
        if (pdf.numPages !== last - first + 1) throw new Error("节选页数不匹配");
        page = await pdf.getPage(selected - first + 1);
      } catch {
        const full = await getPDF(report.url);
        page = await full.getPage(selected);
      }
      if (token !== revision || !root.isConnected) return;
      const rawViewport = page.getViewport({ scale: 1 });
      const width = Math.max(240, content.clientWidth - 14);
      const viewport = page.getViewport({ scale: width * Number(zoom.value) / rawViewport.width });
      const density = Math.min(window.devicePixelRatio || 1, 2);
      canvas.width = Math.floor(viewport.width * density);
      canvas.height = Math.floor(viewport.height * density);
      canvas.style.width = `${Math.floor(viewport.width)}px`;
      canvas.style.height = `${Math.floor(viewport.height)}px`;
      canvas.setAttribute("aria-label", `${fiscalYear} 年年报 PDF 第 ${selected} 页`);
      renderTask = page.render({
        canvas, viewport, transform: density === 1 ? null : [density, 0, 0, density, 0, 0],
      });
      await renderTask.promise;
      if (token !== revision || !root.isConnected) return;
      canvas.hidden = false;
      status.hidden = true;
      if (selected === first && section?.startY) content.scrollTop = Math.max(0, section.startY * viewport.height / rawViewport.height - 12);
    } catch (err) {
      if (token !== revision || !root.isConnected || err.name === "RenderingCancelledException") return;
      status.textContent = "原版 PDF 暂时无法加载，可点击「打开原年报」或切换到整理文本。";
    }
  }
  pageSelect.addEventListener("change", () => {
    content.scrollTop = content.scrollLeft = 0;
    render();
  });
  zoom.addEventListener("change", render);
  controls.append(previous, pageSelect, next, zoom);
  header.append(node("h2", `${fiscalYear} 财年`), controls, original);
  root.append(header, content);
  requestAnimationFrame(render);
  return root;
}
