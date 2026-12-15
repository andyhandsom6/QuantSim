import { excerptPageURL } from "./report-pdf.js?v=reader-4";

const node = (tag, text = "", css = "") => Object.assign(document.createElement(tag), { textContent: text, className: css });
const MARKUP = /\*\*|<\/?u>|<\/?sup>|<\/?sub>/gi;

function plain(value) {
  return value.replace(MARKUP, "").replace(/<br\s*\/?>/gi, "\n")
    .replaceAll("&nbsp;", " ").replaceAll("&amp;", "&").replaceAll("&#124;", "|");
}

function tableRow(value) {
  return value.trim().slice(1, -1).split(/(?<!\\)\|/u).map((cell) => plain(cell.replaceAll("\\|", "|")).trim());
}

const tableDivider = (line) => /^\|(?:\s*:?-+:?\s*\|)+$/.test(line.trim());
const isTableLine = (line) => /^\|.+\|$/.test(line.trim());

function blocks(markdown) {
  const result = [];
  const lines = markdown.split(/\r?\n/);
  let paragraph = [];
  const flush = () => {
    if (!paragraph.length) return;
    result.push({kind: "paragraph", text: plain(paragraph.join(" ").trim())});
    paragraph = [];
  };
  for (let index = 0; index < lines.length; index++) {
    const line = lines[index].trim();
    if (!line) { flush(); continue; }
    if (isTableLine(line) && tableDivider(lines[index + 1] ?? "")) {
      flush();
      const rows = [tableRow(line)];
      index += 2;
      while (index < lines.length && isTableLine(lines[index])) rows.push(tableRow(lines[index++]));
      index--;
      result.push({kind: "table", rows});
    } else if (/^#{1,6}\s+/.test(line)) {
      flush();
      result.push({kind: "heading", text: plain(line.replace(/^#+\s+/, ""))});
    } else {
      paragraph.push(line);
    }
  }
  flush();
  return result;
}

function pageBlocks(report, section) {
  const raw = new Map(report.pages);
  return (section?.pages ?? report.pages.map(([number]) => [number, "", "source"]))
    .map(([number, markdown, source]) => [number, source, blocks(source === "layout" ? markdown : (raw.get(number) ?? ""))]);
}

export function buildTextPane(fiscalYear, report, section, stockCode) {
  const panel = node("article", "", "report layout-report");
  const head = node("div", "", "report-header");
  const tools = node("div", "", "report-tools");
  const select = node("select");
  select.setAttribute("aria-label", `跳转至 ${fiscalYear} 财年 PDF 页码`);
  const scroller = node("div", "", "report-text");
  scroller.tabIndex = 0;
  const first = section?.first ?? report.pages[0][0];
  const original = node("a", "打开 MD&A PDF 节选");
  original.target = "_blank";
  original.rel = "noopener noreferrer";
  for (const [number, source, content] of pageBlocks(report, section)) {
    const page = node("div", "", "text-page");
    page.id = `text-page-${fiscalYear}-${number}`;
    if (source === "source") page.append(node("p", "此页保留提取文本。完整内容请核对原版 PDF。", "muted"));
    for (const block of content) {
      if (block.kind === "table") {
        const scroll = node("div", "", "table-scroll");
        const table = node("table");
        for (const [index, row] of block.rows.entries()) {
          const tr = node("tr");
          for (const cell of row) tr.append(node(index === 0 ? "th" : "td", cell));
          table.append(tr);
        }
        scroll.append(table);
        page.append(scroll);
      } else {
        page.append(node(block.kind === "heading" ? "h4" : "p", block.text));
      }
    }
    scroller.append(page);
    const option = node("option", `第 ${number} 页`);
    option.value = number;
    select.append(option);
  }
  function updateLink() {
    original.href = excerptPageURL(stockCode, fiscalYear, Number(select.value || first), first);
  }
  updateLink();
  select.addEventListener("change", () => {
    const destination = scroller.querySelector(`#text-page-${fiscalYear}-${select.value}`);
    if (destination) scroller.scrollTop += destination.getBoundingClientRect().top - scroller.getBoundingClientRect().top;
    updateLink();
  });
  tools.append(select, original);
  head.append(node("h2", `${fiscalYear} 财年`), tools);
  panel.append(head, scroller);
  return panel;
}

function diffUnits(report, section) {
  const sentences = typeof Intl.Segmenter === "function" ? new Intl.Segmenter("zh", {granularity: "sentence"}) : null;
  const result = [];
  for (const [page, source, content] of pageBlocks(report, section)) {
    if (source !== "layout") continue;
    for (const item of content) {
      const values = item.kind === "table"
        ? item.rows.map((row) => row.join(" │ "))
        : item.kind === "heading" ? [item.text]
          : sentences ? [...sentences.segment(item.text)].map(({segment}) => segment)
            : (item.text.match(/[^。！？；]+[。！？；]?|[。！？；]/gu) ?? []);
      for (const text of values) {
        const value = text.trim();
        if (value) result.push({page, text: value, key: value.replace(/\s+/gu, "").normalize("NFKC")});
      }
    }
  }
  return result;
}

function appendCell(row, unit, side, marks, stockCode, year, first) {
  const cell = node("div", "", `diff-cell diff-${side}`);
  if (unit) {
    const source = node("a", `PDF 第 ${unit.page} 页`, "diff-page");
    source.href = excerptPageURL(stockCode, year, unit.page, first);
    source.target = "_blank";
    source.rel = "noopener noreferrer";
    cell.append(source);
    const text = node("p", marks ? "" : unit.text);
    for (const mark of marks ?? []) {
      if (side === "old" && mark.added || side === "new" && mark.removed) continue;
      text.append(mark.added || mark.removed ? node("mark", mark.value) : document.createTextNode(mark.value));
    }
    cell.append(text);
  }
  row.append(cell);
}

export function buildDiffPane(year, reports, reading, stockCode) {
  const root = node("article", "", "report diff-panel");
  const header = node("div", "", "report-header");
  const titles = node("div", "", "diff-row diff-headings");
  titles.append(node("strong", `${year} 财年 · 删减`), node("strong", `${year + 1} 财年 · 新增`));
  const progress = node("p", "正在对齐两年整理文本…", "muted");
  progress.setAttribute("role", "status");
  const showAll = node("button", "显示全部变化", "secondary");
  showAll.type = "button";
  showAll.hidden = true;
  const tools = node("div", "", "diff-tools");
  tools.append(progress, showAll);
  header.append(titles, tools);
  const display = node("div", "", "diff-output");
  const more = node("button", "显示更多变化", "secondary");
  more.type = "button";
  more.hidden = true;
  root.append(header, display, more);
  if (!reading) {
    progress.textContent = "整理文本暂不可用，可切回原版 PDF 对照。";
    return root;
  }
  const oldReport = reports[year], newReport = reports[year + 1];
  const oldUnits = diffUnits(oldReport, reading[year]);
  const newUnits = diffUnits(newReport, reading[year + 1]);
  const worker = new Worker(new URL("./diff-worker.js", import.meta.url));
  worker.onmessage = ({data}) => {
    worker.terminate();
    if (!root.isConnected) return;
    if (data.error) { progress.textContent = data.error; return; }
    const changes = data.rows;
    const omitted = [reading[year], reading[year + 1]].reduce((count, report) =>
      count + report.pages.filter((page) => page[2] === "source").length, 0);
    const coverage = omitted ? `${omitted} 页提取不全，请看原版。 ` : "";
    const note = coverage + "仅显示整理文本中的差异。合并表头、图表和重要数字以原版为准。";
    progress.textContent = changes.length ? `${changes.length} 处差异位置。 ${note}` : `未发现文字差异。 ${note}`;
    let visible = 0;
    function addRows(limit) {
      const end = Math.min(changes.length, limit);
      const fragment = document.createDocumentFragment();
      for (const item of changes.slice(visible, end)) {
        const row = node("div", "", "diff-row");
        appendCell(row, item.old, "old", item.marks, stockCode, year, reading[year].first);
        appendCell(row, item.new, "new", item.marks, stockCode, year + 1, reading[year + 1].first);
        fragment.append(row);
      }
      display.append(fragment);
      visible = end;
      more.hidden = visible >= changes.length;
      showAll.hidden = more.hidden;
    }
    more.addEventListener("click", () => addRows(visible + 36));
    showAll.addEventListener("click", () => addRows(changes.length));
    addRows(36);
  };
  worker.onerror = () => {
    worker.terminate();
    progress.textContent = "文字对比暂不可用，可切回原版 PDF 对照。";
  };
  worker.postMessage({old: oldUnits, new: newUnits});
  return root;
}
