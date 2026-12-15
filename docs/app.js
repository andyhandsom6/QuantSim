import { buildPdfPane } from "./report-pdf.js?v=reader-4";
import { buildTextPane, buildDiffPane } from "./reading.js?v=reader-4";

const $ = (id) => document.getElementById(id);
const dimensions = [
  { key: "business", title: "主营业务与经营模式", detail: "产品、客户、渠道、市场和收入来源" },
  { key: "performance", title: "经营业绩与变动原因", detail: "已发生的营收、利润、现金流和业绩驱动因素" },
  { key: "outlook", title: "战略、投资与未来展望", detail: "未来预期、目标、投资和经营计划" },
  { key: "risk", title: "主要风险与应对", detail: "风险暴露、重要性、实际变化与管理措施" },
];
const levels = ["1", "2", "3", "4", "5", "NA"];
const requireReason = new Set(["1", "2", "NA"]);
const lookup = new Map();
const reportCache = new Map();
const readingCache = new Map();
const allowedNames = new Set([
  "762ffba9cdf9e7d4eeb3759870276367401a339802819985331e162ca654536d",
  "c052c90783679ae39cc45d857d79e7a651b15e66f4e20c111dd2ba417fe06439",
  "e586c276d284c6f36415bd1b43273277b0531b692be59dcea596048ee8554815",
]);
let viewMode = "pdf";
let readerIndex;
let viewRevision = 0;

let manifest, tasks, profile, currentTask;
let selectedPeriod = 0;

function element(tag, content = "", className = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = content;
  return node;
}

function button(label, action, className = "secondary") {
  const control = element("button", label, className);
  control.type = "button";
  control.addEventListener("click", action);
  return control;
}

function reportError(target, message = "") {
  target.textContent = message;
  target.hidden = !message;
}

function storageKey(name) {
  return `quantsim/mda/${manifest.batch}/${name.normalize("NFKC").trim()}`;
}

function saveProfile() {
  try {
    localStorage.setItem(storageKey(profile.name), JSON.stringify(profile));
  } catch {
    reportError($("app-error"), "浏览器存储不可用。请在离开页面前用「备份进度」保存本次评分。");
    return false;
  }
  return true;
}

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`读取数据失败（HTTP ${response.status}）`);
  return response.json();
}

function cleanRecord(item) {
  const values = {};
  const notes = {};
  for (const { key } of dimensions) {
    const score = item.values?.[key];
    if (levels.includes(score)) values[key] = score;
    const note = item.notes?.[key];
    if (typeof note === "string") notes[key] = note.slice(0, 500);
  }
  const record = { values, notes, complete: false, at: "" };
  record.complete = item.complete === true && omissions(record).length === 0;
  if (typeof item.at === "string" && Number.isFinite(Date.parse(item.at))) record.at = item.at;
  return record;
}

function validatedProfile(data, name) {
  if (data.batch !== manifest.batch || data.name !== name || !data.records || typeof data.records !== "object")
    throw new Error("这份进度与当前姓名或评分批次不匹配。");
  const records = {};
  for (const task of tasks) {
    const item = data.records[task.id];
    if (item && typeof item === "object") records[task.id] = cleanRecord(item);
  }
  return { batch: manifest.batch, name, records };
}

function omissions(record) {
  return dimensions.filter(({ key }) => {
    const value = record.values[key];
    return !levels.includes(value) || (requireReason.has(value) && !record.notes[key]?.trim());
  });
}

function completedTasks() {
  return tasks.filter((task) => profile.records[task.id]?.complete);
}

async function startLogin(event) {
  event.preventDefault();
  reportError($("login-error"));
  const name = $("name").value.normalize("NFKC").trim();
  if (!name) {
    reportError($("login-error"), "请输入姓名。");
    return;
  }
  $("enter").disabled = true;
  try {
    const hash = await crypto.subtle.digest("SHA-256", new TextEncoder().encode("quantsim:2022-2025:group-1:" + name));
    const encoded = Array.from(new Uint8Array(hash), (byte) => byte.toString(16).padStart(2, "0")).join("");
    if (!allowedNames.has(encoded)) {
      reportError($("login-error"), "姓名未列入本组评分名单，请核对姓名。");
      return;
    }
  } catch {
    reportError($("login-error"), "姓名校验不可用，请通过评分网页的 HTTPS 地址进入。");
    return;
  } finally {
    $("enter").disabled = false;
  }
  let stored = null;
  try {
    stored = localStorage.getItem(storageKey(name));
  } catch {
    reportError($("app-error"), "浏览器存储不可用。请定期导出备份。");
  }
  try {
    profile = stored ? validatedProfile(JSON.parse(stored), name) :
      { batch: manifest.batch, name, records: {} };
  } catch {
    reportError($("login-error"), "此浏览器中的进度无法读取。可以用此前下载的备份恢复。");
    profile = { batch: manifest.batch, name, records: {} };
  }
  $("display-name").textContent = profile.name;
  $("account").hidden = false;
  renderRoute();
}

function renderTasks() {
  currentTask = null;
  const count = completedTasks().length;
  $("progress").value = count;
  $("progress-text").textContent = `已完成 ${count} / ${tasks.length} 组。每个跨度 10 组。`;
  $("export").disabled = count === 0;
  $("backup").disabled = Object.keys(profile.records).length === 0;
  $("batch-id").textContent = `样本编号 ${manifest.batch}`;
  const periods = manifest.years.slice(0, -1).map((year, index) => {
    const count = tasks.filter((task) => task.period === index && profile.records[task.id]?.complete).length;
    const node = button(`${year}–${year + 1} · ${count}/10`, () => {
      selectedPeriod = index;
      renderTasks();
    });
    node.setAttribute("aria-pressed", String(selectedPeriod === index));
    return node;
  });
  $("periods").replaceChildren(...periods);
  const cards = tasks.filter((task) => task.period === selectedPeriod).map((task) => {
    const card = element("a", "", "task-card");
    card.href = `#compare/${task.id}`;
    const record = profile.records[task.id];
    const hasDraft = record && (Object.keys(record.values).length > 0 ||
      Object.values(record.notes).some((note) => note.trim()));
    card.append(
      element("strong", task.name),
      element("span", task.code, "muted"),
      element("span", record?.complete ? "已完成" : hasDraft ? "草稿" : "待评分",
        record?.complete ? "status complete" : "status")
    );
    return card;
  });
  $("task-list").replaceChildren(...cards);
}

function renderFields(record) {
  const nodes = dimensions.map(({ key, title, detail }) => {
    const group = element("fieldset");
    const desc = element("p", detail, "dim-description");
    desc.id = `desc-${key}`;
    group.setAttribute("aria-describedby", desc.id);
    const choices = element("div", "", "choices");
    const reason = element("label", "证据或判分说明", "reason");
    const note = element("textarea");
    note.name = `${key}-note`;
    note.rows = 1;
    note.maxLength = 500;
    note.placeholder = "1、2 分或 N/A 需说明，可填写 PDF 页码";
    note.value = record.notes[key] ?? "";
    reason.append(note);
    for (const level of levels) {
      const label = element("label");
      const radio = element("input");
      radio.type = "radio";
      radio.name = key;
      radio.value = level;
      radio.checked = record.values[key] === level;
      radio.setAttribute("aria-label", level === "NA" ? "无法评分 N/A" : `${level} 分`);
      label.append(radio, element("span", level === "NA" ? "N/A" : level));
      choices.append(label);
    }
    group.append(element("legend", title), desc, choices, reason);
    return group;
  });
  $("dimensions").replaceChildren(...nodes);
}

function renderReview(task) {
  currentTask = task;
  selectedPeriod = task.period;
  $("task-title").textContent = task.name;
  $("task-meta").textContent = `${task.code} · ${task.year}–${task.year + 1}`;
  $("review-company").value = task.code;
  $("review-period").value = String(task.year);
  updateCompanyNavigation(task.companyIndex);
  $("export-note").hidden = true;
  reportError($("score-error"));
  const record = profile.records[task.id] ?? {values: {}, notes: {}, complete: false, at: ""};
  renderFields(record);
  $("save-status").textContent = record.complete ? "已完成。修改后请重新确认。" : "填写内容会保存为草稿。";
  $("save-score").disabled = true;
  renderReading();
}

function cachedJSON(cache, code, folder) {
  if (!cache.has(code)) {
    cache.set(code, getJSON(`./${folder}/${code}.json`).catch((error) => {
      cache.delete(code);
      throw error;
    }));
  }
  return cache.get(code);
}

async function renderReading() {
  const task = currentTask;
  const mode = viewMode;
  const revision = ++viewRevision;
  for (const control of $("reader-modes").querySelectorAll("button"))
    control.setAttribute("aria-pressed", String(control.dataset.mode === mode));
  const region = $("reports");
  region.classList.toggle("diff-area", mode === "diff");
  region.replaceChildren(element("p", "正在读取年报…", "muted"));
  region.setAttribute("aria-busy", "true");
  try {
    if (mode === "pdf") {
      readerIndex ??= getJSON("./reading/index.json").catch(() => {
        readerIndex = null;
        return null;
      });
      const index = (await readerIndex)?.[task.code];
      if (revision !== viewRevision || currentTask?.id !== task.id) return;
      if (index) {
        region.replaceChildren(...[task.year, task.year + 1].map((year) =>
          buildPdfPane(year, index[year], index[year], task.code)));
        $("save-score").disabled = false;
        return;
      }
    }
    const [reports, reading] = await Promise.all([
      cachedJSON(reportCache, task.code, "data"),
      cachedJSON(readingCache, task.code, "reading").catch(() => null),
    ]);
    if (revision !== viewRevision || currentTask?.id !== task.id) return;
    const years = [task.year, task.year + 1];
    if (mode === "diff") {
      region.replaceChildren(buildDiffPane(task.year, reports, reading, task.code));
    } else {
      const renderer = mode === "pdf" ? buildPdfPane : buildTextPane;
      region.replaceChildren(...years.map((year) => renderer(year, reports[year], reading?.[year], task.code)));
    }
    $("save-score").disabled = false;
  } catch {
    if (revision !== viewRevision || currentTask?.id !== task.id) return;
    region.replaceChildren(element("p", "年报读取失败。", "notice error"),
      button("重试读取", renderReading));
  } finally {
    if (revision === viewRevision && currentTask?.id === task.id) region.setAttribute("aria-busy", "false");
  }
}

function readForm(complete) {
  const data = new FormData($("score-form"));
  const values = {};
  const notes = {};
  for (const { key } of dimensions) {
    const value = data.get(key);
    if (levels.includes(value)) values[key] = value;
    notes[key] = String(data.get(`${key}-note`) ?? "").slice(0, 500);
  }
  return { values, notes, complete, at: new Date().toISOString() };
}

function saveDraft() {
  if (!profile || !currentTask) return;
  profile.records[currentTask.id] = readForm(false);
  const persisted = saveProfile();
  $("save-status").textContent = persisted ? "草稿已保存在本浏览器。" : "草稿仅保留在当前页面。";
  reportError($("score-error"));
}

function saveScore(event) {
  event.preventDefault();
  if (!profile || !currentTask) return;
  const record = readForm(true);
  const missing = omissions(record);
  if (missing.length) {
    reportError($("score-error"), `请补齐 ${missing.map((dim) => dim.title).join("、")} 的评分或依据。`);
    return;
  }
  profile.records[currentTask.id] = record;
  const persisted = saveProfile();
  $("save-status").textContent = persisted ? "本组已完成并保存。" : "本组已完成，请备份后再离开。";
  reportError($("score-error"));
}

function renderRoute() {
  $("login").hidden = !!profile;
  const target = lookup.get(location.hash.replace(/^#compare\//, ""));
  $("tasks").hidden = !profile || !!target;
  $("review").hidden = !profile || !target;
  if (!profile) {
    currentTask = null;
    return;
  }
  if (target && currentTask?.id !== target.id) renderReview(target);
  if (!target) renderTasks();
  window.scrollTo(0, 0);
}

function goToTask(code, year) {
  if (!lookup.has(`${code}-${year}`)) return;
  location.hash = `compare/${code}-${year}`;
  renderRoute();
}

function updateCompanyNavigation(index) {
  $("previous").disabled = index === 0;
  $("next").disabled = index === manifest.companies.length - 1;
}

function moveCompany(offset) {
  const target = manifest.companies[currentTask.companyIndex + offset];
  if (target) goToTask(target.code, currentTask.year);
}

function setReviewOptions() {
  $("review-company").replaceChildren(...manifest.companies.map(({code, name}) => {
    const option = element("option", name);
    option.value = code;
    return option;
  }));
  $("review-period").replaceChildren(...manifest.years.slice(0, -1).map((year) => {
    const option = element("option", `${year}–${year + 1}`);
    option.value = String(year);
    return option;
  }));
  $("review-company").addEventListener("change", () => goToTask($("review-company").value, currentTask.year));
  $("review-period").addEventListener("change", () => goToTask(currentTask.code, $("review-period").value));
}

function downloadFile(body, type, name) {
  const url = URL.createObjectURL(new Blob([body], { type }));
  const a = element("a");
  a.href = url;
  a.download = name;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function csvCell(value) {
  let text = String(value ?? "");
  if (/^(\s*[=+@-]|[\t\r\n])/.test(text)) text = "'" + text;
  return '"' + text.replaceAll('"', '""') + '"';
}

function filename(label, suffix) {
  const safeName = profile.name.replace(/[<>:"/\\|?*\p{C}]/gu, "_");
  return `${label}-${safeName}-${manifest.batch}.${suffix}`;
}

function exportCSV() {
  const done = completedTasks();
  const cols = ["评分人", "样本编号", "股票代码", "公司", "上年财年", "本年财年"];
  const metrics = dimensions.flatMap((dim) => [dim.title, `${dim.title}依据`]);
  const rows = [cols.concat(metrics, ["四维等权总分", "有效维度数", "保存时间"])];
  for (const task of done) {
    const record = profile.records[task.id];
    const ratings = dimensions.map(({ key }) => record.values[key]).filter((value) => value !== "NA").map(Number);
    const mean = ratings.length === dimensions.length ? (ratings.reduce((a, b) => a + b, 0) / ratings.length).toFixed(2) : "";
    rows.push([profile.name, manifest.batch, task.code, task.name, task.year, task.year + 1,
      ...dimensions.flatMap(({ key }) => [record.values[key] === "NA" ? "N/A" : record.values[key], record.notes[key]]),
      mean, ratings.length, record.at]);
  }
  downloadFile("\ufeff" + rows.map((row) => row.map(csvCell).join(",")).join("\r\n") + "\r\n",
    "text/csv;charset=utf-8", filename("QuantSim评分", "csv"));
  reportError($("export-note"), `已导出 ${done.length} 组完成的评分，请通过组内渠道把 CSV 发给组长。`);
}

async function restoreProfile(event) {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = "";
  try {
    if (file.size > 1_000_000) throw new Error("备份文件太大。");
    const name = profile.name;
    const restored = validatedProfile(JSON.parse(await file.text()), name);
    if (profile?.name !== name) return;
    for (const [id, record] of Object.entries(restored.records)) {
      const local = profile.records[id];
      if (!local || record.at > local.at) profile.records[id] = record;
    }
    saveProfile();
    renderTasks();
    reportError($("export-note"), "已按保存时间合并备份。");
  } catch (error) {
    reportError($("export-note"), error.message);
  }
}

async function main() {
  $("enter").disabled = true;
  $("login-storage").textContent = "同一浏览器输入同一姓名可续填。评分完成后导出 CSV 交给组长。";
  try {
    manifest = await getJSON("./data/manifest.json");
    if (manifest.companies.length !== 10 || manifest.years.join(",") !== "2022,2023,2024,2025")
      throw new Error("评分样本清单无效。");
    tasks = manifest.years.slice(0, -1).flatMap((year, period) =>
      manifest.companies.map((company, companyIndex) => ({ ...company, companyIndex, year, period, id: `${company.code}-${year}` })));
    tasks.forEach((task) => lookup.set(task.id, task));
    setReviewOptions();
    $("login-form").addEventListener("submit", startLogin);
    for (const control of $("reader-modes").querySelectorAll("button")) {
      control.addEventListener("click", () => {
        if (!currentTask || viewMode === control.dataset.mode) return;
        viewMode = control.dataset.mode;
        renderReading();
      });
    }
    $("logout").addEventListener("click", () => {
      profile = null;
      $("account").hidden = true;
      location.hash = "tasks";
      renderRoute();
      $("name").select();
    });
    $("previous").addEventListener("click", () => moveCompany(-1));
    $("next").addEventListener("click", () => moveCompany(1));
    $("score-form").addEventListener("input", saveDraft);
    $("score-form").addEventListener("submit", saveScore);
    $("export").addEventListener("click", exportCSV);
    $("backup").addEventListener("click", () =>
      downloadFile(JSON.stringify(profile), "application/json", filename("QuantSim进度", "json")));
    $("restore").addEventListener("change", restoreProfile);
    window.addEventListener("hashchange", renderRoute);
    $("enter").disabled = false;
  } catch (error) {
    reportError($("app-error"), `${error.message}，请刷新页面重试。`);
  }
}
main();
