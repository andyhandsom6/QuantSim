/* global Diff, importScripts, postMessage */
importScripts("./vendor/jsdiff.min.js");

function bigrams(text) {
  const chars = Array.from(text);
  const result = new Set();
  for (let i = 1; i < chars.length; i++) result.add(chars[i - 1] + chars[i]);
  return result;
}

function overlap(a, b) {
  const x = bigrams(a.key);
  const y = bigrams(b.key);
  let shared = 0;
  for (const pair of x) if (y.has(pair)) shared++;
  return x.size + y.size ? 2 * shared / (x.size + y.size) : 0;
}

self.onmessage = ({data}) => {
  try {
    const parts = Diff.diffArrays(data.old, data.new, {
      comparator: (left, right) => left.key === right.key,
      timeout: 2400,
    });
    if (!parts) {
      postMessage({error: "这组报告的文字差异过多，自动对齐未完成。可切换到整理文本按页对照。"});
      return;
    }
    const rows = [];
    const segmenter = typeof Intl.Segmenter === "function" ? new Intl.Segmenter("zh", {granularity: "word"}) : undefined;
    let removed = [], added = [];
    function flush() {
      let i = 0, j = 0;
      while (i < removed.length || j < added.length) {
        const oldUnit = removed[i], newUnit = added[j];
        if (oldUnit && newUnit && overlap(oldUnit, newUnit) >= .36) {
          const marks = Diff.diffWords(oldUnit.text, newUnit.text, {intlSegmenter: segmenter, timeout: 35});
          rows.push({old: oldUnit, new: newUnit, marks});
          i++; j++;
        } else if (oldUnit && newUnit && added[j + 1] && overlap(oldUnit, added[j + 1]) >= .36) {
          rows.push({new: added[j++]});
        } else if (oldUnit && newUnit && removed[i + 1] && overlap(removed[i + 1], newUnit) >= .36) {
          rows.push({old: removed[i++]});
        } else {
          if (oldUnit) rows.push({old: removed[i++]});
          if (newUnit) rows.push({new: added[j++]});
        }
      }
      removed = []; added = [];
    }
    for (const part of parts) {
      if (part.removed) removed.push(...part.value);
      else if (part.added) added.push(...part.value);
      else flush();
    }
    flush();
    postMessage({rows});
  } catch {
    postMessage({error: "文字对比暂不可用，可切回原版 PDF 核对。"});
  }
};
