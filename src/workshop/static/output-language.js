// Gradio streams status and result HTML independently of the static UI controls.
// Keep the original text per node so changing language never re-runs a model job.
(enabled) => {
  const root = document.querySelector("#workshop-english").closest(".gradio-container");
  root.restoreWorkshopLanguage?.();
  root.lang = enabled ? "en" : "cs";
  if (!enabled) return;
  const words = new Map(Object.entries(OUTPUT_TRANSLATIONS));
  const keys = [...words.keys()].sort((a, b) => b.length - a.length);
  const pattern = new RegExp(keys.map(key => key.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|"), "gu");
  const scope = ".workshop-summary, .workshop-state, .workshop-results, .gpu-usage, .model-status, .operation-progress";
  const originals = new WeakMap();
  function visit(node, restore = false) {
    if (node.nodeType !== Node.TEXT_NODE) {
      if (node.nodeType !== Node.ELEMENT_NODE) return;
      const progress = node.matches("progress") ? [node] : node.querySelectorAll("progress[aria-label]");
      for (const bar of progress) {
        const label = bar.getAttribute("aria-label");
        if (restore && originals.has(bar)) bar.setAttribute("aria-label", originals.get(bar));
        else if (words.has(label)) {
          originals.set(bar, label);
          bar.setAttribute("aria-label", words.get(label));
        }
      }
      const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
      while (walker.nextNode()) visit(walker.currentNode, restore);
      return;
    }
    const parent = node.parentElement;
    if (!parent?.closest(scope)) return;
    const saved = originals.get(node);
    if (saved && node.data === saved.english) {
      if (restore) node.data = saved.original;
      return;
    }
    if (restore) return;
    // Keep literal questions, subjects, chat text and model answers untouched.
    if (parent.closest(".result-text")) return;
    if (parent.closest(".workshop-state strong") && node.data !== "Rozhraní je připravené.") return;
    if (parent.closest(".workshop-summary strong") && !words.has(node.data.replace(/:$/, "")) && !words.has(node.data)) return;
    const original = node.data;
    const english = original.replace(pattern, key => {
      // Short values must match the whole field (e.g. Ne vs. Nejprve).
      if (key.length <= 3 && key !== "po:" && original.trim() !== key && !original.endsWith(" " + key)) return key;
      return words.get(key);
    });
    if (english !== original) {
      originals.set(node, {original, english});
      node.data = english;
    }
  }
  visit(root);
  const observer = new MutationObserver(records => {
    for (const record of records) {
      if (record.type === "characterData") visit(record.target);
      for (const child of record.addedNodes) visit(child);
    }
  });
  observer.observe(root, {childList: true, characterData: true, subtree: true});
  root.restoreWorkshopLanguage = () => {
    observer.disconnect();
    visit(root, true);
    delete root.restoreWorkshopLanguage;
  };
}
