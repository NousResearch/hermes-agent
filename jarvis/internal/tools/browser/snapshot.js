(maxText, maxElements) => {
  const mark = "data-jarvis-ref";
  document.querySelectorAll(`[${mark}]`).forEach((e) => e.removeAttribute(mark));
  const clean = (s) => String(s || "").replace(/\s+/g, " ").trim().slice(0, 120);
  const label = (e) =>
    clean(e.getAttribute("aria-label")) || clean(e.labels && e.labels[0] && e.labels[0].innerText) || clean(e.innerText) ||
    clean(/^(submit|button|reset)$/.test(e.type) && e.value) || clean(e.placeholder) || clean(e.title) ||
    clean(e.querySelector && e.querySelector("img[alt]") && e.querySelector("img[alt]").alt) || clean(e.name) || clean(e.id);
  const kind = (e) => {
    const tag = e.tagName.toLowerCase();
    if (e.getAttribute("role")) return clean(e.getAttribute("role"));
    if (tag === "a") return "link";
    if (tag === "input") return /^(submit|button|reset|image)$/.test(e.type) ? "button" : `${e.type} field`;
    return tag === "textarea" ? "text field" : tag;
  };
  const value = (e) => {
    if (e.type === "password") return e.value ? "(filled)" : "";
    if (e.type === "checkbox" || e.type === "radio") return e.checked ? "checked" : "unchecked";
    if (e.tagName === "SELECT") return clean(e.selectedOptions[0] && e.selectedOptions[0].text);
    return /^(INPUT|TEXTAREA)$/.test(e.tagName) && !/^(submit|button|reset)$/.test(e.type) ? clean(e.value) : "";
  };
  const wanted = 'a[href],button,input:not([type=hidden]),select,textarea,summary,[role=button],[role=link],[role=checkbox],[role=tab],[role=menuitem],[role=option],[onclick],[contenteditable=true]';
  const elements = [];
  let more = 0;
  for (const e of document.querySelectorAll(wanted)) {
    const box = e.getBoundingClientRect();
    const style = getComputedStyle(e);
    if (box.width < 2 || box.height < 2 || style.visibility === "hidden" || e.disabled) continue;
    if (elements.length === maxElements) { more++; continue; }
    const ref = `e${elements.length + 1}`;
    e.setAttribute(mark, ref);
    elements.push({ ref, kind: kind(e), label: label(e), value: value(e) });
  }
  const text = document.body ? document.body.innerText.replace(/\n{3,}/g, "\n\n").trim() : "";
  return { url: location.href, title: clean(document.title), text: text.slice(0, maxText), cut: text.length > maxText, elements, more };
}
