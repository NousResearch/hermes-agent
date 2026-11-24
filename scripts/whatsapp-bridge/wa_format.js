/**
 * Markdown -> WhatsApp formatter for the Hermes WhatsApp bridge.
 *
 * WHY THIS EXISTS
 * ---------------
 * The model is trained to answer in standard Markdown: `**bold**`, `# Headings`,
 * `| pipe | tables |`, `- bullets`, `[text](url)`. WhatsApp renders a DIFFERENT
 * (smaller) dialect:
 *
 *   bold          *text*        (ONE asterisk — `**text**` is NOT bold)
 *   italic        _text_
 *   strikethrough ~text~
 *   inline code   `text`
 *   code block    ```text```
 *
 * WhatsApp has NO headings and NO tables. So a raw Markdown answer reaches the
 * user as literal `**asterisks**`, literal `##`, and a wall of unaligned pipes —
 * exactly the "outputnya masih berantakan, ada yg miring ada tebel" complaint.
 *
 * WHAT IT DOES
 * ------------
 *   **bold** / __bold__   -> *bold*
 *   *italic*              -> _italic_        (markdown italic != WA bold!)
 *   _italic_              -> _italic_        (already correct)
 *   ~~strike~~            -> ~strike~
 *   # Heading             -> *Heading*       (WA has no headings)
 *   - item / * item       -> • item          (WA shows a literal "-")
 *   | a | b | tables      -> aligned monospace code block
 *   [text](url)           -> text (url)      (WA does not linkify []())
 *   `code` / ```blocks``` -> untouched       (same syntax in both)
 *
 * Code spans/blocks are extracted FIRST and restored LAST, so a `*` or `_`
 * inside code is never treated as emphasis.
 *
 * Dependency-free and unit-testable (mirrors reply_banner.js / owner_presence.js)
 * so the rules can be tested without Baileys.
 */

// Private-use sentinels: cannot collide with real chat text, survive the
// emphasis passes, and are swapped back to WhatsApp syntax at the very end.
const SENT = {
  BOLD_OPEN: '\uE000',
  BOLD_CLOSE: '\uE001',
  ITAL_OPEN: '\uE002',
  ITAL_CLOSE: '\uE003',
  STRIKE_OPEN: '\uE004',
  STRIKE_CLOSE: '\uE005',
};
const CODE_TOKEN = (i) => `\uE100${i}\uE101`;

/** Truthy-ish env parsing: undefined -> fallback; "0"/"false"/"off"/"no"/"" -> false. */
function envFlag(raw, fallback) {
  if (raw === undefined || raw === null || raw === '') return fallback;
  return !['0', 'false', 'off', 'no'].includes(String(raw).trim().toLowerCase());
}

/** Read formatter settings from the bridge environment. */
export function parseFormatConfig(env = process.env) {
  return {
    enabled: envFlag(env.WHATSAPP_FORMAT_MARKDOWN, true),
    // Render markdown tables as an aligned monospace code block (default) or as
    // a plain bullet list when the table is too wide for a phone screen.
    tablesAsCode: envFlag(env.WHATSAPP_FORMAT_TABLES_AS_CODE, true),
  };
}

/** Pull ```fenced``` blocks and `inline` code out of the text, returning the
 *  masked text plus the ordered list of originals to restore. */
function maskCode(text) {
  const store = [];
  let out = text;
  // Fenced blocks first (```...```), possibly multi-line, optional language tag.
  out = out.replace(/```[\s\S]*?```/g, (m) => {
    store.push(m);
    return CODE_TOKEN(store.length - 1);
  });
  // Then inline spans (`...`), single line, no newline inside.
  out = out.replace(/`[^`\n]+`/g, (m) => {
    store.push(m);
    return CODE_TOKEN(store.length - 1);
  });
  return { masked: out, store };
}

function unmaskCode(text, store) {
  return text.replace(/\uE100(\d+)\uE101/g, (_, i) => store[Number(i)] ?? '');
}

/** Convert a markdown table block into an aligned monospace code block. */
function renderTable(rows) {
  // rows: array of string[] (cells), first row = header, second = separator (dropped).
  const body = rows.filter((r) => !r.every((c) => /^:?-{2,}:?$/.test(c.trim())));
  if (!body.length) return '';
  const cols = Math.max(...body.map((r) => r.length));
  const widths = [];
  for (let c = 0; c < cols; c += 1) {
    widths[c] = Math.max(1, ...body.map((r) => (r[c] ?? '').trim().length));
  }
  const render = (r) =>
    r
      .map((cell, c) => (cell ?? '').trim().padEnd(widths[c]))
      .join(' | ')
      .replace(/\s+$/, '');
  const out = [];
  body.forEach((r, idx) => {
    out.push(render(r));
    if (idx === 0) out.push(widths.map((w) => '-'.repeat(w)).join('-+-'));
  });
  return '```\n' + out.join('\n') + '\n```';
}

/** Split a `| a | b |` row into trimmed cells. */
function splitRow(line) {
  let s = line.trim();
  if (s.startsWith('|')) s = s.slice(1);
  if (s.endsWith('|')) s = s.slice(0, -1);
  return s.split('|').map((c) => c.trim());
}

/** Detect and convert all markdown tables in a block of text. */
function convertTables(text, asCode = true) {
  const lines = text.split('\n');
  const out = [];
  let i = 0;
  while (i < lines.length) {
    const isRow = (l) => l.includes('|') && l.trim().startsWith('|');
    if (isRow(lines[i]) && i + 1 < lines.length && isRow(lines[i + 1])) {
      const sep = splitRow(lines[i + 1]);
      const isSeparator = sep.length > 0 && sep.every((c) => /^:?-{2,}:?$/.test(c));
      if (isSeparator) {
        const rows = [];
        let j = i;
        while (j < lines.length && isRow(lines[j])) {
          rows.push(splitRow(lines[j]));
          j += 1;
        }
        if (asCode) {
          out.push(renderTable(rows));
        } else {
          // Bullet fallback for very wide tables on a phone screen.
          const header = rows[0];
          rows.slice(2).forEach((r) => {
            const parts = r.map((cell, c) => `${header[c] ?? ''}: ${cell}`.trim());
            out.push('• ' + parts.join(' · '));
          });
        }
        i = j;
        continue;
      }
    }
    out.push(lines[i]);
    i += 1;
  }
  return out.join('\n');
}

/**
 * Convert one markdown string into WhatsApp-renderable text.
 * @param {string} input
 * @param {{tablesAsCode?: boolean}} [opts]
 */
export function markdownToWhatsApp(input, opts = {}) {
  const { tablesAsCode = true } = opts;
  let text = String(input ?? '');
  if (!text.trim()) return text;

  // 1. Protect code so emphasis passes never touch it.
  const { masked, store } = maskCode(text);
  text = masked;

  // 2. Tables (before emphasis: a cell may contain bold).
  text = convertTables(text, tablesAsCode);

  // 3. Emphasis, in an order that avoids re-matching what we just wrote.
  //    Bold first (two chars), then italic (one char), then strike.
  text = text.replace(/\*\*([^\n*]+?)\*\*/g, `${SENT.BOLD_OPEN}$1${SENT.BOLD_CLOSE}`);
  text = text.replace(/__([^\n_]+?)__/g, `${SENT.BOLD_OPEN}$1${SENT.BOLD_CLOSE}`);
  text = text.replace(/~~([^\n~]+?)~~/g, `${SENT.STRIKE_OPEN}$1${SENT.STRIKE_CLOSE}`);
  // Markdown single-asterisk italic -> WA underscore italic. Skip the asterisks
  // we just consumed by matching only what remains.
  text = text.replace(/(^|[^*])\*([^\n*]+?)\*(?!\*)/g, `$1${SENT.ITAL_OPEN}$2${SENT.ITAL_CLOSE}`);

  // 4. Headings -> bold line (WA has no heading levels).
  text = text.replace(/^[ \t]*#{1,6}[ \t]+(.+?)[ \t]*#*[ \t]*$/gm, `${SENT.BOLD_OPEN}$1${SENT.BOLD_CLOSE}`);

  // 5. Lists: markdown "- x" / "* x" / "+ x" -> "• x". Ordered lists ("1. x")
  //    already render fine in WhatsApp, so they are left alone.
  text = text.replace(/^([ \t]*)[-*+][ \t]+(\S)/gm, '$1• $2');

  // 6. Links: [text](url) -> text (url). Bare URLs are left for WA to linkify.
  text = text.replace(/\[([^\]\n]+)\]\((https?:\/\/[^)\s]+)\)/g, '$1 ($2)');

  // 7. Horizontal rules -> a WhatsApp-safe divider.
  text = text.replace(/^[ \t]*([-*_])\1{2,}[ \t]*$/gm, '━━━━━━━━━━━━━━');

  // 8. Collapse 3+ blank lines, tidy trailing spaces per line.
  text = text
    .split('\n')
    .map((l) => l.replace(/[ \t]+$/, ''))
    .join('\n')
    .replace(/\n{3,}/g, '\n\n')
    .trim();

  // 9. Swap sentinels for the real WhatsApp markers, then restore code.
  text = text
    .split(SENT.BOLD_OPEN).join('*')
    .split(SENT.BOLD_CLOSE).join('*')
    .split(SENT.ITAL_OPEN).join('_')
    .split(SENT.ITAL_CLOSE).join('_')
    .split(SENT.STRIKE_OPEN).join('~')
    .split(SENT.STRIKE_CLOSE).join('~');

  return unmaskCode(text, store);
}

/**
 * Build a formatter bound to a config, mirroring createBannerFormatter's shape
 * so the bridge can wire it identically.
 * @param {{enabled?: boolean, tablesAsCode?: boolean}} [opts]
 */
export function createWaFormatter({ enabled = true, tablesAsCode = true } = {}) {
  function format(message) {
    const raw = String(message ?? '');
    if (!enabled || !raw.trim()) return raw;
    return markdownToWhatsApp(raw, { tablesAsCode });
  }
  return { format };
}
