/**
 * Deterministic reply banner for the WhatsApp bridge.
 *
 * The assistant's auto-replies used to be decorated by the model itself, so the
 * shape drifted from message to message ("Jarvis here…", a bare paragraph, or
 * nothing at all). This module makes the frame CODE, not prose: every auto-reply
 * the bridge sends to a non-owner chat is wrapped in the same header / divider /
 * footer, so the recipient always knows they are talking to Jarvis.
 *
 * Two rules keep it from becoming noise ("canggih tapi jangan lebay"):
 *
 *  1. Per-chat cooldown — the banner is stamped only when the chat has been
 *     quiet for `cooldownMs`. A live back-and-forth therefore shows the frame
 *     once at the top of the burst, not on every single bubble.
 *  2. Idempotence — a message that already starts with the header is returned
 *     untouched. The bridge formats the same text again on every `/edit`
 *     (streaming), and a re-added header would otherwise stack.
 *
 * Owner chats are excluded by the caller through `skip` (Pahri knows it is his
 * own bot; the frame would be pure noise to him).
 *
 * Kept dependency-free and unit-testable (mirrors owner_presence.js /
 * saved_contacts.js) so the framing rules can be tested without Baileys.
 */

export const DEFAULT_HEADER = '🤖 *Jarvis* · asisten otomatis Pahri';
export const PUBLIC_HEADER = '🤖 *Jarvis* · asisten otomatis';
export const DEFAULT_DIVIDER = '━━━━━━━━━━━━━━━━━━━━';
export const DEFAULT_FOOTER = '> _pesan otomatis dari Jarvis_';
export const DEFAULT_DM_FOOTER = '> _pesan otomatis dari Jarvis · reply pesan ini atau sebut "jarvis"_';

/**
 * Lines the MODEL wrote that duplicate the banner we stamp ourselves.
 *
 * Even with the banner in SOUL.md's "don't do this" list the model sometimes
 * opens with its own "🤖 Jarvis - asisten otomatis Pahri" line, which would then
 * sit directly above ours — a double header. Since the frame is code-owned now,
 * strip a leading self-introduction line and a trailing "pesan otomatis" footer
 * before stamping, so the delivered shape is identical no matter what the model
 * added.
 */
const SELF_HEADER_RE = /^\s*(?:[\p{Extended_Pictographic}\uFE0F\s_*~]*)(jarvis|hermes)(?![a-zA-Z0-9])[^\n]*$/iu;
const SELF_FOOTER_RE = /^\s*>?\s*[_*~]*\s*(pesan otomatis|automatic message)[^\n]*$/i;
const DIVIDER_ONLY_RE = /^\s*[━─—-]{4,}\s*$/;

/** Remove a model-written banner so ours is the only one. */
export function stripSelfBanner(text) {
  const lines = String(text ?? '').split('\n');
  // Leading: self-intro line(s), optional divider, blank lines between them.
  let start = 0;
  while (start < lines.length) {
    const line = lines[start];
    if (SELF_HEADER_RE.test(line) || DIVIDER_ONLY_RE.test(line) || !line.trim()) {
      start += 1;
      continue;
    }
    break;
  }
  // Trailing: "pesan otomatis …" footer (with optional blank line before it).
  let end = lines.length;
  while (end > start) {
    const line = lines[end - 1];
    if (SELF_FOOTER_RE.test(line) || !line.trim()) {
      end -= 1;
      continue;
    }
    break;
  }
  return lines.slice(start, end).join('\n').trim();
}

/** Truthy-ish env parsing: undefined -> fallback; "0"/"false"/"off"/"no"/"" -> false. */
function envFlag(raw, fallback) {
  if (raw === undefined || raw === null || raw === '') return fallback;
  return !['0', 'false', 'off', 'no'].includes(String(raw).trim().toLowerCase());
}

/** Read banner settings from the bridge environment. */
export function parseBannerConfig(env = process.env) {
  const cooldownSeconds = Number(env.WHATSAPP_BANNER_COOLDOWN_SECONDS ?? 0);
  return {
    enabled: envFlag(env.WHATSAPP_BANNER_ENABLED, true),
    header: env.WHATSAPP_BANNER_HEADER ?? DEFAULT_HEADER,
    divider: env.WHATSAPP_BANNER_DIVIDER ?? DEFAULT_DIVIDER,
    footer: env.WHATSAPP_BANNER_FOOTER ?? DEFAULT_FOOTER,
    cooldownMs: Number.isFinite(cooldownSeconds) && cooldownSeconds >= 0
      ? cooldownSeconds * 1000
      : 0,
  };
}

/**
 * Build the formatter.
 * @param {object}   opts
 * @param {boolean}  opts.enabled      master switch
 * @param {string}   opts.header       first line ('' disables the header block)
 * @param {string}   opts.divider      rule under the header ('' omits it)
 * @param {string}   opts.footer       last line ('' disables it)
 * @param {number}   opts.cooldownMs   quiet window per chat before the banner repeats
 * @param {Function} opts.skip         (chatId) => true to never frame this chat
 * @param {Function} opts.now          injectable clock (tests)
 */
export function createBannerFormatter({
  enabled = true,
  header = DEFAULT_HEADER,
  divider = DEFAULT_DIVIDER,
  footer = DEFAULT_FOOTER,
  // 0 = frame EVERY reply. The owner asked for one consistent shape across all
  // auto-generated responses, so there is no per-chat cooldown by default.
  cooldownMs = 0,
  skip = () => false,
  now = Date.now,
  log = () => {},
} = {}) {
  /** chatId -> epoch ms of the last framed send */
  const lastFramedAt = new Map();

  function decorate(chatId, message, options = {}) {
    const raw = String(message ?? '');
    if (!enabled || !raw.trim()) return raw;
    if (skip(chatId)) return raw;

    const isSaved = options.isSaved !== undefined ? Boolean(options.isSaved) : true;
    const activeHeader = options.header !== undefined
      ? options.header
      : (isSaved ? header : PUBLIC_HEADER);
    const activeFooter = options.footer !== undefined
      ? options.footer
      : footer;

    // Idempotent: an already-framed message (e.g. a re-formatted /edit) passes through.
    if ((header && raw.startsWith(header)) || (PUBLIC_HEADER && raw.startsWith(PUBLIC_HEADER))) return raw;

    // The model sometimes writes its own header/footer. Drop those first, or the
    // reply would carry two banners. See stripSelfBanner.
    const text = stripSelfBanner(raw);
    if (!text) return raw;

    const key = String(chatId ?? '');
    const t = now();
    // A chat that has never been framed is always framed: compare only against a
    // real previous stamp, never a `?? 0` sentinel (which would treat the first
    // message as "inside the cooldown" whenever the clock reads below cooldownMs).
    const prev = lastFramedAt.get(key);
    if (cooldownMs > 0 && prev !== undefined && t - prev < cooldownMs) return text;
    lastFramedAt.set(key, t);

    const lines = [];
    if (activeHeader) lines.push(activeHeader);
    if (divider) lines.push(divider);
    lines.push(text);
    if (activeFooter) lines.push('', activeFooter);
    const framed = lines.join('\n');
    log(`[bridge] reply banner stamped for ${key}`);
    return framed;
  }

  /** Forget one chat's cooldown (undefined = forget all). */
  function reset(chatId) {
    if (chatId === undefined) lastFramedAt.clear();
    else lastFramedAt.delete(String(chatId));
  }

  return { decorate, reset, trackedChats: () => lastFramedAt.size };
}
