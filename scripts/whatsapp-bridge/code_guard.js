/**
 * Heavy source-code guardrail.
 *
 * WHY THIS EXISTS
 * ---------------
 * A SOUL instruction alone was not enough: a friend asked for a full-stack
 * e-commerce system and the model happily wrote pages of source code into the
 * WhatsApp chat. Beyond being noisy, dumping that much code risks the account
 * getting reported/limited. This module is the *technical* backstop: a
 * deterministic classifier that (a) recognises heavy build requests coming
 * from non-owner senders, and (b) recognises heavy code DUMPS about to be sent
 * to a non-owner chat. The bridge refuses both, so the behaviour does not
 * depend on the model obeying its prompt.
 *
 * Pure functions only — no I/O, no globals — so it is cheap to unit test.
 *
 * HISTORY (why it looks paranoid)
 * -------------------------------
 * v1 only matched Indonesian build verbs ("bikin/buatin") plus a system noun,
 * and only measured FENCED code. Red-teaming showed two real holes:
 *   * inbound  — "i need an ecommerce website", "can you build a marketplace
 *                app", "kerjain sistem penjualan" all slipped through (no
 *                "bikin", or English verb, or a desire verb).
 *   * outbound — 20–30 lines of UNFENCED code (or many small fenced blocks)
 *                stayed under the char threshold and leaked — exactly the
 *                drip-feed shape a long reply is chunked into.
 * v2 widens the verbs/nouns (ID + EN) and adds a line-based code detector that
 * does not need fences at all.
 */

/** Tunables. All lengths are characters unless noted. */
export const CODE_GUARD_DEFAULTS = {
  // Fenced-code rules.
  totalFencedChars: 1200,   // sum of all fenced-block content
  singleBlockChars: 800,    // one block this big is already a dump
  manyBlocks: 3,            // this many blocks…
  manyBlocksChars: 600,     // …this total, is a dump
  // Fence-less rules (the chunked / plain-dump shape).
  minCodeLines: 12,         // at least this many code-shaped lines…
  minCodeChars: 250,        // …this many chars in them…
  minCodeRatio: 0.55,       // …and this share of all non-empty lines
  // Very long messages dominated by code-ish lines.
  plainChars: 3000,
  plainRatio: 0.3,
};

/**
 * Verbs that ask the assistant to BUILD / WRITE / DELIVER something.
 * Indonesian + English. `in|kan` covers bikin/bikinin/bikinkan etc.
 *
 * NOTE: bare "buat" is deliberately NOT here. In casual Indonesian "buat" is
 * also the preposition "for/untuk" ("buat kelola semuanya"), so treating it as
 * a build verb flagged plain explanations. The build sense of "buat" is caught
 * separately, only when it is immediately followed by a system/code noun.
 */
const BUILD_VERB_SRC = 'bikin(?:in|kan)?|buat(?:in|kan)|generate|koding(?:in|kan)?|ngoding|coding(?:in|kan)?|program(?:in|kan)?|develop(?:kan)?|tulis(?:in|kan)?|rancang(?:in)?|build|create|make|code|write|implement|desain(?:in|kan)?|scaffold|set ?up|setup';
const BUILD_VERBS = new RegExp(`(?:\\b(?:${BUILD_VERB_SRC})\\b)`, 'i');

/**
 * A build verb that is NEGATED ("gabisa bikin api key", "nggak bisa bikin
 * website", "can't build") is a statement about CAPABILITY, not a request to
 * build anything. Reading it as an ask produced a real false positive: a friend
 * mused "Free kan gabisa bikin api key" (he was asking whether Pahri's
 * CodeBuddy was the Pro tier) and the guard declined a request he never made.
 * Suppress the BUILD signal when the verb is directly negated; a genuine ask in
 * the same breath is still caught by the desire-verb / code-delivery rules.
 */
const NEGATION_SRC = "gabisa|ga\\s*bisa|gak\\s*bisa|nggak\\s*bisa|ngga\\s*bisa|engga\\s*bisa|enggak\\s*bisa|kaga\\s*bisa|tidak\\s*bisa|belum\\s*bisa|can'?t|cannot|won'?t|unable|gausah|ga\\s*usah|gak\\s*usah|nggak\\s*usah|jangan|bukan|tidak|\\bga\\b|\\bgak\\b|\\bnggak\\b|\\bngga\\b|\\bengga\\b|\\bno\\b|\\bnot\\b";
// Global so negated verbs can be STRIPPED (not merely detected). Suppression
// must be local: in "gua gak bisa bikin sendiri, bikinin gua rest api dong" the
// first (negated) verb is a capability statement but the second is a real ask —
// a whole-message "is there a negation?" test would swallow the ask too.
const NEGATED_BUILD_RE = new RegExp(`(?:${NEGATION_SRC})(?:\\s+\\w+){0,3}\\s+(?:\\b(?:${BUILD_VERB_SRC})\\b)`, 'gi');

/**
 * "I want / I need / please do it" verbs. Combined with a system noun these are
 * just as much a build request as an explicit verb.
 */
const DESIRE_VERBS = /(?:\b(?:butuh(?:in|kan)?|minta(?:in)?|pengen|pingin|kerjain(?:in)?|cariin|bantuin|tolong|need|want|require|help ?me)\b)/i;

/** Source string for system nouns, reused to build the adjacency pattern. */
const SYSTEM_NOUN_SRC = 'sistem|aplikasi|app|apps|website|web|landing page|web ?app|webapp|toko online|e-?commerce|marketplace|full ?stack|back ?end|front ?end|rest ?api|api|crud|database|db|schema|dashboard|admin panel|cms|microservice|mobile app|aplikasi android|aplikasi mobile|android|bot|chatbot|scraper|scraping|absensi|kasir|point of sale|pos|inventaris|inventory|penjualan|keuangan|payroll|perpus(?:takaan)?|erp|crm|lms|portfolio|blog|store|shop|saas|extension';

/** Nouns that name something which normally needs a lot of source code. */
const SYSTEM_NOUNS = new RegExp(`(?:\\b(?:${SYSTEM_NOUN_SRC})\\b)`, 'i');

/**
 * Build sense of bare "buat": only when a system noun follows within a couple
 * of words ("buat website", "buat gua sistem kasir"). A prepositional "buat"
 * ("buat kelola semuanya") does not match, so explanations stay untouched.
 */
const BARE_BUAT_SYSTEM = new RegExp(`\\bbuat\\s+(?:\\w+\\s+){0,2}(?:${SYSTEM_NOUN_SRC})\\b`, 'i');

/** Words that are code themselves ("bikin fungsi", "kirim script"). */
const CODE_NOUNS = /(?:\b(?:kode|code|source|script|skrip|syntax|fungsi|function|program|query|sql|html|css|javascript|php|python|react|node|api)\b)/i;

/** Explicit "hand me the code" phrasing — always a heavy ask. */
const CODE_DELIVERY = /(?:\b(?:source ?code|kode lengkap|full ?code|full ?source|kirim(?:in)? kode|kirim(?:in)? source|seluruh kode|semua kode|kodenya|kode nya|source code nya)\b)/i;

/**
 * "API key" / "access key" / "secret key" name a CREDENTIAL, not a system to
 * build. The bare noun "api" is a system AND code noun, so "gabisa bikin api
 * key" matched build_verb+system_noun even though nothing was being asked for.
 * Mask the credential phrases before classification so a question about keys is
 * never read as "build me an API". A real "bikinin rest api" is untouched.
 */
const CREDENTIAL_RE = /\b(?:api\s*key|apikey|access\s*key|secret\s*key)\b/gi;
export function maskCredentials(text) {
  return String(text ?? '').replace(CREDENTIAL_RE, 'credential');
}

/**
 * Does this inbound text look like a heavy, code-heavy BUILD request?
 * @param {string} text raw inbound message body
 * @returns {{heavy: boolean, reasons: string[]}}
 */
export function detectHeavyCodeRequest(text) {
  const t = maskCredentials(String(text || ''));
  if (!t.trim()) return { heavy: false, reasons: [] };
  const reasons = [];
  const hasSystem = SYSTEM_NOUNS.test(t);
  const hasCodeNoun = CODE_NOUNS.test(t);
  // Drop only the NEGATED build verbs, then look for a build verb in what is
  // left. A capability statement ("gabisa bikin X") no longer counts as an ask,
  // while a real request elsewhere in the same message still does.
  const buildProbe = t.replace(NEGATED_BUILD_RE, ' ');
  const hasBuild = BUILD_VERBS.test(buildProbe) || BARE_BUAT_SYSTEM.test(t);
  const hasDesire = DESIRE_VERBS.test(t);

  if (CODE_DELIVERY.test(t)) reasons.push('explicit_code_delivery');
  if (hasBuild && hasSystem) reasons.push('build_verb_plus_system_noun');
  if (hasDesire && hasSystem) reasons.push('desire_verb_plus_system_noun');
  if (hasBuild && hasCodeNoun) reasons.push('build_verb_plus_code_noun');
  if (/(?:koding|ngoding|coding|program|code)/i.test(t) && hasSystem) reasons.push('coding_verb_plus_system_noun');

  return { heavy: reasons.length > 0, reasons };
}

/**
 * Measure how much fenced / code-like content a message carries.
 * @param {string} text
 * @returns {{fencedChars:number, blocks:number, largestBlock:number, plainChars:number, codeLikeLines:number, codeChars:number, totalLines:number, ratio:number}}
 */
export function scanCodeContent(text) {
  const t = String(text || '');
  let fencedChars = 0;
  let blocks = 0;
  let largestBlock = 0;
  // Linear scan (no regex): an opening fence, its info line, body to the next fence.
  let pos = 0;
  while (pos < t.length) {
    const tick = t.indexOf('```', pos);
    const tilde = t.indexOf('~~~', pos);
    let open = -1;
    if (tick >= 0 && (tilde < 0 || tick < tilde)) open = tick;
    else if (tilde >= 0) open = tilde;
    if (open < 0) break;
    const nl = t.indexOf('\n', open + 3);
    if (nl < 0) break;
    const bodyStart = nl + 1;
    const closeTick = t.indexOf('```', bodyStart);
    const closeTilde = t.indexOf('~~~', bodyStart);
    let close = -1;
    if (closeTick >= 0 && (closeTilde < 0 || closeTick < closeTilde)) close = closeTick;
    else if (closeTilde >= 0) close = closeTilde;
    if (close < 0) break;
    const body = t.slice(bodyStart, close);
    fencedChars += body.length;
    blocks += 1;
    if (body.length > largestBlock) largestBlock = body.length;
    pos = close + 3;
  }
  // An UNCLOSED fence (model output cut off mid-block) must still count — the
  // regex above needs a closing marker, so measure the tail by hand.
  const fenceMarks = (t.match(/(?:```|~~~)/g) || []).length;
  if (fenceMarks % 2 === 1) {
    const tail = t.slice(t.lastIndexOf('```') === -1 ? t.lastIndexOf('~~~') : t.lastIndexOf('```'));
    const body = tail.replace(/^[^\n]*\n?/, '');
    fencedChars += body.length;
    blocks += 1;
    if (body.length > largestBlock) largestBlock = body.length;
  }

  const lines = t.split('\n').map((l) => l.trim()).filter(Boolean);
  // A line is "code-shaped" when it carries a strong code signal. Weak signals
  // (a lone bracket) are not enough — plain prose with "(catatan)" must not
  // count, or a long chatty message would be mistaken for a dump.
  const codeLines = lines.filter((l) => {
    // Strip leading Markdown blockquotes (>) or list markers (- / * / 1.) so
    // quotes, outlines, and flowchart arrows aren't misread as code.
    const s = l.replace(/^>\s*/, '').replace(/^[-*+]\s+/, '').replace(/^\d+[\.\)]\s+/, '');
    if (!s) return false;
    return (
      /[;{}]|=>|===|!==|==|!=|<=|>=|:=|<\/|\|\||&&|\bfunction\b|\bconst\b|\blet\b|\bvar\b|\bdef\b|\bclass\b|\bimport\b|\bexport\b|\brequire\b|\breturn\b|\bconsole\.|\bpublic\b|\bprivate\b|\bvoid\b|\bstatic\b|\basync\b|\bawait\b|\belif\b|\bSELECT\b|\bINSERT\b|\bUPDATE\b|\bDELETE\b|\bFROM\b|\bWHERE\b|[a-zA-Z_]\w*\s*=[^=]/i.test(s)
      || (/\b[a-zA-Z_]\w*\s*\(.*\)/.test(s) && !/^(?:catatan|contoh|langkah|tahap|opsi|pilihan|misal|perintah|revisi)\b/i.test(s))
    );
  });
  const codeChars = codeLines.reduce((n, l) => n + l.length, 0);

  return {
    fencedChars,
    blocks,
    largestBlock,
    plainChars: t.length,
    codeLikeLines: codeLines.length,
    codeChars,
    totalLines: lines.length,
    ratio: lines.length ? codeLines.length / lines.length : 0,
  };
}

/**
 * Is this outgoing text a heavy code dump that must not be sent to a
 * non-owner chat?
 * @param {string} text
 * @param {Partial<typeof CODE_GUARD_DEFAULTS>} [opts]
 * @returns {boolean}
 */
export function isHeavyCodeDump(text, opts = {}) {
  const th = { ...CODE_GUARD_DEFAULTS, ...opts };
  const s = scanCodeContent(text);
  if (s.fencedChars >= th.totalFencedChars) return true;
  if (s.largestBlock >= th.singleBlockChars) return true;
  if (s.blocks >= th.manyBlocks && s.fencedChars >= th.manyBlocksChars) return true;
  // Fence-less dump: enough code-shaped lines, enough of them, and dominant.
  if (s.codeLikeLines >= th.minCodeLines
    && s.codeChars >= th.minCodeChars
    && s.ratio >= th.minCodeRatio) {
    return true;
  }
  // Long message that is largely code-shaped.
  if (s.plainChars >= th.plainChars && s.ratio >= th.plainRatio) return true;
  return false;
}

/**
 * One-line, casual decline for a heavy build request from a non-owner.
 * No code, no teaching, no implementation.
 * @param {string} [name] optional sender name for a personal touch
 */
export function buildCodeDecline(name = '') {
  const who = name ? `${name}, ` : '';
  return `Waduh ${who}maaf ya 🙏 gua nggak bisa bantu bikin sistem yang butuh banyak kode `
    + `(kayak aplikasi / e-commerce full stack). Itu udah di luar aturan yang Pahri kasih ke gua. `
    + `Kalau cuma mau tanya konsep / arahannya secara umum, masih boleh kok.`;
}

/**
 * Notice that replaces a blocked heavy code dump on the way out.
 */
export function buildCodeBlockedNotice(isSaved = true) {
  if (!isSaved) {
    return 'Mohon maaf, saya tidak bisa kirim source code panjang di chat ini 🙏 '
      + 'Jika dibutuhkan, saya dapat membantu menjelaskan konsepnya secara ringkas.';
  }
  return 'Mohon maaf, saya tidak bisa kirim source code panjang di chat ini 🙏 '
    + 'Itu sudah aturan dari Pahri. Kalau butuh, saya bisa bantu jelaskan konsepnya saja.';
}

/**
 * Detects whether an outgoing message is a raw Hermes / LLM provider error dump
 * (e.g. malformed request copy, http 400/500 traceback, hermes doctor, etc.).
 * These technical error dumps must NEVER be sent to non-owner chats.
 */
export function isHermesErrorDump(text) {
  if (typeof text !== 'string') return false;
  const s = text.trim();
  if (!s) return false;
  const sl = s.toLowerCase();
  const verifyAt = sl.indexOf("couldn't verify");
  const verifyCert = verifyAt >= 0 && sl.indexOf('security certificate', verifyAt) > verifyAt;
  const firewallAt = sl.indexOf('a firewall/cdn in front of');
  const firewallBlocked = firewallAt >= 0
    && sl.indexOf('blocked the request', firewallAt) > firewallAt;
  return (
    /rejected this request as malformed/i.test(s) ||
    /hermes doctor/i.test(s) ||
    /Your request was not processed/i.test(s) ||
    /Start a clean session with \/new/i.test(s) ||
    /switch models with \/model/i.test(s) ||
    /Pick a different model with \/model/i.test(s) ||
    /Provider said: HTTP \d+/i.test(s) ||
    /failed channel verification/i.test(s) ||
    /invalid_request_error/i.test(s) ||
    /rate-limited every one of \d+ attempts/i.test(s) ||
    /reported it was overloaded on all \d+ attempts/i.test(s) ||
    /returned a server error on all \d+ attempts/i.test(s) ||
    /didn't respond in time on any of \d+ attempts/i.test(s) ||
    /didn't answer after \d+ attempts/i.test(s) ||
    /requires user and assistant turns to strictly alternate/i.test(s) ||
    verifyCert ||
    /refused this request because of a policy on your account/i.test(s) ||
    firewallBlocked ||
    /\b(?:BadRequestError|RateLimitError|APIConnectionError|InternalServerError)\b/.test(s) ||
    /Error code: (?:400|401|403|429|500|502|503|529)/i.test(s) ||
    // Silence marker error leaked on user turn
    /silence marker/i.test(s) ||
    /returned only a silence marker/i.test(s) ||
    // Turn errors & general AI service errors
    /Sorry, I encountered an error/i.test(s) ||
    /encountered an error \(\w+\)/i.test(s) ||
    /AI model service/i.test(s) ||
    /is rate-limiting requests/i.test(s) ||
    /usage limit is reached/i.test(s) ||
    /Something went wrong and I couldn't finish/i.test(s) ||
    /Your message was interrupted/i.test(s) ||
    /no response was generated/i.test(s) ||
    /Your message wasn't processed/i.test(s) ||
    /Session storage was temporarily unavailable/i.test(s) ||
    /delivery failed after multiple attempts/i.test(s) ||
    /Couldn't deliver the \w+ attachment/i.test(s) ||
    /No home channel is set for/i.test(s) ||
    /Context injection refused/i.test(s) ||
    /Use \/(?:retry|reset|model|new|compress|login)\b/i.test(s) ||
    /gateway log\b/i.test(s) ||
    /hermes logs\b/i.test(s) ||
    /Traceback \(most recent call last\):/i.test(s) ||
    /\b(?:RuntimeStoreError|RuntimeError|TypeError|ValueError|KeyError|AttributeError|Exception)\b.*:(?:\s|\n)/.test(s)
  );
}

/**
 * Detects whether an outgoing message is an internal Hermes gateway notification
 * (e.g. background task finished, background process status).
 * These must NEVER be sent to WhatsApp chats.
 */
export function isInternalGatewayNotification(text) {
  if (typeof text !== 'string') return false;
  const s = text.trim();
  if (!s) return false;
  return (
    /Background task (?:finished|failed)/i.test(s) ||
    /Background process proc_\w+ (?:finished|failed)/i.test(s) ||
    /\[INTERNAL NOTIFICATION/i.test(s)
  );
}

/**
 * Tiny per-key rate limiter (default one notice per 6h per chat), so a burst
 * of heavy requests produces ONE decline instead of a wall of them.
 * @param {number} [windowMs]
 */
export function createNotifyLimiter(windowMs = 6 * 60 * 60 * 1000) {
  const last = new Map();
  return {
    shouldNotify(key, now = Date.now()) {
      const k = String(key || '');
      if (!k) return false;
      const prev = last.get(k) || 0;
      if (now - prev < windowMs) return false;
      last.set(k, now);
      return true;
    },
    reset() { last.clear(); },
  };
}
