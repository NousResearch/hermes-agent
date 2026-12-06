/**
 * Owner-only moderation commands, parsed from the owner's own typed messages.
 *
 * The owner manages the temporary ban list by typing a short command in any
 * chat he is in (his self-chat, a group, a DM) and TAGGING the person:
 *
 *   !ban @someone          -> ban them (reason optional after the tag)
 *   !unban @someone        -> lift the ban
 *   !bans                  -> list who is currently banned
 *
 * These are inherently owner-only: the bridge only runs them on `fromMe`
 * messages, i.e. messages typed from the owner's own device — a group member
 * typing `!ban` can never trigger one. The prefix is deliberately `!` / `#`
 * only, NOT `/` or `.`, so an owner typing `/play` still means the media
 * command and is never mistaken for a moderation command.
 *
 * This module is pure (no I/O, no Baileys) so the parsing rules are unit
 * tested in isolation; the bridge resolves the tagged people and mutates the
 * ban list.
 */

/** Default prefixes a moderation command may start with. */
export const DEFAULT_OWNER_CMD_PREFIXES = ['!', '#'];

function escapeForCharClass(s) {
  return String(s).replace(/[\\\]^-]/g, '\\$&');
}

/**
 * Parse an owner moderation command.
 *
 * @returns {{action:'ban'|'unban'|'bans', rest:string}|null}
 *   `rest` is everything after the verb (the tag, numbers and any reason),
 *   trimmed. Returns null when the text is not a moderation command.
 */
export function parseOwnerBanCommand(text, { prefixes = DEFAULT_OWNER_CMD_PREFIXES } = {}) {
  const raw = String(text ?? '').trim();
  if (!raw) return null;
  const cls = escapeForCharClass((prefixes || []).join(''));
  if (!cls) return null;
  // Longest verbs first so `!unban`/`!bans` are not truncated to `!ban`.
  const re = new RegExp(`^[${cls}]\\s*(bans|unban|ban)\\b[\\s:,-]*(.*)$`, 'i');
  const m = raw.match(re);
  if (!m) return null;
  return { action: m[1].toLowerCase(), rest: (m[2] || '').trim() };
}

/** Bare digit runs that look like a phone number (>= 8 digits) in `text`. */
export function extractNumberTargets(text) {
  const out = [];
  const re = /\d{8,}/g;
  let m;
  while ((m = re.exec(String(text ?? ''))) !== null) out.push(m[0]);
  return Array.from(new Set(out));
}

/**
 * Human-readable reason: `rest` with mention tokens (`@123…`), bare numbers and
 * separating punctuation removed. Empty when the owner gave no reason.
 */
export function extractReason(rest) {
  return String(rest ?? '')
    .replace(/@\d{5,}/g, ' ')
    .replace(/\d{8,}/g, ' ')
    .replace(/[\s,;:.-]+/g, ' ')
    .trim();
}

/**
 * Build the confirmation the owner sees after a command. Pure so the wording is
 * covered by tests; the bridge sends the returned string.
 *
 * @param {'ban'|'unban'} action
 * @param {Array<{name:string, ids:string[]}>} done
 * @param {number} total current ban-list size
 */
export function buildOwnerCommandReply(action, done, total) {
  const verb = action === 'unban' ? 'di-unban' : 'di-ban';
  if (!done.length) {
    return `⚠️ Nggak ada target yang kebaca. Tag orangnya (@nama) atau balas pesannya, terus ulangi perintahnya.`;
  }
  const lines = done.map((d) => `• ${d.name || d.ids[0] || '?'} (${(d.ids || []).join(', ')})`);
  return `✅ ${done.length} orang ${verb} sementara:\n${lines.join('\n')}\n\nTotal yang lagi di-ban: ${total}.`;
}

/** Listing for `!bans`. */
export function buildBanListReply(entries) {
  if (!entries.length) return '✅ Nggak ada yang lagi di-ban.';
  const lines = entries.map((e) => `• ${e.name || e.ids[0] || '?'} — ${(e.ids || []).join(', ')}`);
  return `🚫 Yang lagi di-ban (${entries.length}):\n${lines.join('\n')}`;
}
