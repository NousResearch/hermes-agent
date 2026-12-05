/**
 * Temporary ban list for the WhatsApp bridge.
 *
 * A banned person is someone the owner has explicitly told the assistant to
 * stop serving for a while. Unlike a WhatsApp block (`updateBlockStatus`),
 * which is visible to the other side and changes their client behaviour, this
 * is a SILENT gate inside the bridge: their messages still arrive, are still
 * recorded in the transcript, and they see nothing unusual — but the assistant
 * does not process or answer them.
 *
 * The one thing they DO see is a single, rate-limited notice when they reply
 * to the bot or @mention it. That is deliberate: the owner wants them told
 * they are temporarily banned, but not spammed with the same line on every
 * message. The notice fires once, then stays quiet for `noticeCooldownMs`.
 *
 * Matching is by IDENTITY, not by message text: a person is recognised by any
 * of their known ids (phone JID, LID, bare number) so the ban holds whether
 * WhatsApp addresses them by phone or by LID. Ids are compared after
 * normalisation so `628…@s.whatsapp.net`, `628…:12@s.whatsapp.net`, `628…@lid`
 * and a bare `628…` all collapse onto the same key.
 *
 * Kept dependency-free and unit-testable (mirrors owner_presence.js).
 */

import { existsSync, mkdirSync, readFileSync, writeFileSync, renameSync } from 'fs';
import path from 'path';

/** Strip the device suffix and the `@…` domain; keep digits and leading `+`. */
export function normalizeBanId(value) {
  let s = String(value ?? '').trim();
  if (!s) return '';
  // `628…:12@s.whatsapp.net` / `628…:12@lid` -> `628…`
  s = s.replace(/:\d+(?=@)/, '');
  // `628…@s.whatsapp.net` / `628…@lid` -> `628…`
  s = s.split('@')[0];
  // A group JID is not a person; leave it distinguishable but stable.
  return s.trim();
}

/** Does `candidate` (any id form) refer to an entry in `ids`? */
export function matchesBanId(candidate, ids) {
  const c = normalizeBanId(candidate);
  if (!c) return false;
  const set = ids instanceof Set ? ids : new Set((ids || []).map(normalizeBanId).filter(Boolean));
  return set.has(c);
}

/**
 * Create the ban store.
 *
 * @param {object}   opts
 * @param {string}   opts.file                JSON file the list persists to.
 * @param {number}   [opts.noticeCooldownMs]  Min gap between ban notices per chat.
 * @param {string}   [opts.notice]            Notice text sent to a banned person.
 * @param {Function} [opts.log]               Debug logger.
 */
export function createBanList({
  file,
  noticeCooldownMs = 6 * 60 * 60 * 1000,
  notice = '⚠️ Maaf, sementara ini kamu lagi dibatasi buat pakai Jarvis. '
    + 'Coba lagi nanti ya 🙏',
  log = () => {},
} = {}) {
  if (!file) throw new Error('createBanList requires a file path');

  /** @type {Array<{name:string, ids:string[], note:string, createdAt:number}>} */
  let entries = [];
  /** chatId -> last notice timestamp (in-memory; a restart may re-notify once). */
  const lastNoticeAt = new Map();

  function load() {
    try {
      if (!existsSync(file)) {
        entries = [];
        return;
      }
      const raw = JSON.parse(readFileSync(file, 'utf8'));
      const list = Array.isArray(raw) ? raw : (Array.isArray(raw?.banned) ? raw.banned : []);
      entries = list
        .filter((e) => e && typeof e === 'object')
        .map((e) => ({
          name: String(e.name ?? '').trim(),
          ids: Array.isArray(e.ids) ? e.ids.map(normalizeBanId).filter(Boolean) : [],
          note: String(e.note ?? '').trim(),
          createdAt: Number(e.createdAt) || 0,
        }))
        .filter((e) => e.ids.length > 0);
      log(`[bridge] ban list loaded: ${entries.length} entr(y|ies)`);
    } catch (err) {
      log(`[bridge] ban list read failed: ${err.message}`);
      entries = [];
    }
  }

  function persist() {
    try {
      mkdirSync(path.dirname(file), { recursive: true });
      const tmp = `${file}.tmp`;
      writeFileSync(tmp, JSON.stringify({ banned: entries }, null, 2));
      renameSync(tmp, file);
    } catch (err) {
      log(`[bridge] ban list write failed: ${err.message}`);
    }
  }

  load();

  /**
   * Is any of `ids` banned? Returns the entry (with its note) or null.
   * Accepts a single id string or an array.
   */
  function find(ids) {
    const list = Array.isArray(ids) ? ids : [ids];
    const candidates = new Set(list.map(normalizeBanId).filter(Boolean));
    if (candidates.size === 0) return null;
    for (const entry of entries) {
      for (const id of entry.ids) {
        if (candidates.has(id)) return entry;
      }
    }
    return null;
  }

  /** Convenience boolean. */
  function isBanned(ids) {
    return find(ids) !== null;
  }

  /**
   * Should we send the ban notice into `chatId` now? True at most once per
   * `noticeCooldownMs` per chat, so a burst of messages gets ONE notice.
   */
  function shouldNotify(chatId, now = Date.now()) {
    const key = String(chatId ?? '');
    if (!key) return false;
    const last = lastNoticeAt.get(key) || 0;
    if (now - last < noticeCooldownMs) return false;
    lastNoticeAt.set(key, now);
    return true;
  }

  /** Add/replace a ban entry. `ids` may be a string or array. */
  function add({ name = '', ids = [], note = '' } = {}) {
    const normalized = (Array.isArray(ids) ? ids : [ids]).map(normalizeBanId).filter(Boolean);
    if (normalized.length === 0) return null;
    // Merge into an existing entry when any id already matches, so re-adding
    // the same person does not create a duplicate.
    const existing = find(normalized);
    if (existing) {
      for (const id of normalized) if (!existing.ids.includes(id)) existing.ids.push(id);
      if (name) existing.name = name;
      if (note) existing.note = note;
      persist();
      return existing;
    }
    const entry = { name: String(name).trim(), ids: normalized, note: String(note).trim(), createdAt: Date.now() };
    entries.push(entry);
    persist();
    return entry;
  }

  /** Remove every entry matching `ids`; returns how many were removed. */
  function remove(ids) {
    const list = (Array.isArray(ids) ? ids : [ids]).map(normalizeBanId).filter(Boolean);
    if (list.length === 0) return 0;
    const before = entries.length;
    entries = entries.filter((entry) => !entry.ids.some((id) => list.includes(id)));
    const removed = before - entries.length;
    if (removed) persist();
    return removed;
  }

  function list() {
    return entries.map((e) => ({ ...e, ids: [...e.ids] }));
  }

  return { find, isBanned, shouldNotify, add, remove, list, notice, reload: load };
}
