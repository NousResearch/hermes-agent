/**
 * Saved-contact book for the WhatsApp bridge.
 *
 * Answers two questions:
 *   1. "has the owner saved this number in their address book?"  -> isSaved()
 *      (used to route a sender to the friend profile instead of the stranger
 *      profile)
 *   2. "which number belongs to the contact called '<name>'?"    -> resolve()
 *      (used so the owner can say "reply to a rakha feb" and the assistant can
 *      actually find the right chat instead of guessing)
 *
 * WhatsApp exposes both through the `contacts.upsert` / `contacts.update`
 * events, which Baileys fires from its app-state sync. The field that matters is
 * `name`:
 *   - `name` present  -> the OWNER saved this contact (WhatsApp only syncs the
 *                        address-book name the user typed)
 *   - `name` absent   -> not in the address book (a stranger)
 * `notify` is the name the contact set for THEMSELVES and is NOT a saved signal.
 *
 * The book is persisted to disk: app-state sync only delivers the full contact
 * list once per login, so losing it on a bridge restart would silently demote
 * every friend to a stranger AND lose every name.
 *
 * Kept in its own module (mirroring owner_presence.js) so the logic is
 * unit-testable without spinning up Baileys or Express.
 */

import { mkdirSync, readFileSync, writeFileSync } from 'fs';
import path from 'path';

/** Normalise any WhatsApp identifier to the bare number / lid digits. */
export function normalizeContactId(value) {
  const raw = String(value ?? '');
  const at = raw.indexOf('@');
  if (at < 0) return raw.trim();
  let bare = raw.slice(0, at);
  const colon = bare.indexOf(':');
  if (colon >= 0) bare = bare.slice(0, colon);
  return bare.trim();
}

/** The owner-typed address-book name, or '' when there is none. */
export function contactDisplayName(contact) {
  return typeof contact?.name === 'string' ? contact.name.trim() : '';
}

/**
 * Record a contact as SAVED only when it carries an address-book name.
 * Returns true when the contact is (now) known to be saved.
 */
export function isSavedContact(contact) {
  return contactDisplayName(contact).length > 0;
}

/**
 * All identifiers a contact record refers to (id / lid / phoneNumber), so a
 * lookup works whether the inbound message carries the LID or the phone JID.
 * Deduplicated, order preserved.
 */
export function contactIdentifiers(contact) {
  if (!contact || typeof contact !== 'object') return [];
  return [...new Set(
    [contact.id, contact.lid, contact.phoneNumber]
      .map(normalizeContactId)
      .filter(Boolean),
  )];
}

/**
 * Turn any identifier into a sendable WhatsApp JID. A bare number becomes a
 * phone JID; an `@…` value keeps its server. Empty in, empty out.
 */
export function toJid(value) {
  const s = String(value ?? '').trim();
  if (!s) return '';
  if (/@(s\.whatsapp\.net|lid|g\.us)$/i.test(s)) return s.replace(/:.*@/, '@');
  const digits = s.replace(/\D/g, '');
  return digits ? `${digits}@s.whatsapp.net` : '';
}

/**
 * The JID we should send to for this contact: prefer the real phone JID
 * (`phoneNumber`, then `id`), fall back to the LID, then any identifier.
 */
export function contactSendJid(contact) {
  if (!contact || typeof contact !== 'object') return '';
  return toJid(contact.phoneNumber)
    || toJid(contact.id)
    || toJid(contact.lid)
    || '';
}

/**
 * Rank contacts against a name query and return only the BEST tier, so a fuzzy
 * near-miss never outvotes an exact hit.
 *   0 exact  |  1 starts-with  |  2 name-contains-query  |  3 query-contains-name
 * Tier 3 needs a 3-char name, otherwise a contact literally named "a" would
 * match every query containing the letter a. Several contacts tied on the best
 * tier is a genuine ambiguity the caller must surface, never silently pick from.
 */
export function matchContacts(contacts, query, limit = 10) {
  const q = String(query ?? '').trim().toLowerCase();
  if (!q) return [];
  const scored = [];
  for (const c of contacts) {
    const n = String(c?.name ?? '').trim().toLowerCase();
    if (!n) continue;
    let rank = -1;
    if (n === q) rank = 0;
    else if (n.startsWith(q)) rank = 1;
    else if (n.includes(q)) rank = 2;
    else if (n.length >= 3 && q.includes(n)) rank = 3;
    if (rank >= 0) scored.push({ rank, c });
  }
  if (!scored.length) return [];
  const best = Math.min(...scored.map((s) => s.rank));
  return scored
    .filter((s) => s.rank === best)
    .map((s) => s.c)
    .sort((a, b) => String(a.name).localeCompare(String(b.name)))
    .slice(0, limit);
}

export function createContactBook({ statePath, log = () => {} } = {}) {
  const saved = new Set();
  // jid -> { name, jid, ids: [...] }  — the name map the owner asked for.
  const contacts = new Map();
  let loaded = false;

  function load() {
    if (loaded) return;
    loaded = true;
    if (!statePath) return;
    try {
      const raw = JSON.parse(readFileSync(statePath, 'utf8'));
      for (const id of raw?.saved || []) {
        const n = normalizeContactId(id);
        if (n) saved.add(n);
      }
      for (const c of raw?.contacts || []) {
        const jid = toJid(c?.jid);
        if (!jid) continue;
        contacts.set(jid, {
          name: String(c?.name ?? '').trim(),
          jid,
          ids: Array.isArray(c?.ids) ? c.ids.map(normalizeContactId).filter(Boolean) : [],
        });
      }
    } catch {
      // First run or unreadable file: start empty. Every saved contact is
      // re-learned on the next app-state sync, so this is safe.
    }
  }

  function persist() {
    if (!statePath) return;
    try {
      mkdirSync(path.dirname(statePath), { recursive: true });
      writeFileSync(statePath, JSON.stringify({
        saved: [...saved],
        contacts: [...contacts.values()],
      }), 'utf8');
    } catch (err) {
      log(`[bridge] could not persist contact book: ${err.message}`);
    }
  }

  /** Ingest a batch of contact records; returns how many are known-saved now. */
  function ingest(records) {
    load();
    let changed = false;
    for (const contact of Array.isArray(records) ? records : [records]) {
      if (!contact || typeof contact !== 'object') continue;
      if (!isSavedContact(contact)) continue;
      const ids = contactIdentifiers(contact);
      const name = contactDisplayName(contact);
      const jid = contactSendJid(contact);
      for (const id of ids) {
        if (!saved.has(id)) {
          saved.add(id);
          changed = true;
        }
      }
      if (jid) {
        const prev = contacts.get(jid);
        if (!prev || prev.name !== name) {
          contacts.set(jid, { name, jid, ids });
          changed = true;
        }
      }
    }
    if (changed) {
      persist();
      log(`[bridge] contact book now holds ${saved.size} identifier(s), ${contacts.size} named contact(s)`);
    }
    return saved.size;
  }

  /** True when any identifier for this sender is in the owner's address book. */
  function isSaved(identifier) {
    load();
    const n = normalizeContactId(identifier);
    return Boolean(n) && saved.has(n);
  }

  /** Named contacts, name-sorted, for listing / fuzzy lookup. */
  function list() {
    load();
    return [...contacts.values()].sort((a, b) => a.name.localeCompare(b.name));
  }

  /**
   * Find saved contacts whose name matches `query`. Returns [] when nothing
   * matches, one entry on a unique match, several when the name is ambiguous —
   * the caller must refuse to guess between several.
   */
  function resolve(query, { limit = 10 } = {}) {
    load();
    return matchContacts(list(), query, limit);
  }

  /**
   * The saved NAME for an identifier (phone, LID or JID), or '' when unknown.
   *
   * Needed so the assistant can be told who it is talking to. Without a name it
   * has no way to address the contact and — primed by its persona ("you answer
   * Pahri's WhatsApp") — it greeted Ajib as "Pahri". Exact identifier match only:
   * a fuzzy match here would risk labelling a stranger with someone else's name.
   */
  function nameFor(identifier) {
    load();
    const needle = normalizeContactId(identifier);
    if (!needle) return '';
    for (const rec of list()) {
      if ((rec.ids || []).includes(needle)) return rec.name || '';
    }
    return '';
  }

  function size() {
    load();
    return saved.size;
  }

  return { ingest, isSaved, resolve, nameFor, list, size, load };
}
