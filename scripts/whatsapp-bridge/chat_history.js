/**
 * Persistent WhatsApp chat-history store for the bridge.
 *
 * Why this exists: the bridge only ever held the last ~512 messages in an
 * in-memory Map (`createBoundedMessageStore`), and Baileys ran with
 * `syncFullHistory: false`. So when the owner asked "baca chat si X", the
 * assistant genuinely had no way to read earlier messages — it had no store to
 * read from. This module keeps a per-chat transcript on disk that survives a
 * bridge restart.
 *
 * Design:
 *   - Append-only JSONL per chat: one line per message, so a crash mid-write
 *     loses at most the last line instead of the whole transcript.
 *   - Bounded per chat (default 500) and per chat-count (default 200 chats):
 *     read the tail, keep the newest N, rewrite when the file grows past a
 *     multiple of the cap. Cheap, no database dependency.
 *   - The chat key is normalised (device suffix and @server stripped) so a
 *     lookup works whether the caller passes a LID, a JID or a bare number.
 *   - Reads are newest-last (chronological) so a caller can print them straight.
 *
 * Kept dependency-free and unit-testable (mirrors owner_presence.js /
 * saved_contacts.js) so the logic can be tested without Baileys or Express.
 */

import { appendFileSync, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, statSync, unlinkSync, writeFileSync } from 'fs';
import path from 'path';

/** Normalise any WhatsApp identifier to a filesystem-safe chat key. */
export function normalizeChatKey(value) {
  const raw = String(value ?? '').trim();
  // Reject anything that could traverse out of the store directory. Real chat
  // ids never contain a slash or a dot-dot, so refusing them is safe and makes
  // a crafted id fail loudly instead of silently resolving elsewhere.
  if (raw.includes('/') || raw.includes('\\') || raw.includes('..')) return '';
  const at = raw.indexOf('@');
  let bare = at >= 0 ? raw.slice(0, at) : raw;
  if (at >= 0) {
    const colon = bare.indexOf(':');
    if (colon >= 0) bare = bare.slice(0, colon);
  }
  bare = bare.trim();
  // Keep alphanumerics, '+' (country prefix), '-' (group ids) and '_'; every
  // other byte is dropped, so the result is always a single safe path segment.
  return bare.replace(/[^A-Za-z0-9+_-]/g, '');
}

/** Best-effort plain text for a stored history row (mirrors the bridge's own extraction). */
export function historyText(entry) {
  if (!entry || typeof entry !== 'object') return '';
  const body = typeof entry.body === 'string' ? entry.body : '';
  if (body) return body;
  if (entry.mediaType) return `[${entry.mediaType}]`;
  return '';
}

/**
 * Unwraps nested WhatsApp protocol and feature envelopes to reach the inner payload.
 * Peels ephemeral, view-once, edited message updates, and container wrappers.
 */
export function unwrapMessage(msg) {
  if (!msg || typeof msg !== 'object') return null;
  let cur = msg.message ?? msg.update?.message ?? msg;
  for (let i = 0; i < 10 && cur && typeof cur === 'object'; i++) {
    const next =
      cur.ephemeralMessage?.message ??
      cur.viewOnceMessage?.message ??
      cur.viewOnceMessageV2?.message ??
      cur.viewOnceMessageV2Extension?.message ??
      cur.documentWithCaptionMessage?.message ??
      cur.editedMessage?.message ??
      cur.editedMessage ??
      cur.protocolMessage?.editedMessage?.message ??
      cur.protocolMessage?.editedMessage ??
      cur.associatedChildMessage?.message ??
      cur.groupStatusMessage?.message ??
      cur.groupStatusMessageV2?.message;
    if (next === undefined || next === null) break;
    cur = next;
  }
  if (cur?.templateMessage?.hydratedTemplate) cur = cur.templateMessage.hydratedTemplate;
  if (cur?.templateMessage?.hydratedFourRowTemplate) cur = cur.templateMessage.hydratedFourRowTemplate;
  if (cur?.templateMessage?.fourRowTemplate) cur = cur.templateMessage.fourRowTemplate;
  if (cur?.buttonsMessage) cur = cur.buttonsMessage;
  if (cur?.listMessage) cur = cur.listMessage;
  return cur;
}

/**
 * Extracts visible message text across plain conversation, extended text,
 * media captions, interactive button replies, quoted fallbacks, and edited updates.
 */
export function extractMessageText(msg) {
  const content = unwrapMessage(msg);
  if (!content || typeof content !== 'object') return '';

  if (typeof content.conversation === 'string' && content.conversation.length > 0) {
    return content.conversation;
  }

  if (typeof content.extendedTextMessage?.text === 'string' && content.extendedTextMessage.text.length > 0) {
    return content.extendedTextMessage.text;
  }

  if (typeof content.imageMessage?.caption === 'string' && content.imageMessage.caption.length > 0) {
    return content.imageMessage.caption;
  }
  if (typeof content.videoMessage?.caption === 'string' && content.videoMessage.caption.length > 0) {
    return content.videoMessage.caption;
  }
  if (typeof content.documentMessage?.caption === 'string' && content.documentMessage.caption.length > 0) {
    return content.documentMessage.caption;
  }

  if (content.buttonsMessage) {
    const bm = content.buttonsMessage;
    const text = bm.contentText || bm.headerText || '';
    if (text) return text;
  }
  if (content.listMessage) {
    const lm = content.listMessage;
    const text = lm.title || lm.description || '';
    if (text) return text;
  }
  if (content.templateMessage) {
    const tm = content.templateMessage;
    const inner = tm.hydratedTemplate || tm.hydratedFourRowTemplate || tm.fourRowTemplate;
    const text = inner?.hydratedContentText || inner?.contentText || inner?.hydratedTitleText || '';
    if (text) return text;
  }
  if (typeof content.contentText === 'string' && content.contentText.length > 0) {
    return content.contentText;
  }
  if (typeof content.hydratedContentText === 'string' && content.hydratedContentText.length > 0) {
    return content.hydratedContentText;
  }

  if (content.buttonsResponseMessage) {
    return content.buttonsResponseMessage.selectedDisplayText
      || content.buttonsResponseMessage.selectedButtonId
      || '';
  }
  if (content.templateButtonReplyMessage) {
    return content.templateButtonReplyMessage.selectedDisplayText
      || content.templateButtonReplyMessage.selectedId
      || '';
  }
  if (content.interactiveResponseMessage) {
    const irm = content.interactiveResponseMessage;
    if (irm.nativeFlowResponseMessage?.paramsJson) {
      try {
        const parsed = JSON.parse(irm.nativeFlowResponseMessage.paramsJson);
        const text = parsed.display_text || parsed.title || parsed.id || parsed.selectedId;
        if (text) return String(text);
      } catch {}
    }
    if (irm.body?.text) return String(irm.body.text);
  }
  if (content.listResponseMessage) {
    return content.listResponseMessage.title
      || content.listResponseMessage.singleSelectReply?.selectedRowId
      || '';
  }

  if (content.reactionMessage?.text) {
    return content.reactionMessage.text;
  }
  if (content.pollCreationMessage || content.pollCreationMessageV2 || content.pollCreationMessageV3) {
    const p = content.pollCreationMessage || content.pollCreationMessageV2 || content.pollCreationMessageV3;
    return p.name || p.title || '';
  }
  if (content.locationMessage?.name || content.locationMessage?.address) {
    return [content.locationMessage.name, content.locationMessage.address].filter(Boolean).join(' - ');
  }
  if (content.contactMessage?.displayName) {
    return content.contactMessage.displayName;
  }
  if (typeof content.title === 'string' && content.title.length > 0) {
    return content.title;
  }

  const quoted = content.extendedTextMessage?.contextInfo?.quotedMessage
    || content.contextInfo?.quotedMessage;
  if (quoted) {
    const quotedText = extractMessageText(quoted);
    if (quotedText) return quotedText;
  }

  return '';
}

/**
 * Classifies media attachment type, returning empty string for text-only messages.
 */
export function extractMessageMediaType(msg) {
  const content = unwrapMessage(msg);
  if (!content || typeof content !== 'object') return '';
  if (content.imageMessage) return 'image';
  if (content.videoMessage) return content.videoMessage.gifPlayback ? 'gif' : 'video';
  if (content.audioMessage || content.pttMessage) return (content.pttMessage || content.audioMessage?.ptt) ? 'ptt' : 'audio';
  if (content.documentMessage) return 'document';
  if (content.stickerMessage) return 'sticker';
  if (content.locationMessage || content.liveLocationMessage) return content.liveLocationMessage ? 'live_location' : 'location';
  if (content.contactMessage || content.contactsArrayMessage) return content.contactsArrayMessage ? 'contacts' : 'contact';
  if (content.pollCreationMessage || content.pollCreationMessageV2 || content.pollCreationMessageV3) return 'poll';
  if (content.pollUpdateMessage) return 'poll_update';
  if (content.reactionMessage) return 'reaction';
  return '';
}

export function extractMessageQuoted(msg) {
  const content = unwrapMessage(msg);
  if (!content || typeof content !== "object") return null;

  let ctx = null;
  if (content.contextInfo && typeof content.contextInfo === "object") {
    ctx = content.contextInfo;
  } else {
    for (const val of Object.values(content)) {
      if (val && typeof val === "object" && val.contextInfo) {
        ctx = val.contextInfo;
        break;
      }
    }
  }
  if (!ctx || !ctx.stanzaId) return null;

  const stanzaId = String(ctx.stanzaId);
  const participant = ctx.participant ? String(ctx.participant).replace(/:\d+@/, "@").replace(/@.*/, "") : "";
  let quotedText = "";
  let quotedMedia = "";
  if (ctx.quotedMessage) {
    quotedText = extractMessageText(ctx.quotedMessage);
    quotedMedia = extractMessageMediaType(ctx.quotedMessage);
  }

  return {
    replyTo: stanzaId,
    quotedSender: participant,
    quotedBody: quotedText,
    quotedMedia: quotedMedia,
  };
}

export function createHistoryStore({
  dir,
  perChatLimit = 500,
  maxChats = 200,
  compactFactor = 3,
  canonicalize = null,
  log = () => {},
} = {}) {
  if (!dir) throw new Error('createHistoryStore requires a dir');

  /**
   * Map any identifier to the ONE key this chat is stored under.
   *
   * WhatsApp addresses the same person two ways: a phone JID
   * (`628…@s.whatsapp.net`) and a LID (`99179921686567@lid`). Without this the
   * transcript split in two — one file per form — so "baca chat si X" showed
   * only half the conversation. `canonicalize` (supplied by the bridge, which
   * owns the LID→phone map) collapses both onto the phone form.
   */
  function keyOf(chatId) {
    const base = normalizeChatKey(chatId);
    if (!base || !canonicalize) return base;
    try {
      return normalizeChatKey(canonicalize(base)) || base;
    } catch {
      return base;
    }
  }

  function ensureDir() {
    try {
      mkdirSync(dir, { recursive: true });
    } catch (err) {
      log(`[bridge] history dir unavailable: ${err.message}`);
    }
  }

  function fileFor(chatKey) {
    return path.join(dir, `${chatKey}.jsonl`);
  }

  function readRows(chatKey) {
    const file = fileFor(chatKey);
    if (!existsSync(file)) return [];
    try {
      return readFileSync(file, 'utf8')
        .split('\n')
        .filter(Boolean)
        .map((line) => {
          try { return JSON.parse(line); } catch { return null; }
        })
        .filter(Boolean);
    } catch (err) {
      log(`[bridge] history read failed for ${chatKey}: ${err.message}`);
      return [];
    }
  }

  function writeRows(chatKey, rows) {
    const file = fileFor(chatKey);
    const tmp = `${file}.tmp`;
    try {
      writeFileSync(tmp, rows.map((r) => JSON.stringify(r)).join('\n') + (rows.length ? '\n' : ''), 'utf8');
      renameSync(tmp, file);
    } catch (err) {
      log(`[bridge] history compact failed for ${chatKey}: ${err.message}`);
      try { if (existsSync(tmp)) unlinkSync(tmp); } catch {}
    }
  }

  /** Drop the least-recently-used chat files once the chat count cap is passed. */
  function pruneChats() {
    try {
      const files = readdirSync(dir).filter((f) => f.endsWith('.jsonl'));
      if (files.length <= maxChats) return;
      const withTime = files.map((f) => {
        const p = path.join(dir, f);
        let mtime = 0;
        try { mtime = statSync(p).mtimeMs; } catch {}
        return { p, mtime };
      }).sort((a, b) => a.mtime - b.mtime);
      for (const { p } of withTime.slice(0, files.length - maxChats)) {
        try { rmSync(p, { force: true }); } catch {}
      }
    } catch (err) {
      log(`[bridge] history prune failed: ${err.message}`);
    }
  }

  /**
   * Append one message to a chat's transcript. Idempotent on message id: a
   * duplicate (retry, echo) replaces the existing row instead of doubling it.
   */
  function append(chatId, entry) {
    const chatKey = keyOf(chatId);
    if (!chatKey || !entry || typeof entry !== 'object') return false;
    const id = entry.id || entry.messageId || '';
    ensureDir();

    let rows = readRows(chatKey);
    const bodyStr = typeof entry.body === 'string' ? entry.body : (extractMessageText(entry) || '');
    const mediaTypeStr = entry.mediaType || extractMessageMediaType(entry) || '';
    if (!bodyStr.trim() && !mediaTypeStr) return false;

    const row = {
      id,
      ts: Number(entry.ts) || Date.now(),
      fromMe: Boolean(entry.fromMe),
      sender: entry.sender ? String(entry.sender) : '',
      body: bodyStr,
      mediaType: mediaTypeStr,
    };
    // Whether this exact id was ALREADY on disk decides append vs rewrite: a
    // replaced row cannot be expressed as a new line, or the transcript would
    // grow a duplicate on every edit/retry.
    const existingIdx = id ? rows.findIndex((r) => r.id === id) : -1;
    if (existingIdx >= 0) rows[existingIdx] = row;
    else rows.push(row);

    // Keep chronological order so a tail read is the newest messages.
    rows.sort((a, b) => (a.ts || 0) - (b.ts || 0));
    if (rows.length > perChatLimit * compactFactor) {
      rows = rows.slice(-perChatLimit);
      writeRows(chatKey, rows);
    } else if (existingIdx < 0) {
      // Brand-new message: append one line (crash-safe, O(1)).
      try {
        appendFileSync(fileFor(chatKey), JSON.stringify(row) + '\n', 'utf8');
      } catch (err) {
        log(`[bridge] history append failed for ${chatKey}: ${err.message}`);
        return false;
      }
    } else {
      // Replaced/edited message: the old line is still on disk, so rewrite.
      writeRows(chatKey, rows);
    }
    if (rows.length % 50 === 0) pruneChats();
    return true;
  }

  /** Newest `limit` messages for a chat, chronological (oldest first). */
  function read(chatId, { limit = 50, before = null } = {}) {
    const chatKey = keyOf(chatId);
    if (!chatKey) return [];
    // Sort on read: messages can arrive out of order (a delayed delivery, a
    // resync replay) and are appended as they come, so file order is arrival
    // order, not conversation order.
    let rows = readRows(chatKey).sort((a, b) => (a.ts || 0) - (b.ts || 0));
    if (before) {
      const b = Number(before);
      if (Number.isFinite(b)) rows = rows.filter((r) => (r.ts || 0) < b);
    }
    const n = Math.max(1, Math.min(Number(limit) || 50, perChatLimit));
    return rows.slice(-n);
  }

  /** Total stored rows for a chat (read() caps at perChatLimit; this does not). */
  function count(chatId) {
    const chatKey = keyOf(chatId);
    if (!chatKey) return 0;
    return readRows(chatKey).length;
  }

  /** Chats that have a stored transcript, newest activity first. */
  function chats() {
    try {
      return readdirSync(dir)
        .filter((f) => f.endsWith('.jsonl'))
        .map((f) => {
          const key = f.replace(/\.jsonl$/, '');
          const rows = readRows(key);
          const last = rows[rows.length - 1];
          return { chatId: key, count: rows.length, lastTs: last?.ts || 0 };
        })
        .filter((c) => c.count > 0)
        .sort((a, b) => b.lastTs - a.lastTs);
    } catch {
      return [];
    }
  }

  function clear(chatId) {
    const chatKey = keyOf(chatId);
    if (!chatKey) return false;
    try { unlinkSync(fileFor(chatKey)); return true; } catch { return false; }
  }

  return { append, read, count, chats, clear, normalizeChatKey };
}
