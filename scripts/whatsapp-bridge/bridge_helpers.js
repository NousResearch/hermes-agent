import path from 'path';
import { mkdirSync, writeFileSync } from 'fs';
import { randomBytes } from 'crypto';
import { format } from 'util';
import { MEDIA_FIELDS, mediaKeyBytes, mediaKeyState } from './media_key_capture.js';

export const MIME_MAP = {
  jpg: 'image/jpeg', jpeg: 'image/jpeg', png: 'image/png',
  webp: 'image/webp', gif: 'image/gif', bmp: 'image/bmp', heic: 'image/heic', heif: 'image/heif',
  mp4: 'video/mp4', mov: 'video/quicktime', avi: 'video/x-msvideo',
  mkv: 'video/x-matroska', '3gp': 'video/3gpp', webm: 'video/webm',
  mp3: 'audio/mpeg', m4a: 'audio/mp4', ogg: 'audio/ogg', opus: 'audio/opus',
  wav: 'audio/wav', aac: 'audio/aac', flac: 'audio/flac',
  pdf: 'application/pdf',
  doc: 'application/msword',
  docx: 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
  xls: 'application/vnd.ms-excel',
  xlsx: 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
  ppt: 'application/vnd.ms-powerpoint',
  pptx: 'application/vnd.openxmlformats-officedocument.presentationml.presentation',
  zip: 'application/zip',
  rar: 'application/vnd.rar',
  '7z': 'application/x-7z-compressed',
  tar: 'application/x-tar',
  gz: 'application/gzip',
  epub: 'application/epub+zip',
  apk: 'application/vnd.android.package-archive',
  py: 'text/plain',
  txt: 'text/plain',
  // WhatsApp clients pick the file extension from the MIME type, NOT from
  // `fileName`. An unmapped extension fell through to `application/octet-stream`
  // and every `.md` guide arrived on the phone as `<name>.md.bin`. Markdown (and
  // every other plain-text format) is sent as `text/plain`: universally known,
  // so the bubble keeps the real filename instead of collapsing to `.bin`.
  // Do NOT use `text/markdown` here — Android's MimeTypeMap does not ship it and
  // falls back to `bin` again.
  md: 'text/plain',
  markdown: 'text/plain',
  mdown: 'text/plain',
  log: 'text/plain',
  csv: 'text/plain',
  tsv: 'text/plain',
  yaml: 'text/plain',
  yml: 'text/plain',
  ini: 'text/plain',
  cfg: 'text/plain',
  conf: 'text/plain',
  env: 'text/plain',
  srt: 'text/plain',
  vtt: 'text/plain',
  tex: 'text/plain',
  r: 'text/plain',
  sql: 'text/plain',
  js: 'text/plain',
  mjs: 'text/plain',
  cjs: 'text/plain',
  ts: 'text/plain',
  tsx: 'text/plain',
  jsx: 'text/plain',
  css: 'text/plain',
  scss: 'text/plain',
  html: 'text/plain',
  htm: 'text/plain',
  xml: 'text/plain',
  sh: 'text/plain',
  bash: 'text/plain',
  zsh: 'text/plain',
  ps1: 'text/plain',
  bat: 'text/plain',
  go: 'text/plain',
  rs: 'text/plain',
  java: 'text/plain',
  kt: 'text/plain',
  c: 'text/plain',
  h: 'text/plain',
  cpp: 'text/plain',
  hpp: 'text/plain',
  rb: 'text/plain',
  php: 'text/plain',
  lua: 'text/plain',
  toml: 'text/plain',
  diff: 'text/plain',
  patch: 'text/plain',
  json: 'application/json',
};

/**
 * MIME type for an outgoing attachment. Unknown extensions fall back to
 * `application/octet-stream`, which makes WhatsApp render the file as `.bin`,
 * so every plain-text extension above must stay mapped.
 */
export function mimeForFile(filePath) {
  const ext = String(filePath || '').toLowerCase().split('.').pop();
  return MIME_MAP[ext] || 'application/octet-stream';
}

export function normalizeWhatsAppId(value) {
  if (!value) return '';
  // Baileys reports the bot's own ids device-qualified (`<user>:<device>@lid`), while
  // inbound mentionedJid / contextInfo.participant are not. Drop the suffix so both
  // forms compare equal; the old `':' -> '@'` swap produced `<user>@<device>@lid`,
  // which never matched and silently broke @mention / reply-to-bot gating in groups.
  return String(value).replace(/:\d+(?=@)/, '').replace(/:\d+$/, '');
}

function unwrapMessageEnvelopes(content) {
  let cur = content;
  // Envelopes nest (ephemeral wrapping viewOnce wrapping the payload); peel
  // until an inner message is reached so nested quotes resolve too.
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
  return cur;
}

export function getMessageContent(msg) {
  const raw = (msg && typeof msg === 'object' && 'message' in msg) ? (msg.message || {}) : (msg || {});
  let content = unwrapMessageEnvelopes(raw);
  if (content?.templateMessage?.hydratedTemplate) return content.templateMessage.hydratedTemplate;
  if (content?.templateMessage?.hydratedFourRowTemplate) return content.templateMessage.hydratedFourRowTemplate;
  if (content?.buttonsMessage) return content.buttonsMessage;
  if (content?.listMessage) return content.listMessage;
  return content;
}

/**
 * Extract button/list response text from interactive replies.
 * Handles interactiveResponseMessage (nativeFlow quick_reply / single_select),
 * buttonsResponseMessage, templateButtonReplyMessage, and listResponseMessage.
 */
export function extractButtonResponse(messageContent) {
  if (!messageContent || typeof messageContent !== 'object') return null;

  if (messageContent.interactiveResponseMessage) {
    const irm = messageContent.interactiveResponseMessage;
    let selectedId = '';
    let displayText = '';

    if (irm.nativeFlowResponseMessage) {
      const nfm = irm.nativeFlowResponseMessage;
      if (nfm.paramsJson) {
        try {
          const parsed = JSON.parse(nfm.paramsJson);
          selectedId = String(parsed.id || parsed.selectedId || '');
          displayText = String(parsed.display_text || parsed.title || '');
        } catch {}
      }
      if (!selectedId && nfm.name) {
        selectedId = String(nfm.name);
      }
    }
    if (!displayText && irm.body?.text) {
      displayText = String(irm.body.text);
    }
    const text = selectedId || displayText;
    if (text) {
      return {
        type: 'interactiveResponseMessage',
        selectedId: selectedId || text,
        displayText: displayText || text,
        text,
      };
    }
  }

  if (messageContent.buttonsResponseMessage) {
    const brm = messageContent.buttonsResponseMessage;
    const selectedId = String(brm.selectedButtonId || '');
    const displayText = String(brm.selectedDisplayText || '');
    const text = selectedId || displayText;
    if (text) {
      return {
        type: 'buttonsResponseMessage',
        selectedId: selectedId || text,
        displayText: displayText || text,
        text,
      };
    }
  }

  if (messageContent.templateButtonReplyMessage) {
    const tbrm = messageContent.templateButtonReplyMessage;
    const selectedId = String(tbrm.selectedId || '');
    const displayText = String(tbrm.selectedDisplayText || '');
    const text = selectedId || displayText;
    if (text) {
      return {
        type: 'templateButtonReplyMessage',
        selectedId: selectedId || text,
        displayText: displayText || text,
        text,
      };
    }
  }

  if (messageContent.listResponseMessage) {
    const lrm = messageContent.listResponseMessage;
    const selectedId = String(lrm.singleSelectReply?.selectedRowId || '');
    const displayText = String(lrm.title || lrm.description || '');
    const text = selectedId || displayText;
    if (text) {
      return {
        type: 'listResponseMessage',
        selectedId: selectedId || text,
        displayText: displayText || text,
        text,
      };
    }
  }

  return null;
}

/**
 * Local patch (NOT upstream): the single source of truth for "what text does
 * this message carry". A wake call ("!...") can arrive as plain text OR as the
 * CAPTION on a photo / view-once / video / document. Every gate that decides
 * whether the owner called the assistant must read captions too, otherwise a
 * caption wake call is silently dropped as owner_online_silent and the owner
 * sees no reply and no reason.
 *
 * Returns the trimmed text, or '' when the message carries none.
 */
export function extractWakeText(content) {
  if (!content || typeof content !== 'object') return '';
  const btn = extractButtonResponse(content);
  if (btn?.text) return btn.text;
  return String(
    content.conversation
    || content.extendedTextMessage?.text
    || content.imageMessage?.caption
    || content.videoMessage?.caption
    || content.documentMessage?.caption
    || content.contentText
    || content.hydratedContentText
    || content.title
    || '',
  ).trim();
}

export function getContextInfo(messageContent) {
  if (!messageContent || typeof messageContent !== 'object') return {};
  if (messageContent.contextInfo && typeof messageContent.contextInfo === 'object') {
    return messageContent.contextInfo;
  }
  for (const value of Object.values(messageContent)) {
    if (value && typeof value === 'object' && value.contextInfo) {
      return value.contextInfo;
    }
  }
  return {};
}

export function createBoundedMessageStore(limit = 512) {
  const byId = new Map();

  function remember(msg) {
    const id = msg?.key?.id;
    if (!id) return;
    byId.delete(id);
    byId.set(id, msg);
    while (byId.size > limit) {
      const oldest = byId.keys().next().value;
      byId.delete(oldest);
    }
  }

  function get(id) {
    if (!id || !byId.has(id)) return null;
    const msg = byId.get(id);
    byId.delete(id);
    byId.set(id, msg);
    return msg;
  }

  // Local patch (NOT upstream): enumerate cached entries (used by GET /rvo).
  function list() {
    return Array.from(byId.entries()).map(([id, value]) => ({ id, value }));
  }

  return { remember, get, list };
}

/**
 * Bounded cache of the already-downloaded media (and plain text) for
 * recently seen inbound messages, keyed by "chatId:messageId".
 *
 * When a user replies to an earlier message, Baileys' contextInfo.quotedMessage
 * only carries a thumbnail-sized stub for media (or nothing at all for an
 * uncaptioned attachment) — never a way to re-fetch the full original file.
 * Without this cache, replying to a photo/video/document/voice note with no
 * caption gives the agent no text and no media reference: it looks like the
 * message never had an attachment. Since extractBridgeEvent already downloads
 * and caches the media for every inbound message as it arrives, remembering
 * that outcome here lets a later reply resolve the original file path.
 */
export function createQuotedMediaCache(limit = 512) {
  const byKey = new Map();

  function key(chatId, messageId) {
    return `${chatId || ''}:${messageId || ''}`;
  }

  function remember(chatId, messageId, payload) {
    if (!messageId) return;
    const k = key(chatId, messageId);
    byKey.delete(k);
    byKey.set(k, payload);
    while (byKey.size > limit) {
      const oldest = byKey.keys().next().value;
      byKey.delete(oldest);
    }
  }

  function get(chatId, messageId) {
    if (!messageId) return null;
    return byKey.get(key(chatId, messageId)) || null;
  }

  return { remember, get };
}

/**
 * Local patch (NOT upstream): open a view-once envelope and clear its
 * "view once" flags so the media becomes an ordinary, downloadable message.
 *
 * This is the technique the "!rvo" / "#dvo" Baileys bots use. A view-once
 * message is technically identical to a normal media message with a
 * `viewOnce: true` flag; WhatsApp's own clients hide it, but the payload
 * (url + mediaKey + caption) is intact. Flipping the flag back to false makes
 * `downloadMediaMessage` treat it as normal media.
 *
 * Returns `{ message, mediaType }` where `message` is the inner message
 * (e.g. `{ imageMessage: {...} }`) with `viewOnce` cleared, or null when the
 * payload carries no view-once media at all.
 */
export function openViewOnceEnvelope(rawMessage) {
  if (!rawMessage || typeof rawMessage !== 'object') return null;
  let cur = rawMessage;
  for (let i = 0; i < 8 && cur; i++) {
    const next =
      cur.viewOnceMessage?.message ??
      cur.viewOnceMessageV2?.message ??
      cur.viewOnceMessageV2Extension?.message;
    if (next === undefined) break;
    cur = next;
  }
  // `cur` is now the inner message (imageMessage/videoMessage/...) or the
  // original object when there was no envelope at all.
  const inner = cur;
  const mediaKeyName = ['imageMessage', 'videoMessage', 'audioMessage'].find(
    (name) => inner?.[name],
  );
  if (!mediaKeyName) return null;
  const media = { ...inner[mediaKeyName] };
  // The flag lives on the media object; clearing it is what makes the payload
  // downloadable/forwardable as ordinary media.
  if (media.viewOnce !== undefined) media.viewOnce = false;
  const message = { [mediaKeyName]: media };
  const mediaType = mediaKeyName === 'imageMessage'
    ? 'image'
    : mediaKeyName === 'videoMessage'
      ? (media.gifPlayback ? 'gif' : 'video')
      : 'audio';
  return { message, mediaType, caption: media.caption || '' };
}

/**
 * Local patch (NOT upstream): describe which download fields a media payload
 * actually carries, without exposing any value. Quoted copies of view-once
 * media can arrive with the media object present but its url/directPath
 * withheld by WhatsApp (empty string / absent), which Baileys rejects with
 * "No valid media URL or directPath present in message" — and its automatic
 * re-upload only fires on HTTP 404/410, never on that 400. Field presence is
 * what decides whether a direct download, a media-retry re-upload, or no
 * recovery at all is possible.
 */
export function describeMediaDownloadFields(mediaMsg) {
  const media = mediaMsg && typeof mediaMsg === 'object' ? mediaMsg : {};
  const nonEmpty = (v) => typeof v === 'string' && v.length > 0;
  const key = media.mediaKey;
  let keyState = 'absent';
  if (key !== undefined && key !== null) {
    const len = typeof key === 'string'
      ? key.length
      : (typeof key?.length === 'number' ? key.length : (typeof key?.byteLength === 'number' ? key.byteLength : 0));
    keyState = len > 0 ? 'present' : 'empty';
  }
  return {
    hasUrl: nonEmpty(media.url),
    hasDirectPath: nonEmpty(media.directPath),
    hasThumbnailDirectPath: nonEmpty(media.thumbnailDirectPath),
    keyState,
    viewOnce: media.viewOnce === true,
  };
}

/**
 * Local patch (NOT upstream): decide how a quoted media payload can be
 * downloaded, mirroring Baileys' own rules (downloadContentFromMessage needs
 * a non-empty directPath or url; updateMediaMessage's media-retry re-upload
 * needs the mediaKey to encrypt the retry request):
 *   - 'direct'        a usable url/directPath is present
 *   - 'reupload'      fields withheld but mediaKey present: ask the phone to
 *                     re-upload via updateMediaMessage, then download
 *   - 'unrecoverable' neither: WhatsApp withheld everything downloadable
 */
export function planQuotedMediaDownload(mediaMsg) {
  const fields = describeMediaDownloadFields(mediaMsg);
  if (fields.hasDirectPath || fields.hasUrl || fields.hasThumbnailDirectPath) {
    return { action: 'direct', fields };
  }
  if (fields.keyState === 'present') {
    return { action: 'reupload', fields };
  }
  return { action: 'unrecoverable', fields };
}

export function pollCreationMessageSecret(pollCreation) {
  return pollCreation?.message?.messageContextInfo?.messageSecret
    || pollCreation?.messageContextInfo?.messageSecret
    || null;
}

function uniqueStrings(values) {
  const seen = new Set();
  const out = [];
  for (const value of values || []) {
    const text = String(value || '').trim();
    if (!text || seen.has(text)) continue;
    seen.add(text);
    out.push(text);
  }
  return out;
}

export function pollUpdateForAggregation({
  pollUpdateMessage,
  pollUpdateMessageKey,
  pollCreation,
  decryptPollVote,
  getKeyAuthor,
  meId = 'me',
  pollCreatorJids = [],
  voterJids = [],
}) {
  if (!pollUpdateMessage) return null;
  const updateKey = pollUpdateMessage.pollUpdateMessageKey
    || pollUpdateMessageKey
    || pollUpdateMessage.key;
  if (!updateKey) return null;

  if (pollUpdateMessage.vote?.selectedOptions) {
    return {
      pollUpdateMessageKey: updateKey,
      vote: pollUpdateMessage.vote,
      senderTimestampMs: pollUpdateMessage.senderTimestampMs,
    };
  }

  const creationKey = pollUpdateMessage.pollCreationMessageKey;
  const secret = pollCreationMessageSecret(pollCreation);
  if (
    !creationKey?.id
    || !secret
    || !pollUpdateMessage.vote?.encPayload
    || !pollUpdateMessage.vote?.encIv
    || typeof decryptPollVote !== 'function'
    || typeof getKeyAuthor !== 'function'
  ) {
    return null;
  }

  // Baileys poll decryption keys include both creator and voter JIDs.  On
  // WhatsApp LID chats, the poll creator can be the linked-device LID even
  // when sock.user.id is the classic @s.whatsapp.net JID.  Try the exact
  // candidates the live bridge knows before falling back to the generic helper.
  const creatorCandidates = uniqueStrings([
    ...pollCreatorJids,
    getKeyAuthor(creationKey, meId),
  ]);
  const voterCandidates = uniqueStrings([
    ...voterJids,
    getKeyAuthor(updateKey, meId),
  ]);

  let lastError = null;
  for (const pollCreatorJid of creatorCandidates) {
    for (const voterJid of voterCandidates) {
      try {
        const vote = decryptPollVote(pollUpdateMessage.vote, {
          pollCreatorJid,
          pollMsgId: creationKey.id,
          pollEncKey: secret,
          voterJid,
        });
        return {
          pollUpdateMessageKey: updateKey,
          vote,
          senderTimestampMs: pollUpdateMessage.senderTimestampMs,
        };
      } catch (err) {
        lastError = err;
      }
    }
  }
  if (lastError) throw lastError;
  return null;
}

export function addMentions(payload, mentions) {
  if (payload && Array.isArray(mentions) && mentions.length > 0) {
    payload.mentions = mentions;
  }
  return payload;
}

export function buildTextSendPayload(text, { replyTo, messageStore, mentions } = {}) {
  const content = addMentions({ text }, mentions);
  const options = {};
  const quoted = messageStore?.get(replyTo);
  if (quoted?.key && quoted?.message) {
    // Baileys expects quoted messages as sendMessage options, not inside the
    // message content payload. Keeping this split avoids silently sending a
    // literal/ignored `quoted` field instead of a native WhatsApp reply.
    options.quoted = quoted;
  }
  return { content, options };
}

export function buildLocationPayload({ latitude, longitude, name, address } = {}) {
  const lat = Number(latitude);
  const lon = Number(longitude);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) {
    throw new Error('latitude and longitude must be numbers');
  }
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) {
    throw new Error('latitude/longitude out of range');
  }

  const location = {
    degreesLatitude: lat,
    degreesLongitude: lon,
  };
  if (name) location.name = String(name);
  if (address) location.address = String(address);
  return { location };
}

function textFromQuotedMessage(quotedMessage) {
  const content = unwrapMessageEnvelopes(quotedMessage);
  if (!content) return '';
  const btn = extractButtonResponse(content);
  if (btn?.text) return btn.text;
  if (content.conversation) return content.conversation;
  if (content.extendedTextMessage?.text) return content.extendedTextMessage.text;
  if (content.imageMessage?.caption) return content.imageMessage.caption;
  if (content.videoMessage?.caption) return content.videoMessage.caption;
  if (content.documentMessage?.caption) return content.documentMessage.caption;
  if (content.contentText) return content.contentText;
  if (content.hydratedContentText) return content.hydratedContentText;
  if (content.title && !content.pollCreationMessage) return content.title;
  if (content.documentMessage?.fileName) return `[Document: ${content.documentMessage.fileName}]`;
  if (content.locationMessage) return formatLocationText(content.locationMessage, false);
  if (content.contactMessage) return formatContactText(content.contactMessage);
  if (content.pollCreationMessage) return formatPollText(content.pollCreationMessage);
  return '';
}

export function mediaExtForMime(mime, fallback) {
  const normalized = String(mime || '').split(';', 1)[0].toLowerCase();
  const extMap = {
    'image/jpeg': '.jpg',
    'image/png': '.png',
    'image/webp': '.webp',
    'image/gif': '.gif',
    'video/mp4': '.mp4',
    'video/quicktime': '.mov',
    'video/x-matroska': '.mkv',
    'audio/ogg': '.ogg',
    'audio/mp4': '.m4a',
    'audio/mpeg': '.mp3',
    'application/pdf': '.pdf',
    // On-demand fetch v1 (spec §7, decision P-5): map the common document
    // types explicitly so files without a clear name do not fall to `.bin`.
    'application/vnd.openxmlformats-officedocument.wordprocessingml.document': '.docx',
    'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet': '.xlsx',
    'application/vnd.openxmlformats-officedocument.presentationml.presentation': '.pptx',
    'application/zip': '.zip',
    'application/vnd.android.package-archive': '.apk',
  };
  return extMap[normalized] || fallback;
}

export function defaultWriteMediaFile({ buffer, dir, prefix, ext, fileName }) {
  mkdirSync(dir, { recursive: true });
  let safeName = fileName ? `_${path.basename(fileName).replace(/[^a-zA-Z0-9._-]/g, '_')}` : '';
  if (safeName && ext && !path.extname(safeName)) {
    safeName = `${safeName}${ext}`;
  }
  const filePath = path.join(dir, `${prefix}_${randomBytes(6).toString('hex')}${safeName || ext}`);
  writeFileSync(filePath, buffer);
  return filePath;
}

function formatLocationText(location, isLive) {
  const name = location.name || location.address || '';
  const lat = location.degreesLatitude ?? location.latitude;
  const lng = location.degreesLongitude ?? location.longitude;
  const kind = isLive ? 'Live location' : 'Location';
  const coords = lat !== undefined && lng !== undefined ? `${lat},${lng}` : '';
  return `[${kind}: ${[name, coords].filter(Boolean).join(' ')}]`;
}

function locationMetadata(location, isLive) {
  return {
    name: location.name || '',
    address: location.address || '',
    latitude: location.degreesLatitude ?? location.latitude ?? null,
    longitude: location.degreesLongitude ?? location.longitude ?? null,
    isLive,
  };
}

function formatContactText(contact) {
  const name = contact.displayName || contact.vcard?.match(/FN:(.+)/)?.[1] || 'unknown';
  const phone = contact.vcard?.match(/TEL[^:]*:(.+)/)?.[1] || '';
  return `[Contact: ${[name, phone].filter(Boolean).join(' ')}]`;
}

function formatContactsText(contacts) {
  const names = contacts.map(c => c.displayName).filter(Boolean);
  return `[Contacts: ${names.join(', ') || contacts.length}]`;
}

function formatReactionText(reaction) {
  const emoji = reaction.text || '';
  const target = reaction.key?.id || '';
  return `[Reaction: ${emoji}${target ? ` to ${target}` : ''}]`;
}

function pollOptions(poll) {
  return (poll.options || [])
    .map(option => option.optionName || option.name)
    .filter(Boolean);
}

function formatPollText(poll) {
  const question = poll.name || poll.title || 'poll';
  const options = pollOptions(poll);
  return `[Poll: ${question}${options.length ? ` Options: ${options.join(', ')}` : ''}]`;
}

function formatPollUpdateText(update) {
  const target = update.pollCreationMessageKey?.id || update.key?.id || '';
  return `[Poll update${target ? `: ${target}` : ''}]`;
}

/**
 * Append a visible note for media that failed to download, so the agent knows
 * something was sent rather than silently losing the attachment. Returns
 * `content` unchanged when nothing failed. (Port of nanoclaw#2895.)
 */
export function appendMediaFailureNote(content, failures) {
  if (!failures || failures.length === 0) return content;
  const note = failures.map((t) => `[${t} could not be downloaded]`).join(' ');
  return content ? `${content}\n${note}` : note;
}

export async function extractBridgeEvent({
  msg,
  chatId,
  senderId,
  senderNumber,
  botIds = [],
  isGroup = false,
  downloadMedia,
  writeMediaFile,
  cacheDirs = {},
  lookupQuotedMedia,
  onDownloadFailure,
}) {
  const messageContent = getMessageContent(msg);
  const contextInfo = getContextInfo(messageContent);
  const mentionedIds = Array.from(new Set((contextInfo?.mentionedJid || []).map(normalizeWhatsAppId).filter(Boolean)));
  const quotedMessageId = contextInfo?.stanzaId || null;
  const quotedParticipant = normalizeWhatsAppId(contextInfo?.participant || '') || null;
  const quotedRemoteJid = normalizeWhatsAppId(contextInfo?.remoteJid || '') || null;
  const hasQuotedMessage = !!contextInfo?.quotedMessage;
  let quotedText = textFromQuotedMessage(contextInfo?.quotedMessage);
  let quotedMediaUrls = [];
  let quotedMediaType = '';
  let quotedMediaUnrecoverable = false;

  // contextInfo.quotedMessage only ever carries a thumbnail-sized stub for
  // media (or nothing for an uncaptioned attachment) — never a way to
  // re-fetch the original file. Resolve the quoted message's already-cached
  // media (downloaded when it first arrived) via lookupQuotedMedia so a
  // reply to an uncaptioned photo/video/document/voice note still gives the
  // agent the original file, not just silence.
  if (quotedMessageId && typeof lookupQuotedMedia === 'function') {
    const quotedFromMe = Boolean(
      quotedParticipant && botIds.some((id) => normalizeWhatsAppId(id) === quotedParticipant),
    );
    const original = await lookupQuotedMedia(
      quotedRemoteJid || chatId,
      quotedMessageId,
      contextInfo?.quotedMessage,
      { participant: quotedParticipant, fromMe: quotedFromMe },
    );
    if (original) {
      if (original.hasMedia && original.mediaUrls?.length) {
        quotedMediaUrls = original.mediaUrls;
        quotedMediaType = original.mediaType || '';
        if (!quotedText) {
          quotedText = {
            image: 'sent an image',
            video: 'sent a video',
            gif: 'sent a GIF',
            audio: 'sent an audio message',
            ptt: 'sent a voice message',
            document: 'sent a document',
            sticker: 'sent a sticker',
          }[original.mediaType] || 'sent media';
        }
      } else if (original.unrecoverable) {
        // Local patch (NOT upstream): the quoted media exists but WhatsApp
        // withheld every downloadable field from this device (the opened
        // view-once case). Say so in the event instead of leaving the agent
        // to guess — a generic "quote it again" reply is wrong when the user
        // already quoted it; the honest answer is that this copy cannot be
        // recovered and the sender would need to re-send it as normal media.
        quotedMediaUnrecoverable = true;
        const note = '[quoted media could not be recovered: WhatsApp withheld its download fields from this device]';
        quotedText = quotedText ? `${quotedText}\n${note}` : note;
      } else if (original.body && !quotedText) {
        quotedText = original.body;
      }
    }
  }

  let body = '';
  let hasMedia = false;
  let mediaType = '';
  let mime = '';
  let fileName = '';
  let nativeType = '';
  const mediaUrls = [];
  const nativeMetadata = {};

  const mediaFailures = [];

  const saveMedia = async ({ mediaMessage, dir, prefix, fallbackExt, fileName: name, type }) => {
    if (!downloadMedia) return;
    try {
      const buf = await downloadMedia(msg);
      const ext = mediaExtForMime(mediaMessage?.mimetype, fallbackExt);
      const writer = writeMediaFile || defaultWriteMediaFile;
      const saved = await writer({ buffer: buf, dir, prefix, ext, fileName: name });
      if (saved) mediaUrls.push(saved);
    } catch (err) {
      // A failed CDN fetch (expired media URL, transient network error) must
      // never reject out of extractBridgeEvent — that would drop this message
      // AND every remaining message in the same upsert batch. Record the
      // failure so the agent is told media was sent instead of losing it
      // silently. (Port of nanoclaw#2895's never-silently-drop guarantee; the
      // reuploadRequest recovery half is already wired in bridge.js.)
      mediaFailures.push(type || 'media');
      try {
        console.warn(`[bridge] failed to download inbound ${type || 'media'}:`, err?.message || err);
      } catch {}
      // Download-side instrumentation (media_download_probe.js): hand the raw
      // error up so the caller persists the ATTEMPT TIMESTAMP and the CDN HTTP
      // STATUS as separate fields. The status is extracted here (not folded
      // into the error string) so a 403/410 lands in its own bucket instead of
      // being smeared into "bad decrypt". Fire-and-forget: a probe failure must
      // never affect the message pipeline.
      try {
        onDownloadFailure?.({
          type: type || 'media',
          mediaMessage,
          err,
          messageTs: msg?.messageTimestamp,
        });
      } catch {}
    }
  };

  const btn = extractButtonResponse(messageContent);
  if (btn?.text) {
    body = btn.text;
    nativeType = btn.type;
    nativeMetadata.buttonResponse = {
      type: btn.type,
      selectedId: btn.selectedId,
      displayText: btn.displayText,
    };
  } else if (messageContent.conversation) {
    body = messageContent.conversation;
    nativeType = 'conversation';
  } else if (messageContent.extendedTextMessage?.text) {
    body = messageContent.extendedTextMessage.text;
    nativeType = 'extendedTextMessage';
  } else if (messageContent.contentText) {
    body = messageContent.contentText;
    nativeType = 'buttonsMessage';
  } else if (messageContent.hydratedContentText) {
    body = messageContent.hydratedContentText;
    nativeType = 'templateMessage';
  } else if (messageContent.title && !messageContent.pollCreationMessage) {
    body = messageContent.title;
    nativeType = 'listMessage';
  } else if (messageContent.imageMessage) {
    const item = messageContent.imageMessage;
    body = item.caption || '';
    hasMedia = true;
    mediaType = 'image';
    nativeType = 'imageMessage';
    mime = item.mimetype || 'image/jpeg';
    await saveMedia({ mediaMessage: item, dir: cacheDirs.image, prefix: 'img', fallbackExt: '.jpg', type: 'image' });
  } else if (messageContent.videoMessage) {
    const item = messageContent.videoMessage;
    body = item.caption || '';
    hasMedia = true;
    mediaType = item.gifPlayback ? 'gif' : 'video';
    nativeType = 'videoMessage';
    mime = item.mimetype || 'video/mp4';
    nativeMetadata.video = { gifPlayback: !!item.gifPlayback };
    await saveMedia({ mediaMessage: item, dir: cacheDirs.document, prefix: 'vid', fallbackExt: '.mp4', type: mediaType });
  } else if (messageContent.audioMessage || messageContent.pttMessage) {
    const item = messageContent.pttMessage || messageContent.audioMessage;
    hasMedia = true;
    mediaType = item.ptt || messageContent.pttMessage ? 'ptt' : 'audio';
    nativeType = messageContent.pttMessage ? 'pttMessage' : 'audioMessage';
    mime = item.mimetype || 'audio/ogg';
    nativeMetadata.audio = { ptt: mediaType === 'ptt' };
    await saveMedia({ mediaMessage: item, dir: cacheDirs.audio, prefix: 'aud', fallbackExt: '.ogg', type: 'audio' });
  } else if (messageContent.documentMessage) {
    const item = messageContent.documentMessage;
    body = item.caption || '';
    hasMedia = true;
    mediaType = 'document';
    nativeType = 'documentMessage';
    mime = item.mimetype || 'application/octet-stream';
    fileName = item.fileName || 'document';
    await saveMedia({ mediaMessage: item, dir: cacheDirs.document, prefix: 'doc', fallbackExt: '.bin', fileName, type: 'document' });
  } else if (messageContent.stickerMessage) {
    hasMedia = true;
    mediaType = 'sticker';
    nativeType = 'stickerMessage';
    mime = messageContent.stickerMessage.mimetype || 'image/webp';
    body = '[Sticker]';
    nativeMetadata.sticker = {
      animated: !!messageContent.stickerMessage.isAnimated,
      mimetype: mime,
    };
    await saveMedia({ mediaMessage: messageContent.stickerMessage, dir: cacheDirs.image, prefix: 'sticker', fallbackExt: '.webp', type: 'sticker' });
  } else if (messageContent.locationMessage || messageContent.liveLocationMessage) {
    const isLive = !!messageContent.liveLocationMessage;
    const item = messageContent.liveLocationMessage || messageContent.locationMessage;
    mediaType = isLive ? 'live_location' : 'location';
    nativeType = isLive ? 'liveLocationMessage' : 'locationMessage';
    body = formatLocationText(item, isLive);
    nativeMetadata.location = locationMetadata(item, isLive);
  } else if (messageContent.contactMessage) {
    mediaType = 'contact';
    nativeType = 'contactMessage';
    body = formatContactText(messageContent.contactMessage);
    nativeMetadata.contact = {
      displayName: messageContent.contactMessage.displayName || '',
      vcard: messageContent.contactMessage.vcard || '',
    };
  } else if (messageContent.contactsArrayMessage) {
    const contacts = messageContent.contactsArrayMessage.contacts || [];
    mediaType = 'contacts';
    nativeType = 'contactsArrayMessage';
    body = formatContactsText(contacts);
    nativeMetadata.contacts = contacts.map(contact => ({
      displayName: contact.displayName || '',
      vcard: contact.vcard || '',
    }));
  } else if (messageContent.reactionMessage) {
    mediaType = 'reaction';
    nativeType = 'reactionMessage';
    body = formatReactionText(messageContent.reactionMessage);
    nativeMetadata.reaction = {
      text: messageContent.reactionMessage.text || '',
      messageId: messageContent.reactionMessage.key?.id || '',
      remoteJid: normalizeWhatsAppId(messageContent.reactionMessage.key?.remoteJid || ''),
      participant: normalizeWhatsAppId(messageContent.reactionMessage.key?.participant || ''),
    };
  } else if (messageContent.pollCreationMessage || messageContent.pollCreationMessageV2 || messageContent.pollCreationMessageV3) {
    const item = messageContent.pollCreationMessage || messageContent.pollCreationMessageV2 || messageContent.pollCreationMessageV3;
    mediaType = 'poll';
    nativeType = messageContent.pollCreationMessage ? 'pollCreationMessage' : messageContent.pollCreationMessageV2 ? 'pollCreationMessageV2' : 'pollCreationMessageV3';
    body = formatPollText(item);
    nativeMetadata.poll = {
      question: item.name || item.title || '',
      options: pollOptions(item),
      selectableCount: item.selectableOptionsCount || item.selectableCount || 1,
    };
  } else if (messageContent.pollUpdateMessage) {
    mediaType = 'poll_update';
    nativeType = 'pollUpdateMessage';
    body = formatPollUpdateText(messageContent.pollUpdateMessage);
    nativeMetadata.pollUpdate = messageContent.pollUpdateMessage;
  }

  // Surface failed downloads to the agent instead of silently losing the
  // attachment. Applied before the generic "[<type> received]" fallback so an
  // uncaptioned message whose download failed reads "[image could not be
  // downloaded]" rather than claiming the media arrived.
  body = appendMediaFailureNote(body, mediaFailures);

  if (hasMedia && !body) {
    body = `[${mediaType} received]`;
  }

  // Local patch (NOT upstream): record the media-key state at PARSE time.
  // The ingest hook (media_key_capture.js) sees the raw envelope the moment it
  // arrives; this is the second observation point, taken after the message has
  // been classified — so a key that was present at ingest but whose download
  // later failed (bad decrypt / expired URL) is visible as `present + failure`
  // rather than being lumped into the empty-key bucket. Only the key STATE and
  // byte length are exposed, never the key bytes.
  const _mediaField = MEDIA_FIELDS.find((f) => messageContent?.[f]);
  const _mediaObj = _mediaField ? messageContent[_mediaField] : null;
  const mediaKeyInfo = _mediaObj
    ? {
      field: _mediaField,
      state: mediaKeyState(_mediaObj.mediaKey),
      bytes: mediaKeyBytes(_mediaObj.mediaKey),
      hasUrl: Boolean(_mediaObj.url || _mediaObj.directPath),
    }
    : null;

  return {
    messageId: msg.key.id,
    chatId,
    senderId,
    senderName: msg.pushName || senderNumber,
    chatName: isGroup ? (chatId.split('@')[0]) : (msg.pushName || senderNumber),
    isGroup,
    body,
    hasMedia,
    mediaType,
    mime,
    fileName,
    nativeType,
    nativeMetadata,
    mediaUrls,
    mediaKeyInfo,
    mediaFailures,
    mentionedIds,
    quotedMessageId,
    quotedParticipant,
    quotedRemoteJid,
    quotedText,
    quotedMediaUrls,
    quotedMediaType,
    quotedMediaUnrecoverable,
    hasQuotedMessage,
    botIds,
    readReceiptKey: {
      remoteJid: msg.key.remoteJid || chatId,
      id: msg.key.id,
      participant: msg.key.participant || senderId,
      fromMe: Boolean(msg.key.fromMe),
    },
    timestamp: msg.messageTimestamp,
    isButtonResponse: Boolean(btn?.text),
  };
}

export function inferMediaType(ext) {
  if (['jpg', 'jpeg', 'png', 'webp', 'gif'].includes(ext)) return 'image';
  if (['mp4', 'mov', 'avi', 'mkv', '3gp'].includes(ext)) return 'video';
  if (['ogg', 'opus', 'mp3', 'wav', 'm4a'].includes(ext)) return 'audio';
  return 'document';
}

export function inboundReadReceiptKeys({ key, enabled }) {
  if (!enabled || !key || key.fromMe || !key.id || !key.remoteJid) return [];
  // Preserve participant for group messages: Baileys needs the original key.
  return [key];
}

// proto.WebMessageInfo.Status values (Baileys). PENDING is our own local state, never a receipt.
const DELIVERY_STATUS_NAMES = { 0: 'error', 2: 'server_ack', 3: 'delivered', 4: 'read', 5: 'played' };
const RECEIPT_TIMESTAMP_STATUS = [
  ['playedTimestamp', 'played'], ['readTimestamp', 'read'], ['receiptTimestamp', 'delivered'],
];

/**
 * Delivery/read status of a message Hermes sent, as a queue event for the adapter to log.
 * `messages.update` carries `update.status` for 1:1 chats; `message-receipt.update` carries a
 * per-recipient `receipt` for groups. Returns null for anything that is not a status change of
 * one of our own sends (`isOwnSend(id)`), so human messages on the linked phone are never logged.
 */
export function deliveryStatusEvent({ key, update, receipt, isOwnSend }) {
  if (!key?.fromMe || !key.id || !isOwnSend(key.id)) return null;
  let status;
  let at;
  let recipientId = '';
  if (receipt) {
    const hit = RECEIPT_TIMESTAMP_STATUS.find(([field]) => receipt[field]);
    if (!hit) return null;
    [, status] = hit;
    at = Number(receipt[hit[0]]) || 0;
    recipientId = normalizeWhatsAppId(receipt.userJid || '');
  } else {
    status = DELIVERY_STATUS_NAMES[update?.status];
    if (!status) return null;
    at = Number(update.messageTimestamp) || 0;
  }
  const event = {
    event: 'delivery_status',
    messageId: key.id,
    chatId: normalizeWhatsAppId(key.remoteJid || ''),
    status,
    timestamp: at || Math.floor(Date.now() / 1000),
  };
  if (recipientId) event.recipientId = recipientId;
  const error = status === 'error' ? update?.messageStubParameters?.[0] : undefined;
  if (error) event.error = String(error);
  return event;
}

export function mediaPayloadForFile({ buffer, filePath, mediaType, caption, fileName }) {
  const ext = filePath.toLowerCase().split('.').pop();
  const type = mediaType || inferMediaType(ext);
  if (type === 'image' && ext === 'gif') {
    // Pure helper fallback: do not lie and label raw GIF bytes as mp4.
    // The live bridge tries ffmpeg conversion to WhatsApp gifPlayback video
    // before it falls back to this regular image payload.
    return { image: buffer, caption: caption || undefined, mimetype: MIME_MAP[ext] || 'image/gif' };
  }
  switch (type) {
    case 'image':
      return { image: buffer, caption: caption || undefined, mimetype: MIME_MAP[ext] || 'image/jpeg' };
    case 'video':
      return { video: buffer, caption: caption || undefined, mimetype: MIME_MAP[ext] || 'video/mp4' };
    case 'document':
      return {
        document: buffer,
        fileName: fileName || path.basename(filePath),
        caption: caption || undefined,
        mimetype: MIME_MAP[ext] || 'application/octet-stream',
      };
    default:
      return null;
  }
}

export function buildPollPayload({ question, options, selectableCount = 1 }) {
  const cleanQuestion = String(question || '').trim();
  const cleanOptions = (options || []).map(option => String(option || '').trim()).filter(Boolean);
  if (!cleanQuestion) throw new Error('question is required');
  if (cleanOptions.length < 2) throw new Error('at least two poll options are required');
  if (cleanOptions.length > 12) throw new Error('at most 12 poll options are supported');
  const count = Math.max(1, Math.min(Number(selectableCount) || 1, cleanOptions.length));
  return {
    poll: {
      name: cleanQuestion,
      values: cleanOptions,
      selectableCount: count,
      messageSecret: randomBytes(32),
    },
  };
}

export function pollCreationMessageFromPayload(payload) {
  const poll = payload?.poll;
  if (!poll) return null;
  const values = Array.isArray(poll.values) ? poll.values : [];
  const options = values.map(value => String(value || '').trim()).filter(Boolean);
  if (!poll.name || options.length < 2) return null;
  const selectableOptionsCount = Math.max(1, Math.min(Number(poll.selectableCount) || 1, options.length));
  const message = {};
  if (poll.messageSecret) {
    message.messageContextInfo = { messageSecret: poll.messageSecret };
  }
  message[selectableOptionsCount === 1 ? 'pollCreationMessageV3' : 'pollCreationMessage'] = {
    name: String(poll.name),
    options: options.map(optionName => ({ optionName })),
    selectableOptionsCount,
  };
  return message;
}

/**
 * Reconnect scheduling guard. startSocket() awaits network I/O before it
 * creates a socket or registers event handlers, so a bare
 * `setTimeout(startSocket, ...)` has two unrecoverable failure modes: a
 * rejection is unhandled (crashes the process on modern Node), and a hang
 * leaves the bridge permanently disconnected with nothing left to retry.
 * Every (re)connect must go through the scheduler this returns.
 */
export function createReconnectScheduler(startFn, {
  retryDelayMs = 5000,
  log = console.log,
  setTimeoutFn = setTimeout,
} = {}) {
  function scheduleReconnect(delayMs) {
    setTimeoutFn(() => {
      Promise.resolve()
        .then(startFn)
        .catch((err) => {
          log(`⚠️  Reconnect failed (${err?.message || err}). Retrying in ${Math.round(retryDelayMs / 1000)}s...`);
          scheduleReconnect(retryDelayMs);
        });
    }, delayMs);
  }
  return scheduleReconnect;
}

/** Compare two `[major, minor, patch]` WhatsApp Web versions numerically. */
export function compareWaVersions(a, b) {
  for (let i = 0; i < Math.max(a.length, b.length); i += 1) {
    const diff = (a[i] || 0) - (b[i] || 0);
    if (diff !== 0) return diff;
  }
  return 0;
}

// Pair-only closes a reconnect can fix: QR expired (408), network drop (428),
// restart after the scan (515), upstream briefly down (502, 503, 504). Any other
// close (405 refused build, 403, 411, 500 ...) repeats on every retry, so pairing
// must stop with the code instead of looping with no QR.
const PAIR_RETRYABLE_CLOSES = new Set([408, 428, 502, 503, 504, 515]);

/** Error text for a pair-only close no reconnect can fix, or null when a reconnect may. */
export function pairCloseFailure(reason, message = '') {
  if (PAIR_RETRYABLE_CLOSES.has(reason)) return null;
  const detail = `${reason ?? 'no status'} ${message || ''}`.replace(/\s+/g, ' ').trim();
  return `WhatsApp closed the connection before linking (${detail}). `
    + 'Run pairing again; if it repeats, run `hermes update` (WhatsApp may have refused this WhatsApp Web version).';
}

const WA_VERSION_KEY = 'whatsapp.web_version';
// The login encoder writes each part as uint32: a larger number wraps on the wire.
const WA_VERSION_PART_MAX = 2 ** 32 - 1;

/**
 * Local patch (NOT upstream): exponential backoff for WhatsApp 405 closes.
 *
 * On 2026-12-01 WhatsApp rejected the bridge connection with reason 405 for
 * ~12 hours. The fixed 3s retry produced ~5,915 close attempts that day and
 * may have prolonged the rejection. 405 closes now back off exponentially
 * (5s, 10s, 20s, … capped at 5 minutes, ±20% jitter) and the counter resets
 * on the next successful connect. Every other close reason keeps its legacy
 * delay: nextDelay() returns null for them and does not advance the counter.
 *
 * bridge.js itself now uses upstream v0.23.6 createCloseBackoff; this policy
 * stays exported for the gapfix regression tests.
 */
export function createBackoffPolicy({
  baseMs = 5000,
  factor = 2,
  capMs = 300000,
  jitterRatio = 0.2,
  randomFn = Math.random,
} = {}) {
  let attempt = 0;
  return {
    nextDelay(reason) {
      if (reason !== 405) return null;
      const exponential = Math.min(capMs, baseMs * factor ** attempt);
      attempt += 1;
      const jitter = 1 + (randomFn() * 2 - 1) * jitterRatio;
      return Math.round(exponential * jitter);
    },
    reset() {
      attempt = 0;
    },
    attempts() {
      return attempt;
    },
  };
}

/**
 * Local patch (NOT upstream): history-fetch anchor selection.
 *
 * `fetchMessageHistory` pages BACKWARD from an anchor message. Anchoring on
 * the OLDEST stored message (the original behavior) pulls history from
 * before the transcript starts. Anchoring on the NEWEST stored message
 * pulls the window immediately before it — which is how a gap left by a
 * bridge outage (messages the phone has but the transcript missed) gets
 * backfilled once one post-gap message has been recorded.
 */
export function parseHistoryFetchAnchor(value) {
  if (value === undefined || value === null) return 'oldest';
  if (typeof value !== 'string') return null;
  const normalized = value.trim().toLowerCase();
  if (normalized === '') return 'oldest';
  if (normalized === 'oldest' || normalized === 'newest') return normalized;
  return null;
}

export function selectHistoryAnchor(rows, mode) {
  if (!Array.isArray(rows)) return null;
  if (mode !== 'oldest' && mode !== 'newest') return null;
  const usable = (row) => Boolean(row?.id) && Number.isFinite(Number(row?.ts));
  if (mode === 'oldest') return rows.find(usable) || null;
  for (let i = rows.length - 1; i >= 0; i--) {
    if (usable(rows[i])) return rows[i];
  }
  return null;
}

/**
 * Local patch (NOT upstream): undici content-length crash guard.
 *
 * Baileys media downloads ride Node's undici fetch. When a CDN response body
 * is shorter than its content-length header, undici emits an unhandled
 * 'error' event on the body Readable (`TypeError: terminated`, cause
 * `UND_ERR_RES_CONTENT_LENGTH_MISMATCH`), which Node turns into a process
 * crash — observed 9 times in bridge.log, each time killing the bridge
 * mid-conversation. That one network class is transient and local to a
 * single media fetch, so the process guards tolerate it (log + keep
 * running); every other error still exits so the gateway respawn path
 * keeps working for genuinely fatal faults.
 */
export function isToleratedNetworkError(err) {
  let current = err;
  for (let depth = 0; depth <= 5 && current && typeof current === 'object'; depth++) {
    if (current.code === 'UND_ERR_RES_CONTENT_LENGTH_MISMATCH') return true;
    if (current.name === 'ResponseContentLengthMismatchError') return true;
    current = current.cause;
  }
  return false;
}

export function decideProcessGuardAction(err) {
  return isToleratedNetworkError(err) ? 'tolerate' : 'exit';
}

/**
 * The operator's WhatsApp Web version pin (config.yaml `whatsapp.web_version`, handed over as
 * WHATSAPP_WEB_VERSION): `[major, minor, revision]`, or null when unset. A malformed value throws
 * with the fix in its text: connecting with a guessed version would only loop on 405.
 */
export function parseWaVersionOverride(raw) {
  const text = String(raw ?? '').trim();
  if (!text) return null;
  if (!/^[0-9]+\.[0-9]+\.[0-9]+$/.test(text) || text.split('.').some(part => Number(part) > WA_VERSION_PART_MAX)) {
    throw new Error(`${WA_VERSION_KEY} must be three dot-separated numbers such as 2.3000.1023456789; `
      + `got "${text}". Fix it, or remove it to use automatic version resolution.`);
  }
  return text.split('.').map(Number);
}

/**
 * `{ version, source }` for the next connect: the pin when one is set (it skips the lookups, so it
 * keeps working while every version host is down), else the lookup's answer, else `fallback` (the
 * build bundled with Baileys, the one WhatsApp is most likely to refuse). `source` says which, and
 * whether a lookup answer is fresh or the last one seen while every source is failing.
 */
export function createVersionSelector({ override = null, fetchers = [], fallback = null, ...resolverOptions }) {
  let lookup = 'none';
  const resolve = createVersionResolver(fetchers, { ...resolverOptions, onResult: kind => { lookup = kind; } });
  return async function selectVersion() {
    if (override) return { version: override, source: `${WA_VERSION_KEY} in config.yaml` };
    const version = await resolve();
    if (version) {
      return { version, source: lookup === 'cached' ? 'last automatic lookup; version sources unreachable' : 'automatic lookup' };
    }
    return { version: fallback, source: 'Baileys built-in default; version sources unreachable' };
  };
}

/**
 * Reconnect delay after a close, plus whether to name the remedy. A 405 (WhatsApp refused the
 * WhatsApp Web build) repeats on every immediate retry, so consecutive 405s back off exponentially
 * up to `maxMs` instead of reconnecting every 3s forever; any other close or an open connection
 * resets the streak. A 405 is never a logout: the session stays on disk.
 */
export function createCloseBackoff({ baseMs = 3000, maxMs = 300000, hintAfter = 3 } = {}) {
  let refused = 0;
  return {
    onOpen() { refused = 0; },
    onClose(reason) {
      if (reason !== 405) {
        refused = 0;
        return { delayMs: reason === 515 ? 1000 : baseMs, refused, hint: false };
      }
      refused += 1;
      return { delayMs: Math.min(baseMs * 2 ** (refused - 1), maxMs), refused, hint: refused >= hintAfter };
    },
  };
}

/**
 * Version resolution guard. Asks every source at once and connects with the
 * newest build any of them reports.
 *
 * One source is not enough: fetchLatestBaileysVersion() reads a JSON file in
 * the Baileys GitHub repo that is only bumped when someone commits it, and it
 * answers `isLatest: true` whether or not WhatsApp still accepts that build.
 * When WhatsApp raises its minimum, every connect closes with 405 while that
 * fetch keeps "succeeding". fetchLatestWaWebVersion() reads web.whatsapp.com
 * itself, so taking the highest answer follows WhatsApp without a pin.
 *
 * Each fetch is bounded: they are plain fetches with no AbortSignal, and a
 * stalled one used to wedge the reconnect path (the scheduler above cannot
 * retry past an await that never settles). An answer with `isLatest: false`
 * is the build bundled in the library, which is what the fetchers return on
 * failure, so it is ignored. The newest version seen so far is cached and
 * reused when no source answers; before any success the resolver returns
 * null and callers fall back to the Baileys default.
 */
export function createVersionResolver(fetchVersionFns, {
  timeoutMs = 15000,
  log = console.log,
  onResult = () => {}, // 'fresh' | 'cached' | 'none': where this call's answer came from
} = {}) {
  const fetchers = Array.isArray(fetchVersionFns) ? fetchVersionFns : [fetchVersionFns];
  let cachedVersion = null;

  const bounded = async (fetchVersionFn) => {
    let timer = null;
    try {
      return await Promise.race([
        fetchVersionFn(),
        new Promise((_, reject) => {
          timer = setTimeout(() => reject(new Error('version fetch timed out')), timeoutMs);
        }),
      ]);
    } finally {
      if (timer) clearTimeout(timer);
    }
  };

  return async function resolveVersion() {
    const results = await Promise.allSettled(fetchers.map(bounded));
    const answers = [];
    const failures = [];
    for (const result of results) {
      if (result.status === 'rejected') {
        failures.push(result.reason?.message || String(result.reason));
      } else if (!Array.isArray(result.value?.version) || result.value.isLatest === false) {
        failures.push(result.value?.error?.message || 'stale or missing version');
      } else {
        answers.push(result.value.version);
      }
    }

    if (answers.length === 0) {
      log(`⚠️  WhatsApp Web version fetch failed (${failures.join('; ')}); using ${cachedVersion ? 'cached version' : 'library default'}.`);
      onResult(cachedVersion ? 'cached' : 'none');
      return cachedVersion;
    }

    const newest = answers.reduce((best, v) => (compareWaVersions(v, best) > 0 ? v : best));
    if (!cachedVersion || compareWaVersions(newest, cachedVersion) > 0) {
      if (answers.length > 1 && answers.some(v => compareWaVersions(v, newest) !== 0)) {
        log(`ℹ️  WhatsApp Web version sources disagree (${answers.map(v => v.join('.')).join(', ')}); using ${newest.join('.')}.`);
      }
      cachedVersion = newest;
    }
    onResult('fresh');
    return cachedVersion;
  };
}

/**
 * Local patch (NOT upstream): 8-digit pairing-code support.
 *
 * The bridge only ever paired by QR, which needs a second screen when the
 * owner pairs from the same phone. Baileys can request an 8-digit pairing
 * code instead (`sock.requestPairingCode(phone)`); the owner types it under
 * WhatsApp -> Linked devices -> "Link with phone number".
 *
 * The requester stops for good once a code is obtained: every request mints
 * a NEW code and voids the previous one, and repeated pairing attempts are
 * what WhatsApp rate limits (405). Failed attempts may retry on a later QR
 * event, capped at maxAttempts per process. It never fires for an
 * already-paired session (creds.me present), when disabled, or without a
 * plausible phone number. exhausted() means "will never produce a code" so
 * the caller can fall back to printing the QR.
 */
export function formatPairingCode(code) {
  const clean = String(code ?? '').replace(/[^A-Za-z0-9]/g, '').toUpperCase();
  if (clean.length !== 8) return null;
  return `${clean.slice(0, 4)}-${clean.slice(4)}`;
}

export function createPairingCodeRequester({
  enabled = false,
  phone = '',
  requestCode,
  maxAttempts = 3,
  onCode = () => {},
  onError = () => {},
} = {}) {
  const digits = String(phone || '').replace(/[^0-9]/g, '');
  const impossible = digits.length < 9 || digits.length > 15 || typeof requestCode !== 'function';
  let attempts = 0;
  let obtained = null;
  let inFlight = null;

  async function attempt() {
    attempts += 1;
    try {
      const raw = await requestCode(digits);
      const formatted = formatPairingCode(raw);
      if (!formatted) throw new Error('pairing code response had an unexpected shape');
      obtained = formatted;
      try { onCode(formatted); } catch {}
      return formatted;
    } catch (err) {
      try { onError(err, attempts); } catch {}
      return null;
    }
  }

  return {
    async maybeRequest(credsMe) {
      if (obtained) return obtained;
      if (inFlight) return inFlight;
      if (!enabled || credsMe) return null;
      if (impossible || attempts >= maxAttempts) return null;
      inFlight = attempt();
      try {
        return await inFlight;
      } finally {
        inFlight = null;
      }
    },
    code() {
      return obtained;
    },
    attempts() {
      return attempts;
    },
    exhausted() {
      return !obtained && (impossible || attempts >= maxAttempts);
    },
  };
}

/**
 * Check if a message is an explicit direct bot command.
 * Requires prefix (!, ., /) OR explicit mention @jarvis.
 * Prevents casual group chatter from accidentally triggering commands.
 */
export function isDirectBotCommand(text) {
  const raw = String(text || '').trim();
  if (/^[!./]\w+/i.test(raw)) return true;
  if (/^(?:@?jarvis)\b/i.test(raw)) return true;
  return false;
}

/**
 * Does this text address the bot by its DISPLAY HANDLE ("@jarvis") or name ("jarvis")?
 *
 * WHY NOT mentionedJid / the owner's LID
 * --------------------------------------
 * The bot is a LINKED DEVICE of the owner's own WhatsApp account, so its
 * `sock.user.id` / `sock.user.lid` ARE the owner's number and LID. Matching
 * those against `mentionedJid` therefore fires whenever a member tags PAHRI
 * ("@99179921686567 cuy") — the assistant answered conversations that were
 * addressed to the human. In a group the only reliable address to the assistant
 * is its display handle/name ("@jarvis" or "jarvis").
 *
 * @param {string} text message body
 * @returns {boolean}
 */
export function isBotHandleMentioned(text) {
  const t = String(text || '').trim();
  if (!t) return false;
  // Explicit tag @jarvis always wakes
  if (/@jarvis\b/i.test(t)) return true;
  // Starting with jarvis (direct address)
  if (/^jarvis\b/i.test(t)) return true;
  // Direct greeting/call
  if (/^(?:eh|halo|hai|oi|woi|cuy|bro|om|bang|min)\s+jarvis\b/i.test(t)) return true;
  // Trailing address: '..., jarvis' or '...jarvis?'
  if (/(?:,|\?)\s*jarvis\b/i.test(t)) return true;

  // Third-person talk ABOUT jarvis to others (e.g. 'kata si jarvis', 'si jarvis mah', 'jangan sebut jarvis')
  if (/\b(?:kata|si|tentang|ngomongin|nyebut|sebut|jangan sebut|namanya|botnya|sama|ke|dari|di|buat)\s+(?:si\s+)?jarvis\b/i.test(t)) {
    return false;
  }

  // Bare jarvis or word boundary mention
  return /(?:^|[^\w@])jarvis\b(?![@.])/i.test(t);
}

/**
 * Detect pure passive conversational closures in 1-on-1 DM away replies.
 * (e.g. "oke", "siap mas", "makasih yaa", "wkwk", emoji only)
 * These should NOT trigger auto-reply ping-pongs when owner is away.
 */
export function isPassiveConversationalClosure(text) {
  if (!text || typeof text !== 'string') return false;
  const clean = text.trim().toLowerCase();
  if (!clean || clean.length > 50) return false;
  // If there's an explicit question or action request, never drop
  if (clean.includes('?') || /\b(?:apa|kenapa|mengapa|bagaimana|gimana|kapan|dimana|dmana|siapa|tolong|minta|bantu|coba|bisa|bisakah|mau|pengen|titip)\b/i.test(clean)) {
    return false;
  }
  const rootWords = 'oke+|ok+|okee+|sip+|siap+|siapp+|yoi|iya+|iyee+|hooh|yo+|y+|mantap+|mantul|makasih+|makasi+|terima\\s*kasih|tengkyu|thanks+|thx+|ty|roger|noted|wkwk+|wk+|haha+|he?he+|gpp|gapapa|aman+|siip+|enya+|heug|muhun|atuh|acan|nuhun';
  const fillers = 'mas|bang|kak|cuy|bro|ri|pahr|pahri|om|gan|min|deh|ya|yaa|y|siap|makasih|makasi|banyak|mah|teh|geus';
  const pattern = new RegExp('^(?:' + rootWords + ')(?:\\s+(?:' + fillers + ')){0,3}[.!\\s~\\p{Emoji}\\p{Extended_Pictographic}]*$', 'iu');
  const emojiOnly = /^[\p{Emoji}\p{Extended_Pictographic}\s.!,]+$/u;
  return pattern.test(clean) || (clean.length <= 10 && emojiOnly.test(clean));
}

export function extractMediaCommand(text) {
  const raw = String(text || '').trim();
  const m = raw.match(/^(?:[!/.](play|lagu|music|video|ytmp4|vn|yhtml|ytplay)|@?jarvis\b\s*[!/.]?(play|lagu|music|video|ytmp4|vn|yhtml|ytplay))\s+(.+)$/i);
  if (!m) return null;
  const cmd = (m[1] || m[2]).toLowerCase();
  const query = m[3].trim();
  return { cmd, query };
}

export function extractYhtmlQuery(text) {
  const raw = String(text || '').trim();
  const m = raw.match(/^(?:[!/.](?:yhtml|ytplay|playvideo)|@?jarvis\b\s*[!/.]?(?:yhtml|ytplay|playvideo))\s+(.+)$/i);
  return m ? m[1].trim() : null;
}

export function isTombolCommand(text) {
  const raw = String(text || '').trim();
  return /^(?:[!/.](?:test\s*tombol|tombol|test\s*button|button)|@?jarvis\b\s*[!/.]?(?:test\s*tombol|tombol|test\s*button|button))\b/i.test(raw);
}

/**
 * Safe quoted-message builder.
 * Synthesizes a valid message payload when the original envelope is empty or
 * missing content (such as a view-once stub), preventing Baileys from throwing
 * "Cannot read properties of undefined (reading 'undefined')".
 */
export function buildSafeQuoted(msg) {
  if (!msg || typeof msg !== 'object') return null;
  const hasContent = msg.message && typeof msg.message === 'object' && Object.keys(msg.message).length > 0;
  return {
    ...msg,
    message: hasContent ? msg.message : { conversation: '📷 [Pesan sekali lihat]' },
  };
}

const pad = (value, width = 2) => String(value).padStart(width, '0');

/** `2026-09-28 13:18:46,062` in local time: the asctime shape every file in logs/ uses. */
export function formatLogStamp(date) {
  const day = `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
  const time = `${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`;
  return `${day} ${time},${pad(date.getMilliseconds(), 3)}`;
}

/**
 * libsignal (inside Baileys) logs whole session objects on open/close/remove, and
 * util.format prints their private, root and base keys. Keep the label only (#149860).
 */
function withoutSignalSessions(args) {
  return args.map(arg => (arg?.constructor?.name === 'SessionEntry' ? '<SessionEntry>' : arg));
}

/**
 * Stamp every console.log/info/warn/error line. The adapter captures stdout/stderr
 * verbatim into bridge.log, which otherwise cannot be sequenced (#97021).
 */
export function installConsoleStamps(target = console) {
  for (const method of ['log', 'info', 'warn', 'error']) {
    const original = target[method].bind(target);
    target[method] = (...args) => {
      const text = format(...withoutSignalSessions(args));
      original('%s', text ? `${formatLogStamp(new Date())} ${text}` : text);
    };
  }
}

/** Machine-read JSON event lines bypass the console stamp so line parsers see bare JSON. */
export function writeJsonLine(payload, stream = process.stdout) {
  stream.write(`${JSON.stringify(payload)}\n`);
}

