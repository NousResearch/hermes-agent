/**
 * Pure helpers for the read-only GET /newsletter/metadata route.
 *
 * A WhatsApp Channel (Baileys: "newsletter") is shared as an invite link
 * (https://whatsapp.com/channel/<code>), but messages go to its JID
 * (<digits>@newsletter). The invite code is not the JID and cannot be
 * converted locally; only an authenticated metadata lookup resolves it, and
 * the same lookup tells whether the connected account may post (its viewer
 * role). Kept out of bridge.js so it can be unit-tested without a socket.
 *
 * The route never follows, mutes or subscribes: lookups have no side effects
 * on the account.
 */

const INVITE_URL = /^https?:\/\/(?:www\.)?whatsapp\.com\/channel\/([A-Za-z0-9]+)\/?(?:[?#].*)?$/;
const INVITE_CODE = /^[A-Za-z0-9]{10,64}$/;
const NEWSLETTER_JID = /^\d{5,40}@newsletter$/;

/** Roles that can publish to a channel. */
const PUBLISHER_ROLES = new Set(['OWNER', 'ADMIN']);

/**
 * Validate the query of GET /newsletter/metadata.
 * Accepts exactly one of `invite` (code or channel URL) or `jid`.
 * Returns { type: 'invite' | 'jid', key } or { error }.
 */
export function parseNewsletterLookup(query = {}) {
  const invite = typeof query.invite === 'string' ? query.invite.trim() : '';
  const jid = typeof query.jid === 'string' ? query.jid.trim() : '';
  if (invite && jid) {
    return { error: 'Pass either invite or jid, not both' };
  }
  if (jid) {
    return NEWSLETTER_JID.test(jid)
      ? { type: 'jid', key: jid }
      : { error: 'jid must look like <digits>@newsletter' };
  }
  if (invite) {
    const fromUrl = invite.match(INVITE_URL);
    const code = fromUrl ? fromUrl[1] : invite;
    return INVITE_CODE.test(code)
      ? { type: 'invite', key: code }
      : { error: 'invite must be a channel invite code or https://whatsapp.com/channel/<code> URL' };
  }
  return { error: 'invite or jid is required' };
}

function text(value) {
  if (typeof value === 'string') return value;
  if (value && typeof value.text === 'string') return value.text;
  return null;
}

function int(value) {
  const n = typeof value === 'number' ? value : parseInt(value, 10);
  return Number.isFinite(n) ? n : null;
}

/**
 * Reduce a Baileys newsletterMetadata() result to the fields a caller needs.
 * Baileys 7 returns the raw WMex object (thread_metadata / viewer_metadata)
 * from this call, while its typed shape is flat; both are handled. `role` is
 * the connected account's role in the channel, uppercased, or null when the
 * server did not report one. `canPublish` is true only for OWNER / ADMIN.
 */
export function summarizeNewsletterMetadata(raw) {
  if (!raw || typeof raw !== 'object' || typeof raw.id !== 'string') {
    return null;
  }
  const thread = raw.thread_metadata && typeof raw.thread_metadata === 'object'
    ? raw.thread_metadata
    : {};
  const viewer = raw.viewer_metadata && typeof raw.viewer_metadata === 'object'
    ? raw.viewer_metadata
    : {};
  const role = typeof viewer.role === 'string' && viewer.role.trim()
    ? viewer.role.trim().toUpperCase()
    : null;
  return {
    id: raw.id,
    name: text(thread.name) ?? text(raw.name),
    invite: thread.invite ?? raw.invite ?? null,
    verification: thread.verification ?? raw.verification ?? null,
    subscribers: int(thread.subscribers_count ?? raw.subscribers),
    state: (raw.state && typeof raw.state === 'object' ? raw.state.type : raw.state) ?? null,
    role,
    canPublish: role !== null && PUBLISHER_ROLES.has(role),
  };
}

/**
 * WhatsApp omits viewer_metadata from invite lookups (observed 2026-11 with
 * Baileys 7.0.0-rc13): an invite resolves the channel but `role` comes back
 * null. A second lookup by the resolved JID carries the role. Merge it in,
 * only when both lookups name the same channel.
 */
export function withViewerRole(summary, byJid) {
  if (!summary || summary.role !== null) return summary;
  if (!byJid || byJid.id !== summary.id) return summary;
  return { ...summary, role: byJid.role, canPublish: byJid.canPublish };
}
