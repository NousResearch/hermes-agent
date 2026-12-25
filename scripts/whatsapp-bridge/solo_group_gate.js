/**
 * Pure classifier for the WhatsApp bridge's "solo group" self-chat mode.
 *
 * In self-chat mode the bridge normally answers only the owner's chat
 * with themselves. That breaks down when the same WhatsApp number also
 * hosts another assistant or automation that surfaces in the self-chat:
 * every message meant for the other assistant also reaches Hermes, and
 * Hermes answers it too.
 *
 * Opting into the group allowlist in self-chat mode
 * (WHATSAPP_GROUP_POLICY=allowlist) therefore re-pins Hermes to the
 * listed groups instead: the owner creates a group containing only
 * themselves, and only their own messages in that group reach the
 * agent. Self-chat DMs are ignored, so the self-chat goes back to
 * being neutral, and no second phone number is needed.
 *
 * Lives next to `owner_message_gate.js` so the decision can be
 * unit-tested without spinning up Baileys or the Express server.
 *
 * Caller responsibilities:
 *   - Only invoke for fromMe messages. Messages from other people in
 *     self-chat mode are rejected by the existing non-self guard, so a
 *     solo group that later gains participants still only ever
 *     forwards the owner's own messages.
 *   - On a drop, log the rejection through the bridge debug events.
 *
 * Returned actions:
 *   - 'pass'       : solo-group mode is not active (or not a fromMe
 *                    message); fall through to the existing bot /
 *                    self-chat handling unchanged
 *   - 'forward'    : fromMe in an allowlisted group — forward as a
 *                    normal group message. Deliberately NOT fromOwner:
 *                    that flag prefixes the text with "[owner reply] "
 *                    in the Python adapter, which would break slash
 *                    commands, approvals and clarify replies. In the
 *                    solo group the owner is simply the sender, exactly
 *                    as in the self-chat DM this replaces.
 *   - 'drop_group' : fromMe in a group that is not allowlisted, or a
 *                    wildcard group allowlist (see below)
 *   - 'drop_dm'    : fromMe DM (self-chat included) while solo-group
 *                    mode is active
 *
 * A wildcard (`*`) group allowlist never forwards: in bot mode `*`
 * admits every group while senders stay gated, but here it would make
 * every group the owner writes in trigger the agent. Fail closed.
 */

export function classifySoloGroupGate({
  fromMe,
  mode,
  groupPolicy,
  isGroup,
  chatId,
  groupAllowlistMatches,
  groupAllowlistHasWildcard,
}) {
  const normalizedMode = String(mode || '').trim().toLowerCase();
  const normalizedPolicy = String(groupPolicy || '').trim().toLowerCase();
  if (!fromMe || normalizedMode !== 'self-chat' || normalizedPolicy !== 'allowlist') {
    return { action: 'pass' };
  }
  if (!isGroup || !String(chatId || '').endsWith('@g.us')) {
    return { action: 'drop_dm' };
  }
  if (groupAllowlistHasWildcard) {
    return { action: 'drop_group' };
  }
  if (typeof groupAllowlistMatches === 'function' && groupAllowlistMatches(chatId)) {
    return { action: 'forward' };
  }
  return { action: 'drop_group' };
}
