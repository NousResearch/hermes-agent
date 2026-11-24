/**
 * Pure classifier for the WhatsApp bridge's bot-mode dispatch loop.
 *
 * Centralises the "should this fromMe message be forwarded as fromOwner?"
 * decision so the gate can be unit-tested without spinning up Baileys or
 * the Express server.
 *
 * Lives next to `outbound_ids.js` rather than inline in `bridge.js`
 * because the previous implementation accidentally bypassed the
 * customer-side allowlist when forwarding owner-typed messages — see
 * the regression test in `owner_message_gate.test.mjs`.
 *
 * Caller responsibilities:
 *   - Only invoke in bot mode. Self-chat mode has its own self-chat
 *     pinning logic and must not delegate here.
 *   - Pre-filter group / status JIDs (the gate doesn't know about them).
 *   - On `drop_allowlist`, log the rejection so operators can audit
 *     accidental allowlist mismatches.
 *
 * Returned actions:
 *   - 'pass'           : non-fromMe, fall through to existing handling
 *   - 'drop_echo'      : fromMe and matches a recently-sent /send id
 *   - 'drop_disabled'  : fromMe but operator hasn't opted into forwarding
 *   - 'drop_allowlist' : fromMe and the *customer chatId* isn't on the
 *                        allowlist (owner-typed reply to a stranger)
 *   - 'forward_owner'  : fromMe, owner-typed, allowlisted — forward with
 *                        fromOwner: true
 */

export function classifyOwnerMessageGate({
  fromMe,
  fromOwnerEnabled,
  recentlySent,
  allowlistMatches,
  messageId,
  chatId,
}) {
  if (!fromMe) {
    return { action: 'pass' };
  }
  if (recentlySent && recentlySent.has(messageId)) {
    return { action: 'drop_echo' };
  }
  if (!fromOwnerEnabled) {
    return { action: 'drop_disabled' };
  }
  // Allowlist gate: check the *customer* chatId, not the sender. The
  // sender is the owner's own number/LID and won't be on the allowlist
  // by construction. Without this check, any contact the owner happens
  // to reply to leaks into Hermes and triggers implicit handover in the
  // gateway-policy plugin.
  if (typeof allowlistMatches === 'function' && !allowlistMatches(chatId)) {
    return { action: 'drop_allowlist' };
  }
  return { action: 'forward_owner' };
}

/**
 * Summon classifier for owner self-chat forwarding.
 *
 * The self-chat pin (WHATSAPP_FORWARD_OWNER_SELF_CHAT_ONLY) decides WHERE
 * an owner message may be forwarded from; this decides WHETHER a given
 * self-chat message is actually addressed to the bot. WhatsApp presents
 * the owner's outgoing messages in AI chats (e.g. the Muse/Iris chat)
 * to linked devices as self-chat messages, so without this gate every
 * plain self-chat text — including messages meant for another AI — is
 * forwarded and answered by the bot.
 *
 * A message counts as a summon when it is:
 *   - a direct bot command (isDirectBotCommand: !/./ prefix or a
 *     leading "jarvis"/"@jarvis"),
 *   - a reply to one of the bot's own messages, or
 *   - a tap on one of the bot's interactive buttons.
 *
 * Returned actions:
 *   - 'forward_owner'  : explicit summon — forward with fromOwner: true
 *   - 'drop_no_summon' : plain self-chat text — do not forward
 */
export function classifyOwnerSelfChatSummon({ isCommand, replyToBot, isButtonTap }) {
  if (isCommand || replyToBot || isButtonTap) {
    return { action: 'forward_owner' };
  }
  return { action: 'drop_no_summon' };
}
