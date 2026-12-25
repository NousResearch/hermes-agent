import {
  matchesAllowedSender,
  matchesExplicitAllowedSender,
  matchesInboundWhatsAppGroup,
} from './allowlist.js';

// Keep the bridge's existing Baileys JID/device-suffix normalization.
export function isSelfChatTarget(chatId, accountId, accountLid) {
  const myNumber = String(accountId || '').replace(/:.*@/, '@').replace(/@.*/, '');
  const myLid = String(accountLid || '').replace(/:.*@/, '@').replace(/@.*/, '');
  const chatNumber = String(chatId || '').replace(/@.*/, '');

  return Boolean(
    (myNumber && chatNumber === myNumber)
    || (myLid && chatNumber === myLid)
  );
}

// This is the production decision path for messages not sent by the account
// owner. Keep existing bot-mode DM and group policy behavior unchanged.
export function classifyNonOwnerInboundMessage({
  mode,
  isGroup,
  chatId,
  senderId,
  senderAltId,
  dmPolicy,
  groupPolicy,
  allowedUsers,
  groupAllowedUsers,
  sessionDir,
}) {
  if (mode === 'self-chat') {
    return {
      allowed: false,
      reason: 'self_chat_mode_rejects_non_self',
    };
  }

  let allowed;

  if (mode === 'self-chat-allowlist') {
    // Hybrid mode always requires an explicitly named DM contact.
    // Group policy and pairing must never grant access here.
    allowed = !isGroup && matchesExplicitAllowedSender(
      senderId,
      senderAltId,
      allowedUsers,
      sessionDir,
    );
  } else if (isGroup) {
    allowed = matchesInboundWhatsAppGroup({
      chatId,
      groupPolicy,
      groupAllowedUsers,
      sessionDir,
    });
  } else {
    // Preserve the existing bot-mode pairing behavior.
    allowed = dmPolicy === 'pairing'
      || matchesAllowedSender(senderId, senderAltId, allowedUsers, sessionDir);
  }

  return {
    allowed: Boolean(allowed),
    reason: isGroup ? 'group_policy_rejected' : 'allowlist_mismatch',
  };
}
