/**
 * Outbound DM policy for the WhatsApp bridge: which chats may receive an AI message.
 *
 * A personal chat is a one-to-one conversation, in either identity namespace WhatsApp
 * uses (`@lid` or `@s.whatsapp.net`); a group is `@g.us`. The policy is OFF by default, so
 * an unconfigured bridge sends exactly what it sent before; it turns on with
 * `WHATSAPP_DM_OUTBOUND_POLICY=deny`.
 *
 * Inputs (the same names the Python adapter reads, so the gateway-side gate and this
 * gate can never disagree about the same chat):
 *   WHATSAPP_DM_OUTBOUND_POLICY      "deny" refuses personal chats; "allow"/unset allows.
 *   WHATSAPP_DM_OUTBOUND_EXCEPTIONS  comma-separated chat ids or bare identities that
 *                                     stay writable.
 *   WHATSAPP_POLICY_FILE              a policy file with `dm_outbound_policy=` and
 *                                     `dm_outbound_exceptions=` lines.
 *
 * The refusal is reported as HTTP 403 with `permanent: true`, so the gateway's delivery
 * ledger settles the obligation instead of redelivering a reply this bridge will refuse
 * again.
 */
import { readFileSync } from 'fs';

export const PERSONAL_CHAT_SUFFIXES = ['@lid', '@s.whatsapp.net'];

export const DM_OUTBOUND_REFUSAL = 'outbound WhatsApp messages to personal chats are denied '
  + 'by policy (WHATSAPP_DM_OUTBOUND_POLICY=deny)';

function policyValues(raw) {
  return String(raw || '')
    .split(',')
    .map((item) => item.trim().toLowerCase())
    .filter(Boolean);
}

/** `key=value` pairs from the policy file (best effort: no file on this host means no policy). */
export function readPolicyFile(policyPath, readFile = readFileSync) {
  const values = {};
  if (!policyPath) return values;
  let text = '';
  try {
    text = readFile(policyPath, 'utf8');
  } catch {
    return values;
  }
  for (const line of String(text).split('\n')) {
    const idx = line.indexOf('=');
    if (idx === -1) continue;
    values[line.slice(0, idx).trim().toLowerCase()] = line.slice(idx + 1).trim();
  }
  return values;
}

/**
 * The policy in force: `{ mode: 'deny' | 'allow', exceptions: Set<string> }`.
 * The env var wins over the policy file's `dm_outbound_policy=`; both exception lists
 * are unioned, so a chat named by either stays writable.
 */
export function readDmOutboundPolicy(env = process.env, readFile = readFileSync) {
  const fileValues = readPolicyFile(env.WHATSAPP_POLICY_FILE, readFile);
  const mode = String(env.WHATSAPP_DM_OUTBOUND_POLICY || fileValues.dm_outbound_policy || '')
    .trim()
    .toLowerCase();
  const exceptions = new Set([
    ...policyValues(env.WHATSAPP_DM_OUTBOUND_EXCEPTIONS),
    ...policyValues(fileValues.dm_outbound_exceptions),
  ]);
  return { mode: mode === 'deny' ? 'deny' : 'allow', exceptions };
}

/** True for a one-to-one chat; a group (`@g.us`) or any other target is not one. */
export function isPersonalChat(chatId) {
  const chat = String(chatId || '').trim().toLowerCase();
  return PERSONAL_CHAT_SUFFIXES.some((suffix) => chat.endsWith(suffix));
}

/**
 * Whether the chat is on the exceptions list. An exception matches the full chat id
 * (`123456789@lid`) and the bare identity (`123456789`), in either namespace: the same
 * person reaches the agent as a LID and as a phone JID.
 */
export function isDmOutboundException(chatId, exceptions) {
  const chat = String(chatId || '').trim().toLowerCase();
  if (!chat || !exceptions || !exceptions.size) return false;
  const identity = chat.split('@', 1)[0];
  for (const value of exceptions) {
    if (value === chat) return true;
    if (value.split('@', 1)[0] === identity) return true;
  }
  return false;
}

/** The refusal reason for this chat, or null when the send is allowed. */
export function dmOutboundRefusal(chatId, policy) {
  if (!policy || policy.mode !== 'deny') return null;
  if (!isPersonalChat(chatId)) return null;
  if (isDmOutboundException(chatId, policy.exceptions)) return null;
  return DM_OUTBOUND_REFUSAL;
}
