/**
 * Does a GPT-Live reply promise work only Hermes can do ("Sure, I'll check that.")?
 *
 * GPT-Live sometimes says its hand-off line and never opens the delegation, which leaves the call
 * silent. Its event stream has no structural turn signal to read that from: no `response.done`, no
 * function call, only transcript deltas and `session.delegation.created` (live-delegation guide).
 * So the reply's words are the signal, kept narrow: a short first-person promise to check / look
 * up / get something, or a "one moment"-style hold. An answer, an offer ("I can look that up") or
 * a question back ("Which city should I check?") is not a promise.
 */

/** The persona caps the hand-off line at twelve words; a reply much longer than that answered. */
const PROMISE_MAX_WORDS = 16

const LEAD = String.raw`^(?:\W*(?:sure|okay|ok|alright|all right|yes|yeah|yep|got it|great|right|of course)\b\W*)*`

const PROMISE_RE = new RegExp(
  [
    // "I'll check", "let me look that up", "I'm going to pull it up", "let's find out"
    String.raw`\b(?:i'?ll|i will|let me|let's|i'?m going to|i'?m gonna)\s+(?:just\s+|quickly\s+|go\s+(?:and\s+)?)?` +
      String.raw`(?:check|look|find|search|pull|grab|get|fetch|run|dig|take a look)\b`,
    // "Checking that now", "Sure, looking it up", "Pulling that up", "On it."
    LEAD + String.raw`(?:checking|on it(?!')|(?:looking|pulling) (?:it|that|this|them|those) up|looking (?:into|for)|searching|grabbing|fetching)\b`,
    // "One moment", "Give me a sec", "Hang on."
    String.raw`\b(?:one|just a|give me a)\s+(?:moment|sec|second|minute)\b`,
    LEAD + String.raw`(?:hang on|hold on)\b`
  ].join('|'),
  'i'
)

export function promisesWork(reply: string): boolean {
  const text = reply.replace(/\s+/g, ' ').trim().replace(/[’‘]/g, "'")

  if (!text || text.split(' ').length > PROMISE_MAX_WORDS) {
    return false
  }

  return PROMISE_RE.test(text)
}
