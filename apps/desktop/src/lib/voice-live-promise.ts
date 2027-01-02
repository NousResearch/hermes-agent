/**
 * Does a GPT-Live reply promise work only Hermes can do ("Sure, I'll check that.")?
 *
 * GPT-Live sometimes says its hand-off line and never opens the delegation, which leaves the call
 * silent. Its event stream has no structural turn signal to read that from: no `response.done`, no
 * function call, only transcript deltas and `session.delegation.created` (live-delegation guide).
 * So the reply's words are the signal, kept narrow: a short first-person promise to check / look
 * up / get something, or a "one moment"-style hold. An answer, an offer ("I can look that up") or
 * a question back ("Which city should I check?") is not a promise. Other languages have only the fixed
 * sentences of voice-fixed-phrases.ts.
 */

import { promisesWorkElsewhere } from './voice-fixed-phrases'

/** The persona caps the hand-off line at twelve words; a reply much longer than that answered. */
const PROMISE_MAX_WORDS = 16

/** "Sure, " / "Okay. " openers; no leading quote, so a quoted word ("'Checking' is…") is not one. */
const LEAD = String.raw`^(?:(?:sure|okay|ok|alright|all right|yes|yeah|yep|got it|great|right|of course)\b[\s,.!-]*)*`

/** Looking something up or doing the asked-for work with a tool (save, send, schedule, book…):
 *  what only Hermes can do. Not "switch to Spanish", "remember that" or "make it simpler", which
 *  the voice does itself. */
const WORK = String.raw`(?:check|look|find|search|pull|grab|fetch|dig|take a look|compare|add|save|send|schedule|book|write|draft|create|set up|run(?! (?:you|through)\b)|get(?! (?:this|that|it) (?:straight|right)\b))`

const PROMISE_RE = new RegExp(
  [
    // "I'll check", "let me look that up", "I'm going to pull it up", "Sure, I'll compare Lisbon and Rome"
    String.raw`\b(?:i'?ll|i will|let me|let's|i'?m going to|i'?m gonna)\s+(?:just\s+|quickly\s+|go\s+(?:and\s+)?)?` +
      WORK +
      String.raw`\b`,
    // "Checking that now", "Okay, checking Rome", "Sure, looking it up", "On it."
    LEAD +
      String.raw`(?:(?:checking|comparing)(?=\s+(?!is\b|means\b|was\b|in\b)\w|\W*$)|on it(?!')|(?:looking|pulling) (?:it|that|this|them|those) up|looking (?:into|for)|searching|grabbing|fetching)\b`,
    // "One moment.", "Give me a sec", "Hang on."
    LEAD + String.raw`(?:one|just a|give me a)\s+(?:moment|sec|second|minute)\b(?!\s+(?:is|means|was|ago)\b)`,
    LEAD + String.raw`(?:hang on|hold on)\b(?! to\b)`
  ].join('|'),
  'i'
)

/** A question back ("One second, did you mean Portland?") asks the user, and a promise followed by
 *  its own answer ("Let me check: seven times eight is fifty-six.") kept it: neither waits on Hermes. */
const NOT_WAITING_RE = /\?|:\s*\S/

export function promisesWork(reply: string): boolean {
  const text = reply.replace(/\s+/g, ' ').trim().replace(/[’‘]/g, "'")

  if (!text || text.split(' ').length > PROMISE_MAX_WORDS || NOT_WAITING_RE.test(text)) {
    return false
  }

  return PROMISE_RE.test(text) || promisesWorkElsewhere(text)
}
