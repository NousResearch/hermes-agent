// Speech-to-text writes captions for noise: a door, a cough or a key press comes back as "Subs by
// www.zeoranger.co.uk" or "Please Like, Comment & Subscribe" (#165406). No list covers what a model
// learned from video captions, but the microphone knows how long it heard anything at all, and
// nobody says a sentence in the time a door takes to close.

/** Meter level that counts as sound. Well under the level that starts a turn (0.075), so a soft
 *  voice counts in full, and above what a quiet room reads. */
export const SOUND_LEVEL = 0.035
/** Pauses up to this long inside speech count as sound too. */
export const SOUND_GAP_MS = 300

/** Characters per second no one speaks at: fast English is about 25. */
const FASTEST_SPEECH = 35
/** Short answers ("yes", "stop") are never judged: there is too little text to measure. */
const SHORTEST_JUDGED = 10

/** The words as they would have to be said: "www.example.com" is much longer aloud than written. */
const saidAloud = (text: string) =>
  text.replace(/\bwww\./gi, 'dub dub dub dot ').replace(/(\p{L})\.(\p{L})/gu, '$1 dot $2')

/** True when `transcript` holds more words than `soundMs` of sound can carry. Unknown sound
 *  (undefined: the meter failed) judges nothing. */
export function saysMoreThanWasHeard(transcript: string, soundMs: number | undefined): boolean {
  const text = transcript.trim()

  if (soundMs === undefined || text.length < SHORTEST_JUDGED) {
    return false
  }

  return (saidAloud(text).length / FASTEST_SPEECH) * 1_000 > soundMs
}
