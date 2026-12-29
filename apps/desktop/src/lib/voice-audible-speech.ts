// What the speaker actually played, and when — the voice echo guard's only
// evidence that a transcript could be Hermes hearing itself. The playback
// layer opens a span once audio for a piece of text really starts (play()
// resolved, PCM scheduled) and closes it when that audio ends or is cut.
// Text that was queued, still synthesizing, or whose playback failed never
// gets a span, so it can never suppress what the user said.

interface AudibleSpan {
  endedAt: null | number
  startedAt: number
  text: string
}

/** Spans this old cannot sit in any echo window; drop them. */
const RETAIN_MS = 60_000

const spans: AudibleSpan[] = []

/** `text` started playing now. Returns the closer for when its audio ends. */
export function markSpeechAudible(text: string): () => void {
  const now = Date.now()

  while (spans.length && spans[0].endedAt !== null && now - spans[0].endedAt > RETAIN_MS) {
    spans.shift()
  }

  const span: AudibleSpan = { endedAt: null, startedAt: now, text }
  spans.push(span)

  return () => {
    span.endedAt ??= Date.now()
  }
}

/** Every open span's audio was cut (barge-in, Stop, a newer playback). */
export function endAudibleSpeech() {
  const now = Date.now()

  for (const span of spans) {
    span.endedAt ??= now
  }
}

/** Text whose audio was playing at any moment in [from, to]; '' when none. */
export function audibleSpeechBetween(from: number, to: number): string {
  return spans
    .filter(span => span.startedAt <= to && (span.endedAt ?? Number.POSITIVE_INFINITY) >= from)
    .map(span => span.text)
    .join(' ')
}
