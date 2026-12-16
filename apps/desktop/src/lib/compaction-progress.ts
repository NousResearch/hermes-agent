/** A compaction status line, split into the part a progress bar can use.
 *
 * The backend narrates a streaming summary as
 * `🗜️ Compression Context — summarizing… 38.42% (3,048/8,000 tok)`: the percent is
 * the summary text streamed against the output size the summarizer's prompt
 * asked for, so it is a real fraction of the one call compression makes — not a
 * promise about wall-clock. Every other compaction line (phase start, the 60s
 * heartbeat, the done edge) carries no number, and an unknown percent must stay
 * unknown rather than render as a bar stuck at zero.
 */
export interface CompactionProgressText {
  /** The line without its percent/byte suffix — what the row shows beside the bar. */
  label: string
  percent: number
}

const PERCENT = /^(.*?)\s*(\d{1,3}(?:[.,]\d{1,2})?)%(?:\s*\([^)]*\))?\s*$/

export function parseCompactionProgress(text: null | string | undefined): CompactionProgressText | null {
  const value = (text ?? '').trim()

  if (!value.includes('%')) {
    return null
  }

  const match = PERCENT.exec(value)

  if (!match) {
    return null
  }

  const percent = Number(match[2].replace(',', '.'))

  // A number outside 0-100 is not a fraction of anything (a stray "138%" is a
  // mangled line, not a bar to draw).
  if (!Number.isFinite(percent) || percent > 100) {
    return null
  }

  return {
    label: match[1].trim(),
    percent: Math.max(0, percent)
  }
}
