/** JSON number precision guard shared by tool-result hydration and display. */

// Strings match whole so digits inside them are skipped; only scan text JSON.parse accepted.
const JSON_STRING_OR_NUMBER_RE = /"(?:[^"\\]|\\.)*"|(-?\d+(?:\.\d+)?)(?:[eE][+-]?\d+)?/g

/** JSON.parse rounds integers past 2^53 (64-bit chat/user ids), overflows huge numbers to
 *  Infinity and underflows tiny nonzero ones (1e-400) to 0, so re-indenting such text would
 *  show a different value. */
export function hasLossyJsonNumber(json: string): boolean {
  for (const [token, mantissa] of json.matchAll(JSON_STRING_OR_NUMBER_RE)) {
    if (mantissa === undefined) {
      continue
    }

    const value = Number(token)

    if (
      !Number.isFinite(value) ||
      (Number.isInteger(value) && !Number.isSafeInteger(value)) ||
      (value === 0 && /[1-9]/.test(mantissa))
    ) {
      return true
    }
  }

  return false
}
