import { BROWSER_LOG_REDACTED } from '@/lib/browser-client-log-redaction'
import { maskExplainerSource } from '@/lib/code-explainer'

// An ```explainer fence opener: the info string's first word is `explainer`,
// any case, the way the embed registry reads the language. Container prefixes
// (indent, `>` quotes, list markers) are accepted, so a fence nested in a quote
// or a list is masked too: over-matching only hides more text.
const OPENER = /^[ \t>*+\-\d.)]*(`{3,}|~{3,})[ \t]*explainer(?![\w-])/i
const CLOSER = /^[ \t>]*(`{3,}|~{3,})[ \t]*$/

function isJson(body: string): boolean {
  try {
    JSON.parse(body)

    return true
  } catch {
    return false
  }
}

// A complete fence whose body is JSON shows the same masked source the rail
// does; malformed or unterminated bodies (a stream prefix, a cut message)
// hide the body entirely, because the plain masker misses a labeled value
// whose JSON never closed.
function maskedBody(lines: string[]): string[] {
  const body = lines.join('\n')

  return isJson(body) ? maskExplainerSource(body).split('\n') : [BROWSER_LOG_REDACTED]
}

/** The plain-text fallback's copy of `text`: every ```explainer fence body
 *  masked (complete JSON) or redacted (anything else), the rest untouched.
 *  One line scan; text never mentioning `explainer` is returned as is. */
export function maskExplainerFencesInText(text: string): string {
  if (!/explainer/i.test(text)) {
    return text
  }

  const lines = text.split('\n')
  const out: string[] = []
  let i = 0

  while (i < lines.length) {
    const opener = OPENER.exec(lines[i])
    out.push(lines[i])
    i += 1

    if (!opener) {
      continue
    }

    const fence = opener[1]
    let end = i

    while (end < lines.length) {
      const closer = CLOSER.exec(lines[end])

      if (closer && closer[1][0] === fence[0] && closer[1].length >= fence.length) {
        break
      }

      end += 1
    }

    const body = lines.slice(i, end)

    if (end >= lines.length) {
      // Unterminated: the rest of the text is fence body. Fail closed.
      out.push(BROWSER_LOG_REDACTED)

      break
    }

    out.push(...maskedBody(body), lines[end])
    i = end + 1
  }

  return out.join('\n')
}
