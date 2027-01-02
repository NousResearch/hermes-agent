export type FormatJsonResult = { ok: true; text: string } | { ok: false; error: string }

export function tryFormatJson(raw: string): FormatJsonResult {
  const text = raw.trim()

  if (!text) {
    return { ok: true, text: raw }
  }

  try {
    // Validate with the native parser, but never print its rounded numeric values.
    JSON.parse(text)

    let output = ''
    let depth = 0
    let previous = ''

    // Consume strings (including escapes) whole so punctuation inside them stays untouched.
    for (const [token] of text.matchAll(/"(?:\\.|[^"\\])*"|[\w.+-]+|\S/g)) {
      const closing = token === '}' || token === ']'
      const opened = previous === '{' || previous === '['

      if (closing) {
        depth -= 1
      }

      if (previous === ':') {
        output += ' '
      } else if (previous === ',' || opened !== closing) {
        // Break after an opener or before a closer, except inside empty {} and [].
        // Bound whitespace growth for deeply nested documents.
        output += `\n${'  '.repeat(Math.min(depth, 64))}`
      }

      output += token
      if (token === '{' || token === '[') {
        depth += 1
      }
      previous = token
    }

    return { ok: true, text: output }
  } catch (err) {
    return { ok: false, error: err instanceof Error ? err.message : String(err) }
  }
}
