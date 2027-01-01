// Adapted from condensed-milk-pi's command dispatcher: split compounds first,
// strip pipe tails (`| head`, `| tail`, ...), then clean redirects/env prefixes
// before deciding which segment is meaningful. This is display-only; the full
// command remains available through Copy / detail.
const SILENT_HEADS = new Set(['cd', 'pushd', 'popd', 'export', 'set', 'unset', 'source', '.', 'true', 'false', ':'])
const PIPE_TAIL_HEADS = new Set(['head', 'tail', 'wc', 'sort', 'uniq'])

const basename = (head: string): string => head.split('/').pop() || head

interface HeredocSpec {
  delimiter: string
  stripTabs: boolean
}

// End of an unquoted heredoc delimiter word, plus the characters bash refuses to
// let a delimiter start with (`<<;`, `<<|`, `<<()`, ... are not heredocs).
const DELIMITER_STOP = ' \t\r\n;&|<>()'

interface HeredocDelimiter {
  delimiter: string
  quoted: boolean
  end: number
}

// `\` + newline (LF or CRLF) joins two lines into one logical line.
const isLineContinuation = (input: string, index: number): boolean =>
  input[index] === '\\' &&
  (input[index + 1] === '\n' || (input[index + 1] === '\r' && input[index + 2] === '\n'))

const continuationLength = (input: string, index: number): number => (input[index + 1] === '\r' ? 3 : 2)

// Read one quoted run of a delimiter (`'EOF'`, `"EOF"`), stripping its quotes.
function readQuotedDelimiter(input: string, start: number): HeredocDelimiter | null {
  const closing = input[start]!
  let delimiter = ''
  let cursor = start + 1

  while (cursor < input.length && input[cursor] !== closing) {
    const ch = input[cursor]!

    // Inside double quotes `\` + newline is a continuation, not a delimiter char.
    if (closing === '"' && ch === '\\' && isLineContinuation(input, cursor)) {
      cursor += continuationLength(input, cursor)

      continue
    }

    if (ch === '\r' || ch === '\n') {
      return null
    }

    // Backslash only escapes `$`, backtick, `"` and `\` inside double quotes.
    const escaped = closing === '"' && ch === '\\' && /[$`"\\]/.test(input[cursor + 1] ?? '')

    delimiter += escaped ? input[cursor + 1]! : ch
    cursor += escaped ? 2 : 1
  }

  if (cursor >= input.length) {
    return null
  }

  return { delimiter, quoted: true, end: cursor + 1 }
}

// Read a whole delimiter word, dropping the quoting bash also drops: `'EOF'`,
// `"EOF"`, `E'O'F`, `\EOF` and `$'EOF'` all terminate on `EOF`.
function readHeredocDelimiter(input: string, from: number): HeredocDelimiter | null {
  let delimiter = ''
  let quoted = false
  let cursor = from

  while (cursor < input.length && !DELIMITER_STOP.includes(input[cursor]!)) {
    const ch = input[cursor]!

    if (ch === '"' || ch === "'") {
      const run = readQuotedDelimiter(input, cursor)

      if (!run) {
        return null
      }

      delimiter += run.delimiter
      quoted = true
      cursor = run.end
    } else if (ch === '$') {
      // `$'EOF'` / `$"EOF"` quote the delimiter; `$VAR` is not statically known.
      if (input[cursor + 1] !== "'" && input[cursor + 1] !== '"') {
        return null
      }

      cursor += 1
    } else if (ch === '\\') {
      // A backslash-newline join can sit before, inside or right after a delimiter.
      if (isLineContinuation(input, cursor)) {
        cursor += continuationLength(input, cursor)

        continue
      }

      const escaped = input[cursor + 1]

      if (!escaped || escaped === '\r' || escaped === '\n') {
        return null
      }

      delimiter += escaped
      quoted = true
      cursor += 2
    } else {
      delimiter += ch
      cursor += 1
    }
  }

  if (!delimiter && !quoted) {
    return null
  }

  return { delimiter, quoted, end: cursor }
}

/**
 * Parse a `<<` / `<<-` heredoc opener at `index`.
 *
 * Returns the terminator bash will compare body lines against (quote and
 * backslash markers stripped: `'EOF'`, `"EOF"`, `E'O'F`, `\EOF`, `$'EOF'` all
 * terminate on `EOF`) and the index just past the opener. Returns `null` for
 * here-strings (`<<<`) and openers with no usable delimiter (`<< ;`, `<< |`,
 * `<<` at end of line). Arithmetic operands never reach this function; the
 * scanner skips `$((...))` and `((...))` wholesale.
 */
function parseHeredocOpener(input: string, index: number): { spec: HeredocSpec; end: number } | null {
  if (!input.startsWith('<<', index) || input[index + 2] === '<') {
    return null
  }

  const stripTabs = input[index + 2] === '-'
  let cursor = index + (stripTabs ? 3 : 2)

  // Blanks and `\` + newline joins both sit between `<<` and the delimiter.
  while (cursor < input.length) {
    if (isLineContinuation(input, cursor)) {
      cursor += continuationLength(input, cursor)
    } else if (input[cursor] === ' ' || input[cursor] === '\t') {
      cursor += 1
    } else {
      break
    }
  }

  if (cursor >= input.length || DELIMITER_STOP.includes(input[cursor]!)) {
    return null
  }

  const parsed = readHeredocDelimiter(input, cursor)

  if (!parsed) {
    return null
  }

  return { spec: { delimiter: parsed.delimiter, stripTabs }, end: parsed.end }
}

// End of `$((...))` / `((...))` opening at `from`, so `<<` shifts inside are
// never mistaken for heredoc openers. Null when the parens are a nested
// subshell or unbalanced.
function skipParenthesized(input: string, from: number): number | null {
  let depth = 2
  let quote: '"' | "'" | null = null

  for (let cursor = from + 2; cursor < input.length; cursor += 1) {
    const ch = input[cursor]!

    // Parens inside quotes or escapes belong to the shell commands, not the math.
    if (ch === '\\' && quote !== "'") {
      cursor += 1
    } else if (quote) {
      quote = ch === quote ? null : quote
    } else if (ch === '"' || ch === "'") {
      quote = ch
    } else if (ch === '(') {
      depth += 1
    } else if (ch === ')') {
      // Only the doubled `))` closes `((...))` / `$((...))`. A lone `)` that
      // drops us to the outer level means a nested subshell like
      // `((cd /a && npm test) && (cd /b && npm build))`, not arithmetic.
      if (depth === 2) {
        return input[cursor + 1] === ')' ? cursor + 2 : null
      }

      depth -= 1
    }
  }

  return null
}

// End of a `${...}` parameter expansion, so interior `<<` text never queues a
// heredoc body. Quotes and escapes inside the expansion are skipped.
function skipParameterExpansion(input: string, from: number): number | null {
  let depth = 0
  let quote: '"' | "'" | null = null

  for (let cursor = from; cursor < input.length; cursor += 1) {
    const ch = input[cursor]!

    // A backslash is literal inside single quotes, so it only escapes elsewhere.
    if (ch === '\\' && quote !== "'") {
      cursor += 1
    } else if (quote) {
      quote = ch === quote ? null : quote
    } else if (ch === '"' || ch === "'") {
      quote = ch
    } else if (ch === '$' && input[cursor + 1] === '{') {
      // Nesting only counts on `${`; bare braces are group/brace-expansion text.
      depth += 1
      cursor += 1
    } else if (ch === '}' && depth > 0) {
      depth -= 1

      if (depth === 0) {
        return cursor + 1
      }
    }
  }

  return null
}

const STOPS_BEFORE_WORD = /[\s;&|(]/

/**
 * Text the scanner copies verbatim instead of scanning for separators and
 * heredoc openers: arithmetic (`$((...))`, `((...))`), parameter expansions,
 * shell comments, and backslash escapes/continuations.
 */
function readOpaqueSpan(input: string, index: number): { text: string; end: number } | null {
  const ch = input[index]!

  if (ch === '\\') {
    // `cmd \<newline>` joins the two lines, so the newline is not a separator.
    if (isLineContinuation(input, index)) {
      return { text: '', end: index + continuationLength(input, index) }
    }

    // Any other escape is literal (`echo \<<EOF` has no heredoc): copy the pair.
    return index + 1 < input.length ? { text: input.slice(index, index + 2), end: index + 2 } : null
  }

  if (ch === '#' && (index === 0 || STOPS_BEFORE_WORD.test(input[index - 1]!))) {
    const lineEnd = input.indexOf('\n', index)

    return {
      text: lineEnd === -1 ? input.slice(index) : input.slice(index, lineEnd),
      end: lineEnd === -1 ? input.length : lineEnd
    }
  }

  if (ch === '$' && input[index + 1] === '{') {
    const end = skipParameterExpansion(input, index)

    return end === null ? null : { text: input.slice(index, end), end }
  }

  if (ch === '$' && input.startsWith('$((', index)) {
    const end = skipParenthesized(input, index + 1)

    return end === null ? null : { text: input.slice(index, end), end }
  }

  if (ch === '(' && input[index + 1] === '(' && (index === 0 || STOPS_BEFORE_WORD.test(input[index - 1]!))) {
    const end = skipParenthesized(input, index)

    return end === null ? null : { text: input.slice(index, end), end }
  }

  return null
}

// Skip the bodies of every heredoc opened on the previous line, in opener order.
// Returns the index just past the last terminator line (or end of input when a
// heredoc is unterminated).
function skipHeredocBodies(input: string, from: number, pending: HeredocSpec[]): number {
  let cursor = from

  for (const { delimiter, stripTabs } of pending) {
    while (cursor < input.length) {
      const lineEnd = input.indexOf('\n', cursor)
      const end = lineEnd === -1 ? input.length : lineEnd
      let line = input.slice(cursor, end)

      if (line.endsWith('\r')) {
        line = line.slice(0, -1)
      }

      if (stripTabs) {
        line = line.replace(/^\t+/, '')
      }

      cursor = lineEnd === -1 ? input.length : lineEnd + 1

      if (line === delimiter || lineEnd === -1) {
        break
      }
    }
  }

  return cursor
}

// Split on command-chain separators, but NOT pipe. A pipe usually belongs to
// the segment's output plumbing (`cmd 2>&1 | tail -20`); condensed-milk strips
// that after segmenting instead of treating it as a separate producer.
//
// Heredoc bodies are skipped wholesale: `python3 - <<'PY'` plus a script is one
// command, not one command per script line.
function splitCompoundCommand(input: string): string[] {
  const segments: string[] = []
  const pending: HeredocSpec[] = []
  let buf = ''
  let quote: '"' | "'" | null = null

  for (let i = 0; i < input.length; i += 1) {
    const ch = input[i]!

    if (quote) {
      buf += ch

      if (ch === quote && input[i - 1] !== '\\') {
        quote = null
      }

      continue
    }

    if (ch === '"' || ch === "'") {
      quote = ch
      buf += ch

      continue
    }

    const span = readOpaqueSpan(input, i)

    if (span) {
      buf += span.text
      i = span.end - 1

      continue
    }

    if (ch === '<') {
      // Consume here-strings up front so `<<<` is never re-read as `<<`.
      if (input.startsWith('<<<', i)) {
        buf += '<<<'
        i += 2

        continue
      }

      const opener = parseHeredocOpener(input, i)

      if (opener) {
        pending.push(opener.spec)
        // A `\` + newline join inside the opener is invisible to bash: drop it.
        buf += input.slice(i, opener.end).replace(/\\\r?\n/g, '')
        i = opener.end - 1

        continue
      }
    }

    const op =
      input.startsWith('&&', i) || input.startsWith('||', i)
        ? input.slice(i, i + 2)
        : ch === ';' || ch === '\n'
          ? ch
          : ''

    if (op) {
      segments.push(buf)
      buf = ''
      i += op.length - 1

      if (op === '\n' && pending.length > 0) {
        i = skipHeredocBodies(input, i + 1, pending) - 1
        pending.length = 0
      }

      continue
    }

    buf += ch
  }

  segments.push(buf)

  return segments.map(segment => stripPipeTail(segment.trim())).filter(Boolean)
}

function splitWords(segment: string): string[] {
  const words: string[] = []
  let buf = ''
  let quote: '"' | "'" | null = null

  for (let i = 0; i < segment.length; i += 1) {
    const ch = segment[i]!

    if (quote) {
      buf += ch

      if (ch === quote && segment[i - 1] !== '\\') {
        quote = null
      }

      continue
    }

    if (ch === '"' || ch === "'") {
      quote = ch
      buf += ch

      continue
    }

    if (/\s/.test(ch)) {
      if (buf) {
        words.push(buf)
        buf = ''
      }

      continue
    }

    buf += ch
  }

  if (buf) {
    words.push(buf)
  }

  return words
}

// The command word of a segment, skipping any `FOO=bar` env assignments.
function headWord(segment: string): string {
  const tokens = splitWords(segment)
  let index = 0

  while (index < tokens.length && /^[A-Za-z_]\w*=/.test(tokens[index]!)) {
    index += 1
  }

  return basename(tokens[index] ?? '')
}

function stripPipeTail(segment: string): string {
  const words = splitWords(segment)
  const out: string[] = []

  for (let i = 0; i < words.length; i += 1) {
    const word = words[i]!

    if (word === '|' && PIPE_TAIL_HEADS.has(basename(words[i + 1] ?? ''))) {
      break
    }

    out.push(word)
  }

  return out.join(' ').trim()
}

function cleanSegment(segment: string): string {
  const words = splitWords(segment)
  const out: string[] = []

  for (let i = 0; i < words.length; i += 1) {
    const word = words[i]!

    if (/^\d*(?:>>?|<)$/.test(word)) {
      i += 1

      continue
    }

    if (/^\d*(?:>&|<&)\d+$/.test(word) || /^\d*>&\d+$/.test(word)) {
      continue
    }

    out.push(word)
  }

  return out.join(' ').trim()
}

function isBoundaryEcho(segment: string): boolean {
  const words = splitWords(segment)

  if (basename(words[0] ?? '') !== 'echo') {
    return false
  }

  // Banner/status echoes are UI plumbing. Do not treat arbitrary `echo $VALUE`
  // as noise; it may be the command's actual output.
  const rest = words.slice(1).join(' ')

  return /-{2,}|_exit=|(?:^|\s|=)\$[?{]|PIPESTATUS/.test(rest)
}

/**
 * Reduce a verbose shell command to the "main" command, for display only.
 *
 * Agents wrap real work in plumbing — `cd <dir> && <cmd> 2>&1 | tail -N; echo
 * "x_exit=${PIPESTATUS[0]}"` — which buries the command the user actually cares
 * about. This peels that wrapper off using small head-word allowlists instead of
 * one giant regex:
 *
 *   1. split into segments on top-level `&&` `||` `;` (quote-aware)
 *   2. strip trailing pipe tails (`| head`, `| tail`, `| wc`, ...)
 *   3. clean env var prefixes / redirects
 *   4. drop setup/banner/status segments
 *
 * If one real command survives, show it. If multiple real commands survive,
 * show a short `first command + N commands` label instead of flooding the row
 * with every probe. The full command is always still available via Copy/detail.
 */
export function summarizeShellCommand(raw: string): string {
  const original = (raw ?? '').trim()

  if (!original) {
    return ''
  }

  const segments = splitCompoundCommand(original)

  // A single segment is the whole command minus any heredoc body, so use it
  // rather than `original` (which would flatten a script body into the label).
  if (segments.length <= 1) {
    return cleanSegment(segments[0] ?? original) || original
  }

  const core = segments.map(cleanSegment).filter(segment => {
    const head = headWord(segment)

    return segment && !SILENT_HEADS.has(head) && !isBoundaryEcho(segment)
  })

  if (core.length === 0) {
    return original
  }

  if (core.length === 1) {
    return core[0]!
  }

  return `${core[0]} + ${core.length - 1} ${core.length === 2 ? 'command' : 'commands'}`
}
