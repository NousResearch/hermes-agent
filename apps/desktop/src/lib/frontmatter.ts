export interface Frontmatter {
  /** The text below the block, or all of it when `meta` could not show every line of the block. */
  body: string
  meta: [string, string][]
}

// The closing fence is a whole line: `----` is a rule, not the end of the block.
const BLOCK = /^\uFEFF?---[ \t]*\r?\n([\s\S]*?)\r?\n---[ \t]*(?:\r?\n|$)/

// A top-level `key: value`: quoted, or plain text (`date created`, `título`, `dc:title`).
const FIELD = /^(?:"([^"]+)"|'([^']+)'|([^\s"'#[\]{},&*!|>%@`:-](?:[^:]|:(?=\S))*?))\s*:(?:\s+(.*))?$/

const CLOSERS: Record<string, string> = { '"': '"', "'": "'", '[': ']', '{': '}' }

// A list, map or quoted text may run over several lines, unindented too.
const unclosed = (block: string[]) => {
  const text = block.join('\n').trim()
  const closer = CLOSERS[text[0]]

  return Boolean(closer) && !text.includes(closer, 1)
}

// Frontmatter parse for display: the YAML block between the leading `---`
// fences, flattened to top-level `key: value` rows (nested blocks render as
// their raw indented text). Display-only — never fed back to the backend.
export function parseFrontmatter(content: string): Frontmatter {
  const match = BLOCK.exec(content)

  if (!match) {
    return { body: content, meta: [] }
  }

  const lines = match[1].split(/\r?\n/)
  const meta: [string, string][] = []
  let complete = true
  let currentKey: null | string = null
  let block: string[] = []

  const flush = () => {
    if (currentKey !== null) {
      meta.push([currentKey, block.join('\n').trim()])
    }

    currentKey = null
    block = []
  }

  for (const [index, line] of lines.entries()) {
    const field = unclosed(block) ? null : FIELD.exec(line)

    if (field) {
      flush()
      currentKey = (field[1] ?? field[2] ?? field[3]).trim()
      block = field[4] ? [field[4]] : []

      continue
    }

    const nested = currentKey !== null && (/^(?:\s|-(?:\s|$))/.test(line) || unclosed(block))
    // Above the first field, a `#` line with a blank one after it is a heading, not a comment.
    const comment = line.startsWith('#') && (currentKey !== null || Boolean(lines[index + 1]?.trim()))

    if (line.trim() && !nested && !comment) {
      complete = false
    }

    if (currentKey !== null) {
      block.push(line.replace(/^ {2}/, ''))
    }
  }

  flush()

  return complete && meta.length > 0 ? { body: content.slice(match[0].length), meta } : { body: content, meta: [] }
}
