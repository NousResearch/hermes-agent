// Streamdown treats a list or table as one block. Split only at independent
// row boundaries that stay fixed as more text arrives, including dense rows.
const GROUP_CHARS = 4096
const GROUP_ROWS = 64

interface MarkdownRows {
  groups: string[]
  header: string
  start?: number
  tag: 'table' | 'ul' | 'ol'
}

function tableHeader(lines: string[]): string | null {
  const [heading, divider] = lines

  if (!heading.endsWith('|') || heading.includes('\\') || !divider?.endsWith('|') || !divider.startsWith('|')) {
    return null
  }

  const cells = divider.slice(1, -1).split('|')

  if (cells.length !== heading.split('|').length - 2 || !cells.every(cell => /^ *:?-+:? *$/.test(cell))) {
    return null
  }

  return heading + '\n' + divider + '\n'
}

// Keep the whole list for task markers, loose items, continuation lines
// and thematic breaks. Written numbers other than sequential or repeated
// need the full list for remarkWrittenListNumbers.
function listShape(lines: string[]): Omit<MarkdownRows, 'groups'> | null {
  const marker = lines[0][0]
  const ordered = /^(\d{1,9})([.)])/.exec(lines[0])
  const start = ordered ? Number(ordered[1]) : 1
  let repeated = true
  let sequential = true

  for (const [i, line] of lines.entries()) {
    const match = /^([-+*]|\d{1,9}[.)])(?: (?![ \t]|\[[ xX]\])|$)/.exec(line)

    if (!match || /^(-[ \t]*){3,}$|^(\*[ \t]*){3,}$/.test(line)) {
      return null
    }

    if (ordered) {
      const number = Number(match[1].slice(0, -1))
      repeated &&= number === start
      sequential &&= number === start + i

      if (!match[1].endsWith(ordered[2]) || !(repeated || sequential)) {
        return null
      }
    } else if (match[1] !== marker) {
      return null
    }
  }

  return ordered ? { header: '', start: start === 1 ? undefined : start, tag: 'ol' } : { header: '', tag: 'ul' }
}

export function markdownRows(content: string): MarkdownRows | null {
  // Raw HTML, reference definitions and footnotes can span groups.
  if (content.length < 2 * GROUP_CHARS || !/^[-+*|\d]/.test(content) || /[<\r]|\]:|\[\^/.test(content)) {
    return null
  }

  const lines = content.trimEnd().split('\n')

  // Until the delimiter arrives, trailing digits still belong to the
  // preceding item's group. Its final slice includes this unfinished line.
  if (/^\d{1,9}[.)]/.test(content) && /^\d{1,9}$/.test(lines.at(-1) ?? '')) {
    lines.pop()
  }

  const table = content.startsWith('|')
  const header = table ? tableHeader(lines) : ''

  if (header === null || header.length > GROUP_CHARS || (table && !lines.every(line => line.startsWith('|')))) {
    return null
  }

  const shape = table ? { header, tag: 'table' as const } : listShape(lines)

  if (!shape) {
    return null
  }

  const groups: string[] = []
  let start = header.length
  let offset = start
  let count = 0

  for (let i = table ? 2 : 0; i < lines.length; i++) {
    if (offset - start >= GROUP_CHARS || count === GROUP_ROWS) {
      groups.push(content.slice(start, offset))
      start = offset
      count = 0
    }

    offset += lines[i].length + 1
    count++
  }

  groups.push(content.slice(start))

  return groups.length > 1 ? { ...shape, groups } : null
}
