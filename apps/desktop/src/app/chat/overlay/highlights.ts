/** Shared registry entry; instances add and remove only their own Range objects. */
export function sharedHighlight(name: string): Highlight {
  const existing = CSS.highlights.get(name)

  if (existing) {
    return existing
  }

  const created = new Highlight()
  CSS.highlights.set(name, created)

  return created
}

export function release(name: string, ranges: Iterable<Range>) {
  const highlight = CSS.highlights.get(name)

  if (!highlight) {
    return
  }

  for (const range of ranges) {
    highlight.delete(range)
  }

  if (highlight.size === 0) {
    CSS.highlights.delete(name)
  }
}
