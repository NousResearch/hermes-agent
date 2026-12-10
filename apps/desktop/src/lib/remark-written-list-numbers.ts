interface ListNode {
  children?: ListNode[]
  data?: { hProperties?: Record<string, unknown> }
  ordered?: boolean | null
  position?: { start?: { offset?: number } }
  start?: number | null
  type: string
}

const ITEM_NUMBER_RE = /^\s*(\d{1,9})[.)]/

/** Show the numbers the model wrote in an ordered list. CommonMark keeps only
 *  the first number and counts up from it, so "1. 3. 6." (items picked from a
 *  longer list) or a "3. 2. 1." countdown display as 1, 2, 3 — while the CLI
 *  and TUI print what was written. Lazy lists that repeat one number
 *  ("1. 1. 1.") still count up. The written numbers ride on `<li value>`. */
export function remarkWrittenListNumbers() {
  return (tree: ListNode, file?: { value?: unknown }) => {
    const source = String(file?.value ?? '')

    if (!source) {
      return
    }

    const visit = (node: ListNode) => {
      if (node.type === 'list' && node.ordered && node.children?.length) {
        applyWrittenNumbers(node, source)
      }

      node.children?.forEach(visit)
    }

    visit(tree)
  }
}

function applyWrittenNumbers(list: ListNode, source: string) {
  const items = list.children ?? []

  const written = items.map(item => {
    const offset = item.position?.start?.offset

    const match = offset === undefined ? null : ITEM_NUMBER_RE.exec(source.slice(offset, offset + 16))

    return match ? Number(match[1]) : null
  })

  if (written.some(n => n === null) || written.every(n => n === written[0])) {
    return
  }

  const start = list.start ?? 1

  if (written.every((n, i) => n === start + i)) {
    return
  }

  items.forEach((item, i) => {
    item.data = { ...item.data, hProperties: { ...item.data?.hProperties, value: written[i] } }
  })
}
