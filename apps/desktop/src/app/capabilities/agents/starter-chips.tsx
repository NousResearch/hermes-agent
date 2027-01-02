import { useLayoutEffect, useRef, useState } from 'react'

import type { AgentStarter } from '@/api/profiles'

import { useMarketCopy } from './market-copy'

/** How many chips fit on two lines, leaving room on the second for the "+N more" button when some do not. */
export function fitTwoLines(widths: readonly number[], more: number, available: number, gap: number) {
  function place(trailing: number) {
    let line = 1
    let used = 0
    for (const [index, width] of widths.entries()) {
      const next = used ? used + gap + width : width
      if (next <= available || !used) {
        used = next
      } else {
        line += 1
        used = width
      }
      if (line > 2 || (line === 2 && trailing && used + gap + trailing > available)) {
        return index
      }
    }
    return widths.length
  }
  return place(0) === widths.length ? widths.length : Math.max(1, place(more))
}

/** A preview. The new agent's empty chat is where one is picked. */
export function StarterChips({ starters }: { starters: readonly AgentStarter[] }) {
  const copy = useMarketCopy()
  const list = useRef<HTMLUListElement>(null)
  const [fitting, setFitting] = useState(starters.length)
  const [expanded, setExpanded] = useState(false)

  useLayoutEffect(() => {
    const node = list.current!
    function measure() {
      const available = node.clientWidth
      if (!available) {
        // Closed: it is measured when it opens.
        return
      }
      const items = [...node.children] as HTMLElement[]
      const before = items.map(item => item.hidden)
      items.forEach(item => (item.hidden = false))
      const widths = items.map(item => item.offsetWidth)
      const gap = Number.parseFloat(getComputedStyle(node).columnGap) || 0
      // Put back what React rendered. It applies the new count itself.
      items.forEach((item, index) => (item.hidden = before[index]))
      setFitting(fitTwoLines(widths.slice(0, -1), widths.at(-1)!, available, gap))
    }
    measure()
    const observer = new ResizeObserver(measure)
    observer.observe(node)
    return () => observer.disconnect()
  }, [starters, copy])

  const hiding = fitting < starters.length
  return (
    <ul className="market-chips" ref={list}>
      {starters.map((starter, index) => (
        <li hidden={!expanded && index >= fitting} key={starter.label}>
          <span className="market-chip">{starter.label}</span>
        </li>
      ))}
      <li hidden={!hiding}>
        <button
          aria-expanded={expanded}
          className="market-chip market-more"
          onClick={() => setExpanded(!expanded)}
          type="button"
        >
          {expanded ? copy.less : copy.more(starters.length - fitting || starters.length)}
        </button>
      </li>
    </ul>
  )
}
