import fs from 'node:fs'

import { describe, expect, it } from 'vitest'

import { edgeMask, scrollEdges } from './fade-scroll'

const box = (scrollTop: number, clientHeight: number, scrollHeight: number) => ({
  clientHeight,
  scrollHeight,
  scrollTop
})

describe('scrollEdges', () => {
  it('reports no clipped edge when the content fits', () => {
    expect(scrollEdges(box(0, 150, 150))).toEqual({ above: false, below: false })
  })

  it('reports only the bottom at the top of a clipped list', () => {
    expect(scrollEdges(box(0, 150, 400))).toEqual({ above: false, below: true })
  })

  it('reports both edges mid-scroll', () => {
    expect(scrollEdges(box(100, 150, 400))).toEqual({ above: true, below: true })
  })

  it('reports only the top once scrolled to the end', () => {
    expect(scrollEdges(box(250, 150, 400))).toEqual({ above: true, below: false })
  })
})

describe('edgeMask', () => {
  // The whole point of an edge-AWARE fade: content that fits is never dimmed.
  it('is absent when nothing is clipped', () => {
    expect(edgeMask({ above: false, below: false })).toBeUndefined()
  })
})

const read = (path: string) => fs.readFileSync(new URL(path, import.meta.url), 'utf8')

// jsdom has no scroll timelines; the pixels and compositor passes are measured in Chromium. What
// has to hold here is the wiring: every edge mask hangs on the flag only a scroll timeline sets.
it('masks a FadeScroll only through the overflow flag', () => {
  const styles = read('../../styles.css')
  const utility = /@utility scroll-fade-y \{[\s\S]*?\n\}/.exec(styles)![0]
  const sidebar = read('../../app/chat/sidebar/portal/portal-sidebar.css')

  expect(styles).toMatch(/@property --scroll-fade-on \{\s*syntax: '\*';\s*inherits: false;\s*\}/)
  expect(utility).toContain('mask-image: var(--scroll-fade-on) linear-gradient(')
  expect(utility).toContain('scroll-fade-on linear both')
  expect(utility.match(/scroll\(self y\)/g)).toHaveLength(3)
  expect(sidebar).toContain('mask-image: var(--scroll-fade-on) linear-gradient(')
})
