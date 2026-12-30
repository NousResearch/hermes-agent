import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'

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

describe('scroll-fade-y', () => {
  // Without containment, Chromium 124-136 paints the mask as a black box over a list that holds a
  // composited child (#175915). Current Chromium renders both the same, so only the source can tell.
  it('contains the layout of the scroller it masks', () => {
    const styles = readFileSync(resolve(process.cwd(), 'src/styles.css'), 'utf8')
    const utility = styles.match(/@utility scroll-fade-y \{[^}]*\}/)?.[0] ?? ''

    expect(utility).toContain('mask-image')
    expect(utility).toMatch(/^\s*contain:\s*(layout|content|strict)/m)
  })
})
