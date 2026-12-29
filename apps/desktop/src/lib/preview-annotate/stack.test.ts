import { describe, expect, it } from 'vitest'

import {
  addAnnotatePin,
  type AnnotatePinDraft,
  beginAnnotateMode,
  clearAnnotatePins,
  emptyAnnotateSession,
  emptyAnnotateStack,
  endAnnotateMode
} from './stack'

const png = 'data:image/png;base64,AAAA'

function draft(note: string, kind: 'area' | 'element' = 'element'): AnnotatePinDraft {
  return {
    imageDataUrl: png,
    kind,
    note,
    pageTitle: 'Demo',
    pageUrl: 'http://localhost:5174/',
    rect: { height: 24, width: 80, x: 10, y: 12 },
    identity:
      kind === 'element'
        ? {
            css: { 'font-size': '14px' },
            html: '<button class="go">Go</button>',
            selector: 'button.go',
            tag: 'button',
            text: 'Go'
          }
        : undefined
  }
}

describe('annotate pin stack', () => {
  it('numbers click and area pins 1..N as they accumulate', () => {
    let stack = emptyAnnotateStack()
    stack = addAnnotatePin(stack, draft('fix overflow'))
    stack = addAnnotatePin(stack, draft('align this', 'area'))

    expect(stack.pins.map(pin => pin.number)).toEqual([1, 2])
    expect(stack.pins[0]?.kind).toBe('element')
    expect(stack.pins[1]?.kind).toBe('area')
    expect(stack.nextNumber).toBe(3)
  })

  it('clearing sent pins preserves numbering for the next comment batch', () => {
    let stack = emptyAnnotateStack()
    stack = addAnnotatePin(stack, draft('one'))
    stack = addAnnotatePin(stack, draft('two'))
    stack = clearAnnotatePins(stack)
    stack = addAnnotatePin(stack, draft('three'))

    expect(stack.pins.map(pin => pin.number)).toEqual([3])
  })
})

describe('annotate session mode', () => {
  it('ending mode tears overlay state down and does not auto-send', () => {
    let session = beginAnnotateMode(emptyAnnotateSession())
    session = {
      ...session,
      draft: draft('pending'),
      stack: addAnnotatePin(session.stack, draft('saved'))
    }
    session = endAnnotateMode(session)

    expect(session.mode).toBe(false)
    expect(session.overlayLive).toBe(false)
    expect(session.draft).toBeNull()
    expect(session.stack.pins).toHaveLength(1)
  })
})
