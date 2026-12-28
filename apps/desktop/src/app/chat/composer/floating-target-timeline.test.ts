// @vitest-environment jsdom
import { afterEach, describe, expect, it } from 'vitest'

import { registerFloatingComposer } from './floating-target'

const unregister: Array<() => void> = []

afterEach(() => {
  unregister.splice(0).forEach(dispose => dispose())
  document.body.innerHTML = ''
})

describe('timeline tick keyboard focus', () => {
  it('keeps focus on the destination tick for ArrowUp/ArrowDown/Home/End, past the keyup', () => {
    const zone = document.createElement('div')
    zone.dataset.treeGroup = 'chat-zone'
    const transcript = document.createElement('div')
    transcript.dataset.chatSurface = ''
    transcript.dataset.composerSurfaceId = 'chat-composer'

    const ticks = [0, 1, 2].map(index => {
      const tick = document.createElement('button')
      tick.dataset.timelineIndex = String(index)
      transcript.appendChild(tick)

      return tick
    })

    const host = document.createElement('div')
    host.dataset.composerOwner = 'chat-composer'
    const editor = document.createElement('div')
    editor.dataset.slot = 'composer-rich-input'
    editor.tabIndex = -1
    host.appendChild(editor)
    zone.append(transcript, host)
    document.body.appendChild(zone)
    unregister.push(registerFloatingComposer('chat-composer', { groupId: 'chat-zone', target: 'main' }))

    ticks[0]!.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Tab' }))
    ticks[0]!.focus()

    for (const [key, from, to] of [
      ['ArrowDown', 0, 1],
      ['End', 1, 2],
      ['ArrowUp', 2, 1],
      ['Home', 1, 0]
    ] as const) {
      ticks[from]!.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key }))
      ticks[from]!.dispatchEvent(new KeyboardEvent('keyup', { bubbles: true, key }))
      ticks[to]!.focus() // the rail focuses the destination (after a re-render when it was virtualized)
      expect(document.activeElement, key).toBe(ticks[to])
    }

    // A deliberate pointer move still hands focus back to the composer.
    transcript.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, buttons: 0, clientX: 40, clientY: 40 }))
    expect(document.activeElement).toBe(editor)
  })
})
