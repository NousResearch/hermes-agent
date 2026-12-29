// @vitest-environment jsdom
import { afterEach, describe, expect, it, vi } from 'vitest'

import { registerFloatingComposer } from './floating-target'
import { getActiveComposer } from './focus'

const unregister: Array<() => void> = []

afterEach(() => {
  unregister.splice(0).forEach(dispose => dispose())
  document.body.innerHTML = ''
})

describe('session tab keyboard focus ownership', () => {
  it('keeps roving focus in zone tabs but still hands typing focus back on deliberate pointer movement', () => {
    const zone = document.createElement('div')
    zone.dataset.treeGroup = 'chat-zone'
    const list = document.createElement('div')
    list.setAttribute('role', 'tablist')

    const tabs = ['Current session', 'Other session'].map((name, index) => {
      const tab = document.createElement('div')
      tab.setAttribute('role', 'tab')
      tab.textContent = name
      tab.tabIndex = index === 0 ? 0 : -1
      list.appendChild(tab)

      return tab
    })

    const host = document.createElement('div')
    host.dataset.composerOwner = 'chat-composer'
    const editor = document.createElement('div')
    editor.dataset.slot = 'composer-rich-input'
    editor.tabIndex = -1
    host.appendChild(editor)
    const transcript = document.createElement('div')
    transcript.dataset.chatSurface = ''
    transcript.dataset.composerSurfaceId = 'chat-composer'
    zone.append(list, transcript, host)
    document.body.appendChild(zone)
    unregister.push(registerFloatingComposer('chat-composer', { groupId: 'chat-zone', target: 'main' }))

    tabs[0]!.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Tab' }))
    tabs[0]!.focus()
    expect(document.activeElement).toBe(tabs[0])

    tabs[0]!.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'ArrowRight' }))
    tabs[1]!.focus()
    expect(document.activeElement).toBe(tabs[1])

    transcript.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, buttons: 0, clientX: 40, clientY: 40 }))
    expect(document.activeElement).toBe(editor)
  })

  it('moves the typing recipient to the focused split without taking focus from its tabs', () => {
    const mountZone = (id: string, target: string) => {
      const zone = document.createElement('div')
      zone.dataset.treeGroup = id
      const tab = document.createElement('div')
      tab.setAttribute('role', 'tab')
      tab.tabIndex = 0
      const host = document.createElement('div')
      host.dataset.composerOwner = id
      const editor = document.createElement('div')
      editor.dataset.slot = 'composer-rich-input'
      editor.tabIndex = 0
      host.append(editor)
      zone.append(tab, host)
      document.body.append(zone)
      unregister.push(registerFloatingComposer(id, { groupId: id, target }))

      return { editor, tab }
    }

    const first = mountZone('first', 'main')
    const second = mountZone('second', 'tile:second')
    first.editor.focus()

    first.editor.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Tab' }))
    second.tab.focus()
    expect(document.activeElement).toBe(second.tab)
    expect(getActiveComposer('focus')).toBe('tile:second')

    second.tab.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Tab', shiftKey: true }))
    first.tab.focus()
    expect(document.activeElement).toBe(first.tab)
    expect(getActiveComposer('focus')).toBe('main')
  })

  it('ignores immediate tiny pointermove bounce-back caused by a layout shift, while allowing clicks and deliberate moves', () => {
    const mountSurface = (id: string, target: string) => {
      const zone = document.createElement('div')
      zone.dataset.treeGroup = id
      const transcript = document.createElement('div')
      transcript.dataset.chatSurface = ''
      transcript.dataset.composerSurfaceId = id
      const host = document.createElement('div')
      host.dataset.composerOwner = id
      const editor = document.createElement('div')
      editor.dataset.slot = 'composer-rich-input'
      editor.tabIndex = -1
      host.appendChild(editor)
      zone.append(transcript, host)
      document.body.appendChild(zone)
      unregister.push(registerFloatingComposer(id, { groupId: id, target }))

      return { editor, transcript }
    }

    const left = mountSurface('left', 'main')
    const right = mountSurface('right', 'tile:right')

    // Initial hover into left, then glide right into right pane.
    left.transcript.dispatchEvent(
      new PointerEvent('pointermove', { bubbles: true, buttons: 0, clientX: 60, clientY: 100 })
    )
    expect(getActiveComposer('focus')).toBe('main')

    right.transcript.dispatchEvent(
      new PointerEvent('pointermove', { bubbles: true, buttons: 0, clientX: 120, clientY: 100 })
    )
    expect(getActiveComposer('focus')).toBe('tile:right')

    // Simulate a layout shift moving `left` back under the pointer: a 2px tremor must NOT ping-pong back to `left`.
    left.transcript.dispatchEvent(
      new PointerEvent('pointermove', { bubbles: true, buttons: 0, clientX: 118, clientY: 100 })
    )
    expect(getActiveComposer('focus')).toBe('tile:right')

    // Deliberate travel (>= 24px) into `left` switches immediately.
    left.transcript.dispatchEvent(
      new PointerEvent('pointermove', { bubbles: true, buttons: 0, clientX: 80, clientY: 100 })
    )
    expect(getActiveComposer('focus')).toBe('main')

    // A click (`pointerdown`) always switches immediately regardless of distance.
    right.transcript.dispatchEvent(
      new PointerEvent('pointerdown', { bubbles: true, buttons: 1, clientX: 82, clientY: 100 })
    )
    expect(getActiveComposer('focus')).toBe('tile:right')
  })
})

describe('layout-shift hover bounce geometry (HADESK-1349)', () => {
  const box = (left: number, right: number) =>
    ({ bottom: 200, height: 100, left, right, top: 100, width: right - left, x: left, y: 100 }) as DOMRect

  it('never bounces back when the pane the pointer left grows under it', () => {
    vi.useFakeTimers({ now: 0, toFake: ['Date'] })

    try {
      const mount = (id: string, target: string) => {
        const zone = document.createElement('div')
        zone.dataset.treeGroup = id
        const transcript = document.createElement('div')
        transcript.dataset.chatSurface = ''
        transcript.dataset.composerSurfaceId = id
        const host = document.createElement('div')
        host.dataset.composerOwner = id
        const editor = document.createElement('div')
        editor.dataset.slot = 'composer-rich-input'
        editor.tabIndex = -1
        host.appendChild(editor)
        zone.append(transcript, host)
        document.body.appendChild(zone)
        unregister.push(registerFloatingComposer(id, { groupId: id, target }))

        return { transcript, zone }
      }

      const move = (target: Element, x: number, type = 'pointermove') =>
        target.dispatchEvent(
          new PointerEvent(type, { bubbles: true, buttons: type === 'pointerdown' ? 1 : 0, clientX: x, clientY: 200 })
        )

      // The split as it starts: chat left of the divider, chat right of it.
      const left = mount('left', 'main')
      const right = mount('right', 'tile:right')
      left.zone.getBoundingClientRect = () => box(340, 670)
      right.zone.getBoundingClientRect = () => box(670, 1015)

      move(left.transcript, 660)
      expect(getActiveComposer('focus')).toBe('main')
      move(right.transcript, 675)
      expect(getActiveComposer('focus')).toBe('tile:right')

      // Focusing right lets the split settle wider left: the divider moves
      // past the pointer, so the LEFT pane now covers where the pointer is.
      left.zone.getBoundingClientRect = () => box(340, 865)

      // The pointer never entered left — it only travels inside the space it
      // already occupied. Far past 24px, right after the switch and a second
      // later, the focus must stay where the user put it.
      for (const x of [700, 760, 820]) {
        move(left.transcript, x)
        expect(getActiveComposer('focus')).toBe('tile:right')
      }

      // Inside the box left occupied before the shift, a tremor is still the
      // layout moving, not the user arriving.
      move(left.transcript, 660)
      expect(getActiveComposer('focus')).toBe('tile:right')

      vi.setSystemTime(1000)
      // Same box, past the window: the user may have arrived, focus follows.
      move(left.transcript, 659)
      expect(getActiveComposer('focus')).toBe('main')

      // A click always switches, wherever the pointer is in the new layout.
      move(right.transcript, 750, 'pointerdown')
      expect(getActiveComposer('focus')).toBe('tile:right')
    } finally {
      vi.useRealTimers()
    }
  })

  it('clears the stale bounce box on resize, blur, pointerleave, keydown, non-chat zones, and focus switches', () => {
    const mount = (id: string, target: string) => {
      const zone = document.createElement('div')
      zone.dataset.treeGroup = id
      const transcript = document.createElement('div')
      transcript.dataset.chatSurface = ''
      transcript.dataset.composerSurfaceId = id
      const host = document.createElement('div')
      host.dataset.composerOwner = id
      const editor = document.createElement('div')
      editor.dataset.slot = 'composer-rich-input'
      editor.tabIndex = -1
      host.appendChild(editor)
      zone.append(transcript, host)
      document.body.appendChild(zone)
      unregister.push(registerFloatingComposer(id, { groupId: id, target }))

      return { transcript, zone }
    }

    const move = (target: Element, x: number) =>
      target.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, buttons: 0, clientX: x, clientY: 150 }))

    const left = mount('left', 'main')
    const right = mount('right', 'tile:right')
    const third = mount('third', 'tile:third')
    const sidebar = document.createElement('div')
    sidebar.dataset.treeGroup = 'sidebar-zone'
    document.body.appendChild(sidebar)

    const armShift = () => {
      left.zone.getBoundingClientRect = () => box(340, 670)
      right.zone.getBoundingClientRect = () => box(670, 1015)
      move(left.transcript, 660)
      move(right.transcript, 675)
      left.zone.getBoundingClientRect = () => box(340, 900)
      move(left.transcript, 750)
      expect(getActiveComposer('focus')).toBe('tile:right')
    }

    // Window resize clears the stale pre-resize box.
    armShift()
    window.dispatchEvent(new Event('resize'))
    move(left.transcript, 760)
    expect(getActiveComposer('focus')).toBe('main')

    // Window blur clears the stale box.
    armShift()
    window.dispatchEvent(new Event('blur'))
    move(left.transcript, 770)
    expect(getActiveComposer('focus')).toBe('main')

    // Leaving the document clears the stale box.
    armShift()
    document.documentElement.dispatchEvent(new PointerEvent('pointerleave'))
    move(left.transcript, 780)
    expect(getActiveComposer('focus')).toBe('main')

    // Keyboard layout shortcut (e.g. Cmd+B) clears the stale box.
    armShift()
    window.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'b', metaKey: true }))
    move(left.transcript, 790)
    expect(getActiveComposer('focus')).toBe('main')

    // Visiting a non-chat tree zone (sidebar / preview rail) clears the stale box.
    armShift()
    move(sidebar, 100)
    move(left.transcript, 800)
    expect(getActiveComposer('focus')).toBe('main')

    // Switching focus to a third chat invalidates the old left->right guard.
    armShift()
    move(third.transcript, 1050)
    expect(getActiveComposer('focus')).toBe('tile:third')
    move(left.transcript, 810)
    expect(getActiveComposer('focus')).toBe('main')
  })
})

describe('hover bounce arming across late layout shifts (HADESK-1349)', () => {
  const box = (left: number, right: number) =>
    ({ bottom: 200, height: 100, left, right, top: 100, width: right - left, x: left, y: 100 }) as DOMRect

  const mount = (id: string, target: string) => {
    const zone = document.createElement('div')
    zone.dataset.treeGroup = id
    const transcript = document.createElement('div')
    transcript.dataset.chatSurface = ''
    transcript.dataset.composerSurfaceId = id
    const host = document.createElement('div')
    host.dataset.composerOwner = id
    const editor = document.createElement('div')
    editor.dataset.slot = 'composer-rich-input'
    editor.tabIndex = -1
    host.appendChild(editor)
    zone.append(transcript, host)
    document.body.appendChild(zone)
    unregister.push(registerFloatingComposer(id, { groupId: id, target }))

    return { transcript, zone }
  }

  const move = (target: Element, x: number) =>
    target.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, buttons: 0, clientX: x, clientY: 150 }))

  it('keeps the guard through moves inside the new pane before the shifted hit lands', () => {
    vi.useFakeTimers({ now: 0, toFake: ['Date'] })

    try {
      const left = mount('left', 'main')
      const right = mount('right', 'tile:right')
      left.zone.getBoundingClientRect = () => box(340, 670)
      right.zone.getBoundingClientRect = () => box(670, 1015)

      move(left.transcript, 660)
      expect(getActiveComposer('focus')).toBe('main')
      move(right.transcript, 675)
      expect(getActiveComposer('focus')).toBe('tile:right')

      // One or two moves inside the pane the user just chose must not disarm
      // the guard: the layout shift can re-target a later move.
      move(right.transcript, 680)
      left.zone.getBoundingClientRect = () => box(340, 865)

      move(left.transcript, 700)
      expect(getActiveComposer('focus')).toBe('tile:right')
      move(left.transcript, 760)
      expect(getActiveComposer('focus')).toBe('tile:right')

      // Past the window, the guard expires; a deliberate move follows the user.
      vi.setSystemTime(1000)
      move(right.transcript, 690)
      move(left.transcript, 650)
      expect(getActiveComposer('focus')).toBe('main')
    } finally {
      vi.useRealTimers()
    }
  })

  it('clears over status-bar chrome but preserves the guard over a resize sash', () => {
    const status = document.createElement('div')
    status.textContent = 'status'
    const sash = document.createElement('div')
    sash.dataset.sashOverlap = 'trailing'
    sash.textContent = 'resize'
    document.body.append(status, sash)

    const left = mount('left', 'main')
    const right = mount('right', 'tile:right')

    const armShift = () => {
      left.zone.getBoundingClientRect = () => box(340, 670)
      right.zone.getBoundingClientRect = () => box(670, 1015)
      move(left.transcript, 660)
      move(right.transcript, 675)
      left.zone.getBoundingClientRect = () => box(340, 900)
      move(left.transcript, 700)
      expect(getActiveComposer('focus')).toBe('tile:right')
    }

    // Status bar: not a chat zone and not a sash — the user left the surfaces.
    armShift()
    move(status, 300)
    move(left.transcript, 750)
    expect(getActiveComposer('focus')).toBe('main')

    // A resize sash can still move the split under the pointer: keep the guard.
    armShift()
    move(sash, 320)
    move(left.transcript, 760)
    expect(getActiveComposer('focus')).toBe('tile:right')
  })
})
