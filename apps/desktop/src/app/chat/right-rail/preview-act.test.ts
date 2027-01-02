// @vitest-environment jsdom
import { types } from 'node:util'

import { beforeEach, describe, expect, it, vi } from 'vitest'

import { isMacPlatform } from '@/lib/platform'
import { noteHeldByPage, PAGE_STAYED } from '@/lib/preview-leave'
import { $rightRailActiveTabId } from '@/store/layout'
import {
  $previewTabs,
  adoptPendingRuntimeTabs,
  closeRightRail,
  openPreview,
  type PreviewTarget,
  setPreviewTabPinned
} from '@/store/preview'
import { $selectedStoredSessionId } from '@/store/session'

import { actOnActivePreview } from './preview-act'
import { registerPreviewInput } from './preview-input'
import { registerPreviewNav } from './preview-nav'
import {
  invalidatePreviewScriptRunner,
  markPreviewDocumentReady,
  type PreviewScriptRunner,
  registerPreviewScriptRunner,
  watchPreviewDocumentLifecycle
} from './preview-script-runner'

function urlTarget(url: string): PreviewTarget {
  return { kind: 'url', label: 'Browser', source: url, url }
}

describe('actOnActivePreview (drive_preview tool)', () => {
  // URL targets share the singleton Browser tab id, so anything a test
  // registers would answer the next one.
  let cleanups: Array<() => void> = []

  const openBrowserTab = () => {
    openPreview(urlTarget('https://example.com'))

    return $rightRailActiveTabId.get()!
  }

  const withRunner = (runner: (code: string) => Promise<unknown>) =>
    cleanups.push(registerPreviewScriptRunner(openBrowserTab(), runner))

  beforeEach(() => {
    vi.useRealTimers()

    for (const cleanup of cleanups) {
      cleanup()
    }

    cleanups = []
    closeRightRail()
    window.localStorage.clear()
  })

  it('tells the agent to open a page when no live pane is behind the tab', async () => {
    const result = await actOnActivePreview({ kind: 'elements' })

    expect(result.success).toBe(false)
    expect(result.error).toContain('desktop_preview')
  })

  it('reports a refusal to leave only to the action that caused it, and never to a look at the page', async () => {
    const tabId = openBrowserTab()
    let refuses = false

    const runner = Object.assign(
      async () => {
        if (refuses) {
          noteHeldByPage(tabId)
        }

        return JSON.stringify({ elements: [], note: 'No controls yet.', success: true })
      },
      { withActivity: <T>(work: () => Promise<T>) => work() }
    )

    cleanups.push(registerPreviewScriptRunner(tabId, runner))
    const noteOf = async (kind: string) => (await actOnActivePreview({ kind })).note

    // Left over from a page that tried to go by itself.
    noteHeldByPage(tabId)
    expect(await noteOf('elements')).toBe('No controls yet.')
    expect(await noteOf('scroll')).toBe('No controls yet.')
    refuses = true
    expect(await noteOf('scroll')).toBe(PAGE_STAYED)
  })

  it('awaits page-owned thenables for inventories and settled actions before crossing Electron IPC', async () => {
    // Zone.js replaces Promise with a non-native thenable. Electron awaits
    // native V8 promises only; otherwise IPC delivers the object's state,
    // losing its prototype and then() instead of delivering the result.
    class PagePromise<T> {
      private pending: Promise<T>

      constructor(executor: ConstructorParameters<typeof Promise<T>>[0]) {
        this.pending = new Promise(executor)
      }

      static resolve<T>(value: T) {
        return new PagePromise<T>(resolve => resolve(value))
      }

      then(onFulfilled: (value: T) => unknown, onRejected?: (reason: unknown) => unknown) {
        return new PagePromise((resolve, reject) => {
          this.pending.then(onFulfilled, onRejected).then(resolve, reject)
        })
      }
    }

    document.body.innerHTML = '<button id="save">Save</button>'
    const clicked = vi.fn()
    document.getElementById('save')!.addEventListener('click', clicked)

    const rect = vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 40,
      height: 40,
      left: 0,
      right: 40,
      top: 0,
      width: 40,
      x: 0,
      y: 0,
      toJSON: () => ({})
    })

    withRunner(async code => {
      const raw = new Function('Promise', 'return ' + code)(PagePromise)

      return types.isPromise(raw) ? await raw : JSON.parse(JSON.stringify(raw))
    })

    try {
      const inventory = await actOnActivePreview({ kind: 'elements' })
      expect(inventory.success).toBe(true)
      const save = inventory.elements!.find(element => element.label === 'Save')!
      expect(save).toBeDefined()
      expect(await actOnActivePreview({ kind: 'click', ref: save.ref })).toMatchObject({ success: true })
      expect(clicked).toHaveBeenCalledOnce()
      expect(await actOnActivePreview({ kind: 'click', ref: 'missing-ref' })).toMatchObject({ success: false })
    } finally {
      rect.mockRestore()
      document.body.replaceChildren()
      delete (window as unknown as { __hermesActHolder?: unknown }).__hermesActHolder
    }
  })

  it('reports a page that answers with nothing', async () => {
    withRunner(async () => '')

    expect((await actOnActivePreview({ kind: 'click', ref: '@e1' })).error).toContain('did not answer')
  })

  /** A pane that answers the locate trip with a fixed on-screen point, and the
   *  read-back trip with an empty inventory. Returns the input spy. */
  const withDrivenPane = () => {
    const tabId = openBrowserTab()
    const send = vi.fn()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        if (code.includes('hermes-focus-probe')) {
          return JSON.stringify({ focused: true, success: true, tag: 'INPUT' })
        }

        return code.includes('"kind":"locate"')
          ? JSON.stringify({ acted: 'looking at button "Save"', point: { x: 120, y: 80 }, success: true })
          : // `hit` is the page's witness that the real pointerdown arrived.
            JSON.stringify({ elements: [], hit: { tag: 'BUTTON', trusted: true }, success: true })
      })
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    return send
  }

  const sentTypes = (send: ReturnType<typeof vi.fn>) => send.mock.calls.map(([event]) => event.type)

  it('clicks with real input, walking the pointer to where the page said', async () => {
    const send = withDrivenPane()

    const result = await actOnActivePreview({ kind: 'click', ref: '@e1' })
    const types = sentTypes(send)

    // Stepped rather than teleported: a page learns it is hovered from a stream
    // of moves, and one jump to the target skips everything in between.
    expect(types.filter(type => type === 'mouseMove').length).toBeGreaterThan(1)
    expect(types).toContain('mouseDown')
    expect(types).toContain('mouseUp')
    expect(send.mock.calls.map(([event]) => event).find(event => event.type === 'mouseDown')).toMatchObject({
      x: 120,
      y: 80
    })
    expect(result.acted).toBe('clicked button "Save"')
  })

  /** A driven pane whose post-click focus probe can be answered independently of
   *  the locate and the read-back. The probe is how a type learns whether the
   *  located editable actually became document.activeElement. */
  type SentKey = { keyCode?: string; type: string }

  const withTypedPane = (
    focus: { focused: boolean; tag?: string },
    onSend?: (event: SentKey) => void,
    located = 'TEXTAREA'
  ) => {
    const tabId = openBrowserTab()
    const send = vi.fn((event: SentKey) => onSend?.(event))

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        if (code.includes('hermes-focus-probe')) {
          return JSON.stringify({ focused: focus.focused, success: true, tag: focus.tag ?? 'BODY' })
        }

        return code.includes('"kind":"locate"')
          ? JSON.stringify({
              acted: 'looking at textbox "Comment"',
              point: { x: 40, y: 20 },
              success: true,
              tag: located,
              typable: true
            })
          : JSON.stringify({ elements: [], hit: { tag: 'TEXTAREA', trusted: true }, success: true })
      })
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    return send
  }

  const keyEvents = (send: ReturnType<typeof vi.fn>) =>
    send.mock.calls
      .map(([event]) => event)
      .filter(event => event.type === 'keyDown' || event.type === 'char' || event.type === 'keyUp')

  it('stops keystrokes still queued when the type times out', async () => {
    const controller = new AbortController()

    const send = withTypedPane({ focused: true, tag: 'TEXTAREA' }, event => {
      if (event.type === 'char') {
        controller.abort('timeout')
      }
    })

    const result = await actOnActivePreview({ kind: 'type', ref: '@e1', text: 'abcdefghij' }, controller.signal)

    const chars = send.mock.calls
      .map(([event]) => event)
      .filter(event => event.type === 'char')
      .map(event => event.keyCode)

    expect(chars.length).toBeGreaterThan(0)
    expect(chars.length).toBeLessThan('abcdefghij'.length)
    expect(result.success).toBe(false)
    expect(result.error).toMatch(/timed out/i)
  })

  it('stops keystrokes still queued when the type is interrupted', async () => {
    const controller = new AbortController()

    const send = withTypedPane({ focused: true, tag: 'TEXTAREA' }, event => {
      if (event.type === 'char') {
        controller.abort('interrupted')
      }
    })

    const result = await actOnActivePreview({ kind: 'type', ref: '@e1', text: 'abcdefghij' }, controller.signal)
    const chars = send.mock.calls.map(([event]) => event).filter(event => event.type === 'char')

    expect(chars.length).toBeGreaterThan(0)
    expect(chars.length).toBeLessThan('abcdefghij'.length)
    expect(result.success).toBe(false)
    expect(result.error).toMatch(/interrupt/i)
  })

  it('sends Command+A on macOS and Control+A elsewhere for select-all', async () => {
    const pin = (platform: string, userAgent: string) => {
      Object.defineProperty(window.navigator, 'platform', { configurable: true, value: platform })
      Object.defineProperty(window.navigator, 'userAgent', { configurable: true, value: userAgent })
    }

    try {
      pin('MacIntel', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)')
      const mac = withDrivenPane()
      await actOnActivePreview({ kind: 'type', ref: '@e1', text: 'x' })
      expect(
        mac.mock.calls.map(([event]) => event).find(event => event.type === 'keyDown' && event.keyCode === 'a')
      ).toMatchObject({ modifiers: ['meta'] })

      pin('Win32', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')
      const win = withDrivenPane()
      await actOnActivePreview({ kind: 'type', ref: '@e1', text: 'x' })
      expect(
        win.mock.calls.map(([event]) => event).find(event => event.type === 'keyDown' && event.keyCode === 'a')
      ).toMatchObject({ modifiers: ['control'] })
    } finally {
      // jsdom's defaults; whatever suite runs next sees the host's real navigator.
      delete (window.navigator as { platform?: string }).platform
      Object.defineProperty(window.navigator, 'userAgent', {
        configurable: true,
        value: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) jsdom/vitest'
      })
    }
  })

  it('types by pressing keys, after selecting whatever the field held', async () => {
    const send = withDrivenPane()

    await actOnActivePreview({ kind: 'type', ref: '@e1', submit: true, text: 'hi' })

    const events = send.mock.calls.map(([event]) => event)
    const chars = events.filter(event => event.type === 'char').map(event => event.keyCode)

    // One click to focus, then select-all by keyboard — NOT the triple-click
    // this used to do. A triple-click is a pointer gesture, so it grabs the
    // paragraph under the cursor whenever the target turns out not to be a
    // field, and the agent was leaving pages with their body text highlighted.
    expect(events.filter(event => event.type === 'mouseDown').map(event => event.clickCount)).toEqual([1])
    // Select-all must use the OS's real chord — Cmd+A on macOS, Ctrl+A elsewhere.
    // Sending BOTH modifiers is not a chord any platform acts on, so the select
    // silently no-ops and typing APPENDS to the field (9.99 + "19.99" = corruption).
    expect(events.filter(event => event.type === 'keyDown' && event.keyCode === 'a')[0]).toMatchObject({
      modifiers: isMacPlatform() ? ['meta'] : ['control']
    })
    // The chord must not send a `char` phase, or select-all types a literal 'a'.
    expect(chars).toEqual(['h', 'i', 'Enter'])
  })

  /** A pane whose field STATE is scriptable, so the driver's verify-and-
   *  fallback clear logic can be exercised. `selectWorks` decides whether the
   *  select-all chord empties the field (a re-render that throws the selection
   *  away makes it false); `clearable` decides whether End/Backspace actually
   *  empties it (false models a field that keeps refilling). The field starts
   *  at `initial` chars. Every input event is recorded on `send`. */
  const withTypingPane = (opts: { initial: number; selectWorks: boolean; clearable: boolean }) => {
    const tabId = openBrowserTab()
    const send = vi.fn()
    let fieldLen = opts.initial

    const isSelectAll = (e: { type: string; keyCode: string; modifiers?: string[] }) =>
      e.type === 'keyDown' && e.keyCode === 'a' && !!e.modifiers?.length

    send.mockImplementation((e: { type: string; keyCode: string; modifiers?: string[] }) => {
      if (isSelectAll(e)) {
        if (opts.selectWorks && opts.clearable) {
          fieldLen = 0
        }

        return
      }

      if (e.type === 'keyDown' && e.keyCode === 'Backspace' && fieldLen > 0 && opts.clearable) {
        fieldLen--
      }
    })

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('hermes-focus-probe')
          ? JSON.stringify({ focused: true, success: true, tag: 'INPUT' })
          : code.includes('document.activeElement')
            ? JSON.stringify({ success: true, field: true, len: fieldLen })
            : code.includes('"kind":"locate"')
              ? JSON.stringify({
                  acted: 'looking at textbox "Price"',
                  point: { x: 120, y: 80 },
                  success: true,
                  tag: 'INPUT',
                  typable: true
                })
              : JSON.stringify({ elements: [], hit: { tag: 'INPUT', trusted: true }, success: true })
      )
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    return send
  }

  const charKeys = (send: ReturnType<typeof vi.fn>) =>
    send.mock.calls
      .map(([e]) => e)
      .filter((e: { type: string }) => e.type === 'char')
      .map((e: { keyCode: string }) => e.keyCode)

  const keyDowns = (send: ReturnType<typeof vi.fn>) =>
    send.mock.calls
      .map(([e]) => e)
      .filter((e: { type: string }) => e.type === 'keyDown')
      .map((e: { keyCode: string }) => e.keyCode)

  it.each([
    ['LF', 'alpha\n\nbeta'],
    ['CRLF', 'alpha\r\n\r\nbeta'],
    ['CR', 'alpha\r\rbeta']
  ])('types %s line breaks into a textarea with no key press a chat box could send on', async (_, text) => {
    const send = withTypedPane({ focused: true, tag: 'TEXTAREA' })

    expect(await actOnActivePreview({ kind: 'type', selector: '#test', text })).toMatchObject({ success: true })
    expect(charKeys(send).join('')).toBe('alpha\r\rbeta')
    expect(keyDowns(send).filter(key => key.length > 1 || key < ' ')).toEqual([])
  })

  it('breaks the line in a rich editor with Shift+Enter, never a bare Enter', async () => {
    const send = withTypedPane({ focused: true, tag: 'DIV' }, undefined, 'DIV')

    await actOnActivePreview({ kind: 'type', selector: '#test', text: 'one\r\ntwo' })

    const enters = send.mock.calls.map(([event]) => event).filter(event => event.keyCode === 'Enter')

    expect(enters.map(event => event.type)).toEqual(['keyDown', 'char', 'keyUp'])
    expect(enters.every(event => (event as { modifiers?: string[] }).modifiers?.join() === 'shift')).toBe(true)
  })

  it('sends a line break to a single-line input as it always did', async () => {
    const send = withTypedPane({ focused: true, tag: 'INPUT' }, undefined, 'INPUT')

    await actOnActivePreview({ kind: 'type', selector: '#test', text: '1\n2' })

    expect(charKeys(send)).toEqual(['1', '\n', '2'])
  })

  it('verifies the select emptied the field before typing (select works)', async () => {
    const send = withTypingPane({ initial: 4, selectWorks: true, clearable: true })

    await actOnActivePreview({ kind: 'type', ref: '@e1', text: 'hi' })
    const keys = keyDowns(send)

    // Select-all cleared it on the first pass (len read back as 0) — no End or
    // Backspace fallback should fire, and the typed chars should just land.
    expect(keys).not.toContain('End')
    expect(keys).not.toContain('Backspace')
    expect(charKeys(send)).toEqual(['h', 'i'])
  })

  it('falls back to End+Backspace when a re-render throws the select away', async () => {
    const send = withTypingPane({ initial: 4, selectWorks: false, clearable: true })

    await actOnActivePreview({ kind: 'type', ref: '@e1', text: 'hi' })
    const keys = keyDowns(send)

    // select-all did nothing (the page replaced the node), so the driver must
    // End + Backspace the whole old value (4 chars) before typing — and never
    // append onto stale content.
    expect(keys.filter(k => k === 'Backspace').length).toBeGreaterThanOrEqual(4)
    expect(charKeys(send)).toEqual(['h', 'i'])
  })

  it('fails the action instead of typing when the field keeps refilling AND direct-set also fails', async () => {
    const tabId = openBrowserTab()
    const send = vi.fn()

    // Every read reports the field as non-empty (it never clears), and the
    // direct-set fallback reports failure too — so the action must hard-stop.
    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('"kind":"locate"')
          ? JSON.stringify({
              acted: 'looking at textbox "Price"',
              point: { x: 120, y: 80 },
              success: true,
              typable: true
            })
          : code.includes('getOwnPropertyDescriptor') // direct-set also fails
            ? JSON.stringify({ success: false, error: 'mask refuses' })
            : code.includes('document.activeElement')
              ? JSON.stringify({ success: true, field: true, len: 6 })
              : JSON.stringify({ elements: [], hit: { tag: 'INPUT', trusted: true }, success: true })
      )
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    const result = await actOnActivePreview({ kind: 'type', ref: '@e1', text: 'hi' })

    // Nothing can clear it and the fallback failed, so nothing may be typed.
    expect(result.success).toBe(false)
    expect(charKeys(send)).not.toContain('h')
  })

  it('falls back to a direct DOM value-set when real keys cannot clear a masked field', async () => {
    const tabId = openBrowserTab()
    const send = vi.fn()

    cleanups.push(
      registerPreviewScriptRunner(
        tabId,
        async code =>
          code.includes('hermes-focus-probe')
            ? JSON.stringify({ focused: true, success: true, tag: 'INPUT' })
            : code.includes('"kind":"locate"')
              ? JSON.stringify({
                  acted: 'looking at textbox "Price"',
                  point: { x: 120, y: 80 },
                  success: true,
                  typable: true
                })
              : !code.includes('__hermesAct') && code.includes('getOwnPropertyDescriptor')
                ? JSON.stringify({ success: true }) // the direct-set fallback succeeded (no preamble)
                : !code.includes('__hermesAct') && code.includes('document.activeElement')
                  ? JSON.stringify({ success: true, field: true, len: 4 }) // field-state read
                  : JSON.stringify({ elements: [], hit: { tag: 'INPUT', trusted: true }, success: true }) // finish trip
      )
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    const result = await actOnActivePreview({ kind: 'type', ref: '@e1', text: '19.99' })

    // Real keystrokes couldn't clear the mask, but the direct-set fallback
    // committed the value, so the action reports success without typing chars.
    expect(result.success).toBe(true)
    expect(charKeys(send)).not.toContain('1')
  })

  it('hovers by walking the pointer over and leaving it there', async () => {
    const send = withDrivenPane()

    const result = await actOnActivePreview({ kind: 'hover', ref: '@e1' })
    const types = sentTypes(send)

    expect(types).toContain('mouseMove')
    // The whole request is "be on it" — a click here would open the dropdown the
    // agent was trying to reveal, or worse, activate it.
    expect(types).not.toContain('mouseDown')
    expect(result.acted).toBe('hovered over button "Save"')
  })

  // The witness only speaks for verbs that put the button down. Demanding one
  // from a key press reported every press as a failure.
  it('does not expect a click witness from a verb that never clicks', async () => {
    const tabId = openBrowserTab()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('"kind":"locate"')
          ? JSON.stringify({ acted: 'looking at textbox "Search"', point: { x: 40, y: 20 }, success: true })
          : JSON.stringify({ elements: [], hit: null, success: true })
      )
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send: vi.fn() }))

    for (const action of [
      { key: 'Escape', kind: 'press', ref: '@e1' },
      { kind: 'hover', ref: '@e1' }
    ]) {
      expect(await actOnActivePreview(action)).toMatchObject({ success: true })
    }
  })

  it('scrolls by wheeling for real, not by scripting the page', async () => {
    const tabId = openBrowserTab()
    const send = vi.fn()
    let scripted = false

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        scripted ||= code.includes('"kind":"scroll"')

        return code.includes('scrollHeight')
          ? JSON.stringify({ page: 700, point: { x: 500, y: 400 }, span: 4_000, success: true })
          : JSON.stringify({ elements: [], success: true })
      })
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    await actOnActivePreview({ kind: 'scroll' })

    const wheels = send.mock.calls.map(([event]) => event).filter(event => event.type === 'mouseWheel')

    // A stream of notches, not one delta: scroll-linked headers and lazy loaders
    // only react to the events, so a scripted scrollBy leaves them asleep.
    expect(wheels.length).toBeGreaterThan(1)
    // Electron's wheel delta is wheelDelta-signed, so scrolling DOWN is negative.
    expect(wheels.every(event => event.deltaY < 0)).toBe(true)
    expect(scripted).toBe(false)
  })

  /** A page owned by chat `sessionId`, whose target and scroll anchor sit at `point`. */
  const withChatPage = (sessionId: string, point: { x: number; y: number }) => {
    openPreview(urlTarget(`https://${sessionId}.example`), sessionId)
    const tabId = $previewTabs.get().find(tab => tab.sessionId === sessionId)!.id
    const focus = vi.fn()
    const send = vi.fn()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        if (code.includes('scrollHeight')) {
          return JSON.stringify({ page: 700, point, span: 4_000, success: true })
        }

        return code.includes('"kind":"locate"')
          ? JSON.stringify({ acted: 'looking at button "Save"', point, success: true, tag: 'INPUT' })
          : JSON.stringify({ elements: [], hit: { tag: 'BUTTON', trusted: true }, success: true })
      }),
      registerPreviewInput(tabId, { focus, send })
    )

    return {
      act: (action: Parameters<typeof actOnActivePreview>[0]) =>
        actOnActivePreview(action, undefined, { runtimeId: `rt-${sessionId}`, sessionId }),
      focus,
      sent: (type: string) => send.mock.calls.map(([event]) => event).filter(event => event.type === type)
    }
  }

  it('keeps one pointer per page while two chats act at the same time', async () => {
    const a = withChatPage('chat-a', { x: 10, y: 20 })
    const b = withChatPage('chat-b', { x: 700, y: 500 })

    await a.act({ kind: 'hover', ref: '@e1' })
    await Promise.all([a.act({ kind: 'scroll' }), b.act({ kind: 'hover', ref: '@e1' })])
    const wheels = a.sent('mouseWheel')
    expect(wheels.length).toBeGreaterThan(1)
    expect(wheels.filter(event => event.x !== 10 || event.y !== 20)).toEqual([])

    // A page nobody has pointed at yet scrolls over its own anchor, not over a spot from another page.
    const c = withChatPage('chat-c', { x: 300, y: 200 })
    await c.act({ kind: 'scroll' })
    expect(c.sent('mouseWheel')[0]).toMatchObject({ x: 300, y: 200 })
  })

  it.each([
    { left: true, name: 'its own chat leaves the front while the page wakes', stage: 'wake' },
    { left: true, name: 'its own chat leaves the front while the button is looked up', stage: 'locate' },
    { left: true, name: 'its own chat leaves the front and the page is unpinned', stage: 'locate', unpin: true },
    { left: false, name: 'the page is unpinned', stage: 'locate', unpin: true }
  ])("stops on another chat's pinned page when $name", async ({ left, stage, unpin }) => {
    const pinned = withChatPage('chat-a', { x: 10, y: 20 })
    const tabId = $previewTabs.get().find(tab => tab.sessionId === 'chat-a')!.id
    setPreviewTabPinned(tabId, true)
    const seen: string[] = []
    let inFront = true
    const guestTab = {
      runtimeId: 'rt-chat-b',
      sessionId: 'chat-b',
      get ownOnly() {
        return !inFront
      }
    }

    const reach = (now: string) => {
      if (now === stage) {
        inFront = !left

        if (unpin) {
          setPreviewTabPinned(tabId, false)
        }
      }
    }

    const runner: PreviewScriptRunner = async code => {
      const now = code.includes('"kind":"locate"') ? 'locate' : 'other'
      seen.push(now)
      reach(now)

      return JSON.stringify({ acted: 'looking at button "Save"', point: { x: 10, y: 20 }, success: true })
    }

    runner.withActivity = async operation => {
      reach('wake')

      return operation()
    }

    cleanups.push(registerPreviewScriptRunner(tabId, runner))

    const result = await actOnActivePreview({ kind: 'click', ref: '@e1' }, undefined, guestTab)
    expect(result.success).toBe(false)
    expect(result.error).toContain('another chat')
    expect(pinned.sent('mouseMove')).toEqual([])
    expect(pinned.sent('mouseDown')).toEqual([])
    expect(seen).toEqual(stage === 'wake' ? [] : ['locate'])
  })

  it('finishes on its own page when its chat leaves the front half way', async () => {
    const own = withChatPage('chat-b', { x: 10, y: 20 })
    let asked = 0
    const owner = {
      runtimeId: 'rt-chat-b',
      sessionId: 'chat-b',
      get ownOnly() {
        return asked++ > 0
      }
    }

    expect(await actOnActivePreview({ kind: 'click', ref: '@e1' }, undefined, owner)).toMatchObject({ success: true })
    expect(own.sent('mouseDown')).toHaveLength(1)
  })

  it("finishes on a new chat's page when the chat gets its id half way", async () => {
    openPreview(urlTarget('https://new.example'), null, 'rt-new')
    const tabId = $previewTabs.get()[0]!.id
    const send = vi.fn()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        adoptPendingRuntimeTabs('rt-new', 'chat-new')

        return code.includes('"kind":"locate"')
          ? JSON.stringify({ acted: 'looking at button "Save"', point: { x: 10, y: 20 }, success: true })
          : JSON.stringify({ elements: [], hit: { tag: 'BUTTON', trusted: true }, success: true })
      }),
      registerPreviewInput(tabId, { focus: vi.fn(), send })
    )

    const owner = { ownOnly: true, runtimeId: 'rt-new', sessionId: null }
    expect(await actOnActivePreview({ kind: 'click', ref: '@e1' }, undefined, owner)).toMatchObject({ success: true })
    expect($previewTabs.get()[0]!.sessionId).toBe('chat-new')
    expect(send.mock.calls.filter(([event]) => event.type === 'mouseDown')).toHaveLength(1)
  })

  it('takes the keyboard for the page only while its chat is in front', async () => {
    const page = withChatPage('chat-a', { x: 10, y: 20 })
    const press = { key: 'Enter', kind: 'press', ref: '@e1' }

    try {
      $selectedStoredSessionId.set('chat-front')
      expect(await page.act(press)).toMatchObject({ success: true })
      expect(page.sent('keyDown')).toHaveLength(1)
      expect(page.focus).not.toHaveBeenCalled()

      $selectedStoredSessionId.set('chat-a')
      await page.act(press)
      expect(page.focus).toHaveBeenCalledTimes(1)
    } finally {
      $selectedStoredSessionId.set(null)
    }
  })

  it('says so plainly when the page has nothing to scroll', async () => {
    const tabId = openBrowserTab()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async () =>
        JSON.stringify({ page: 700, point: { x: 500, y: 400 }, span: 0, success: true })
      )
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send: vi.fn() }))

    expect(await actOnActivePreview({ kind: 'scroll' })).toMatchObject({
      note: expect.stringContaining('nothing to scroll')
    })
  })

  it('fails loudly when the pointer input never reaches the page', async () => {
    const tabId = openBrowserTab()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('"kind":"locate"')
          ? JSON.stringify({ acted: 'looking at button "Save"', point: { x: 12, y: 8 }, success: true })
          : JSON.stringify({ elements: [], hit: null, success: true })
      )
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send: vi.fn() }))

    const result = await actOnActivePreview({ kind: 'click', ref: '@e1' })

    // Everything else about this action travels on the script channel and would
    // report success whether or not a single event landed.
    expect(result.success).toBe(false)
    expect(result.error).toContain('never reached the page')
  })

  it.each([false, true])('distinguishes a lost click from a replaced document (navigated=%s)', async navigated => {
    const frames = [document.createElement('iframe'), document.createElement('iframe')]
    frames.forEach(frame => document.body.append(frame))
    let page = frames[0].contentWindow!
    page.document.body.innerHTML = '<button id="go">Continue</button>'
    page.document.getElementById('go')!.getBoundingClientRect = () => new DOMRect(20, 20, 80, 24)
    const tabId = openBrowserTab()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        new Function('window', 'document', 'return ' + code)(page, page.document)
      ),
      registerPreviewInput(tabId, {
        focus: vi.fn(),
        send: event => {
          // A completed navigation replaces the whole document even on a same-URL reload.
          if (navigated && event.type === 'mouseUp') {
            page = frames[1].contentWindow!
          }
        }
      })
    )

    try {
      const result = await actOnActivePreview({ kind: 'click', selector: '#go' })

      expect(result.success).toBe(navigated)
      if (navigated) {
        expect(result.error).toBeUndefined()
        expect(result.note).toContain('navigated')
      } else {
        expect(result.error).toContain('never reached the page')
      }
    } finally {
      frames.forEach(frame => frame.remove())
    }
  })

  it('waits for the page a click opened and names its address', async () => {
    const tabId = openBrowserTab()
    let page = 'https://example.com/list'

    cleanups.push(
      registerPreviewScriptRunner(tabId, code => {
        if (code.includes('"kind":"locate"')) {
          return Promise.resolve(JSON.stringify({ acted: 'a "Go"', point: { x: 9, y: 9 }, success: true, url: page }))
        }

        // The page being left never answers; the one that opened knows nothing of the click.
        return page.endsWith('/item')
          ? Promise.resolve(JSON.stringify({ elements: [], hit: null, success: true, url: page }))
          : new Promise(() => {})
      }),
      registerPreviewInput(tabId, {
        focus: vi.fn(),
        send: event => {
          if (event.type === 'mouseUp') {
            invalidatePreviewScriptRunner(tabId, 'https://example.com/item')
            setTimeout(() => {
              page = 'https://example.com/item'
              markPreviewDocumentReady(tabId)
            }, 400)
          }
        }
      })
    )

    const result = await actOnActivePreview({ kind: 'click', ref: '@e1' })

    expect(result).toMatchObject({ success: true, url: 'https://example.com/item' })
    expect(result.note).toContain('navigated to https://example.com/item')
  })

  it('lists the page in full when it opened during the first look at it', async () => {
    const elements = [{ label: 'Save', ref: 'btn-save', role: 'button' }]
    const tabId = openBrowserTab()
    let looks = 0

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        // The page runs the first look once it is there, after the app stopped
        // listening for it, so every later one is a delta unless asked in full.
        if (looks++ === 0) {
          invalidatePreviewScriptRunner(tabId, 'https://example.com/slow')
          markPreviewDocumentReady(tabId)

          return new Promise(() => {})
        }

        const answer = /full"?: ?true/.test(code) ? { elements } : { delta: { same: 1 } }

        return JSON.stringify({ ...answer, success: true, url: 'https://example.com/slow' })
      })
    )

    expect(await actOnActivePreview({ kind: 'elements' })).toMatchObject({ elements, success: true })
  })

  it.each([
    ['a scroll to the end', { kind: 'scroll', to: 'bottom' as const }],
    ['a dropdown choice', { kind: 'type', ref: 'sel', text: 'Canada' }]
  ])('does not call %s done when the page changed before it ran', async (_, action) => {
    const elements = [{ label: 'Next', ref: 'btn-next', role: 'button' }]
    const tabId = openBrowserTab()
    const sent: string[] = []

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        if (code.includes('"kind":"locate"')) {
          return JSON.stringify({ acted: 'x', point: { x: 1, y: 1 }, success: true, tag: 'SELECT', typable: false })
        }

        if (code.includes(`"kind":"${action.kind}"`)) {
          sent.push(code)
          invalidatePreviewScriptRunner(tabId, 'https://example.com/new')
          setTimeout(() => markPreviewDocumentReady(tabId), 50)

          return new Promise(() => {})
        }

        return JSON.stringify({ elements, success: true, url: 'https://example.com/new' })
      }),
      registerPreviewInput(tabId, { focus: vi.fn(), send: vi.fn() })
    )

    const result = await actOnActivePreview(action)

    expect(result).toMatchObject({ elements, success: false, url: 'https://example.com/new' })
    expect(result.error).toContain('changed before this ran')
    expect(result.acted).toBeUndefined()
    expect(sent).toHaveLength(1)
  })

  it('keeps an action done when the page it opened came after its answer', async () => {
    const tabId = openBrowserTab()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        if (code.includes('"kind":"scroll"')) {
          invalidatePreviewScriptRunner(tabId, 'https://example.com/ca')
          setTimeout(() => markPreviewDocumentReady(tabId), 50)

          return JSON.stringify({ acted: 'chose "Canada"', success: true })
        }

        return JSON.stringify({ elements: [], success: true, url: 'https://example.com/ca' })
      })
    )

    expect(await actOnActivePreview({ kind: 'scroll', to: 'bottom' })).toMatchObject({
      acted: 'chose "Canada"',
      note: expect.stringContaining('navigated to https://example.com/ca'),
      success: true
    })
  })

  it('answers for a click inside the time the gateway gives, however slow the page it opened', async () => {
    vi.useFakeTimers()
    const tabId = openBrowserTab()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        if (code.includes('"kind":"locate"')) {
          await new Promise(resolve => setTimeout(resolve, 3_000))

          return JSON.stringify({ acted: 'a "Go"', point: { x: 9, y: 9 }, success: true })
        }

        return new Promise(() => {})
      }),
      registerPreviewInput(tabId, {
        focus: vi.fn(),
        send: event => {
          if (event.type === 'mouseUp') {
            invalidatePreviewScriptRunner(tabId, 'https://example.com/slow')
            setTimeout(() => markPreviewDocumentReady(tabId), 4_000)
          }
        }
      })
    )

    try {
      const settled = vi.fn()
      void actOnActivePreview({ kind: 'click', ref: '@e1' }).then(settled)
      await vi.advanceTimersByTimeAsync(9_000)

      expect(settled).toHaveBeenCalledOnce()
      expect(settled.mock.calls[0][0]).toMatchObject({ acted: 'clicked a "Go"', success: true })
      expect(settled.mock.calls[0][0].note).toMatch(/example\.com\/slow.*still loading.*[Dd]o not repeat/)
    } finally {
      vi.useRealTimers()
    }
  })

  it('types into a covered field that has the focus already', async () => {
    const tabId = openBrowserTab()
    const send = vi.fn()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('"kind":"locate"')
          ? JSON.stringify({ acted: 'x', blocked: 'is covered', point: { x: 1, y: 1 }, success: true, tag: 'INPUT' })
          : JSON.stringify({ focused: true, hit: null, success: true, tag: 'INPUT' })
      ),
      registerPreviewInput(tabId, { focus: vi.fn(), send })
    )

    expect(await actOnActivePreview({ kind: 'type', ref: '@e1', text: 'Hi' })).toMatchObject({ success: true })
    expect(charKeys(send).join('')).toBe('Hi')
    expect(sentTypes(send)).not.toContain('mouseDown')
  })

  it('takes a click that started a download for a click on a page that stayed', async () => {
    const tabId = openBrowserTab()
    const guest = new EventTarget()
    const url = 'https://example.com/list'

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('"kind":"locate"')
          ? JSON.stringify({ acted: 'a "Report"', point: { x: 9, y: 9 }, success: true, url })
          : JSON.stringify({ delta: {}, hit: { tag: 'A', trusted: true }, navigated: false, success: true, url })
      ),
      watchPreviewDocumentLifecycle(guest, tabId),
      registerPreviewInput(tabId, {
        focus: vi.fn(),
        send: event => {
          if (event.type === 'mouseUp') {
            guest.dispatchEvent(
              Object.assign(new Event('did-start-navigation'), { isMainFrame: true, url: `${url}.pdf` })
            )
            guest.dispatchEvent(new Event('did-stop-loading'))
          }
        }
      })
    )

    const result = await actOnActivePreview({ kind: 'click', ref: '@e1' })

    expect(result).toMatchObject({ delta: {}, success: true })
    expect(result.note).toBeUndefined()
  })

  it.each([
    ['click', false],
    ['type', false],
    ['press', true]
  ])('names what covers the target of a %s, and only a key press goes on', async (kind, success) => {
    const tabId = openBrowserTab()
    const send = vi.fn()

    const blocked = 'is covered by div "Cookie notice"'

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('"kind":"locate"')
          ? JSON.stringify({
              acted: 'looking at button "Pay"',
              blocked,
              point: { x: 9, y: 9 },
              success: true,
              tag: 'BUTTON'
            })
          : JSON.stringify({ elements: [], hit: { tag: 'DIV', trusted: true }, success: true })
      ),
      registerPreviewInput(tabId, { focus: vi.fn(), send })
    )

    const result = await actOnActivePreview({ key: 'Enter', kind, ref: '@e1', text: 'x' })

    expect(result.success).toBe(success)
    expect(sentTypes(send).includes('mouseDown')).toBe(false)

    if (!success) {
      expect(result.error).toContain(`button "Pay" ${blocked}, so nothing was`)
      expect(send).not.toHaveBeenCalled()
    }
  })

  it('fails without sending input when locating the target times out', async () => {
    vi.useFakeTimers()
    const send = vi.fn()
    const tabId = openBrowserTab()

    cleanups.push(registerPreviewScriptRunner(tabId, () => new Promise(() => {})))
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    try {
      const pending = actOnActivePreview({ kind: 'click', ref: '@e1' })
      await vi.advanceTimersByTimeAsync(8_000)
      const result = await pending

      expect(send).not.toHaveBeenCalled()
      expect(result.success).toBe(false)
      expect(result.error).toContain('no input was sent')
    } finally {
      vi.useRealTimers()
    }
  })

  it('says so when the overlay itself swallowed the click', async () => {
    const tabId = openBrowserTab()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('"kind":"locate"')
          ? JSON.stringify({ acted: 'looking at button "Save"', point: { x: 12, y: 8 }, success: true })
          : JSON.stringify({ elements: [], hit: { tag: 'HERMES-WATCH', trusted: true }, success: true })
      )
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send: vi.fn() }))

    expect((await actOnActivePreview({ kind: 'click', ref: '@e1' })).note).toContain('overlay intercepted')
  })

  it('falls back to scripted events when the pane exposes no input channel', async () => {
    let injected = ''

    withRunner(async code => {
      injected += code

      return JSON.stringify({ acted: 'clicked', success: true })
    })

    await actOnActivePreview({ kind: 'click', ref: '@e1' })

    // The engine acts in one trip and re-reads in the next, no locate handshake.
    expect(injected).toContain('"kind":"click"')
    expect(injected).not.toContain('"kind":"locate"')
  })

  it('routes history verbs to the pane instead of the guest page', async () => {
    const back = vi.fn()
    const runner = vi.fn()

    const tabId = openBrowserTab()
    cleanups.push(registerPreviewNav(tabId, { back, forward: vi.fn(), reload: vi.fn() }))
    cleanups.push(registerPreviewScriptRunner(tabId, runner))

    const result = await actOnActivePreview({ kind: 'back' })

    expect(back).toHaveBeenCalledOnce()
    expect(runner).not.toHaveBeenCalled()
    expect(result.success).toBe(true)
    expect(result.note).toContain('elements')
  })

  it('refuses to type when a real click leaves focus off the located field', async () => {
    document.body.innerHTML = '<textarea id="comment">old</textarea><button id="other">Other</button>'
    document.getElementById('other')!.focus()

    const rect = vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 40,
      height: 40,
      left: 0,
      right: 40,
      top: 0,
      width: 40,
      x: 0,
      y: 0,
      toJSON: () => ({})
    })

    const raf = vi.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => {
      callback(0)

      return 1
    })

    const send = vi.fn()
    const tabId = openBrowserTab()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        const raw = new Function('return ' + code)()

        return types.isPromise(raw) ? await raw : raw
      })
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#comment', text: 'hello' })

      expect(result.success).toBe(false)
      expect(result.error).toMatch(/not focused/i)
      expect(result.error).toMatch(/nothing typed/i)
      expect(keyEvents(send)).toEqual([])
      expect(document.activeElement).toBe(document.getElementById('other'))
    } finally {
      raf.mockRestore()
      rect.mockRestore()
      document.body.replaceChildren()
      delete (window as unknown as { __hermesActHolder?: unknown }).__hermesActHolder
    }
  })

  it('types into a field inside an open shadow root once the click focused it', async () => {
    document.body.innerHTML = '<shop-form></shop-form>'
    const root = document.querySelector('shop-form')!.attachShadow({ mode: 'open' })
    root.innerHTML = '<textarea id="comment"></textarea>'
    const field = root.querySelector('textarea')!

    const rect = vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 40,
      height: 40,
      left: 0,
      right: 40,
      top: 0,
      width: 40,
      x: 0,
      y: 0,
      toJSON: () => ({})
    })

    const raf = vi.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => {
      callback(0)

      return 1
    })

    // Stands in for Chromium: the real click focuses the field and is seen by
    // the page's pointerdown witness.
    const send = vi.fn((event: { type: string }) => {
      if (event.type === 'mouseDown') {
        field.focus()
        field.dispatchEvent(new Event('pointerdown', { bubbles: true, composed: true }))
      }
    })

    const tabId = openBrowserTab()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        const raw = new Function('return ' + code)()

        return types.isPromise(raw) ? await raw : raw
      })
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#comment', text: 'hi' })

      expect(result.success).toBe(true)
      expect(keyEvents(send).filter(event => event.type === 'char')).toHaveLength(2)
    } finally {
      raf.mockRestore()
      rect.mockRestore()
      document.body.replaceChildren()
      delete (window as unknown as { __hermesActHolder?: unknown }).__hermesActHolder
    }
  })

  it('clicks into a field only after the keyboard focus it asked for has arrived in the page', async () => {
    document.body.innerHTML = '<input id="answer">'
    const field = document.getElementById('answer') as HTMLInputElement
    const rect = vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 40, 40))
    let arrived = false
    const hasFocus = vi.spyOn(document, 'hasFocus').mockImplementation(() => arrived)

    // Chromium gives the focus to the page's top window a moment after it was
    // asked to, and takes it off a field in a frame that a click got it to.
    const focus = vi.fn(() => {
      setTimeout(() => (arrived = true), 60)

      return true
    })

    const send = vi.fn((event: { type: string }) => {
      if (event.type === 'mouseDown') {
        field.dispatchEvent(new Event('pointerdown', { bubbles: true }))
        field.focus()

        if (!arrived) {
          field.blur()
        }
      }
    })

    const tabId = openBrowserTab()
    cleanups.push(registerPreviewScriptRunner(tabId, async code => await new Function('return ' + code)()))
    cleanups.push(registerPreviewInput(tabId, { focus, send }))

    try {
      expect(await actOnActivePreview({ kind: 'type', selector: '#answer', text: 'hi' })).toMatchObject({ success: true })

      // A key press is not preceded by a click: the field gets the focus back.
      arrived = false
      focus.mockImplementationOnce(() => {
        field.blur()
        arrived = true

        return true
      })
      await actOnActivePreview({ key: 'Enter', kind: 'press', selector: '#answer' })
      expect(document.activeElement).toBe(field)
    } finally {
      hasFocus.mockRestore()
      rect.mockRestore()
      document.body.replaceChildren()
      delete (window as unknown as { __hermesActHolder?: unknown }).__hermesActHolder
    }
  })

  it.each([
    ['press', 'stop'],
    ['press', 'navigation'],
    ['type', 'stop'],
    ['type', 'navigation']
  ])('sends no input for %s after a %s during the wait for the focus', async (kind, what) => {
    const controller = new AbortController()
    const elements = [{ kind: 'link', label: 'New', ref: '@e9' }]
    const send = vi.fn()
    const tabId = openBrowserTab()
    cleanups.push(
      registerPreviewInput(tabId, { focus: () => true, send }),
      registerPreviewScriptRunner(tabId, async code => {
        if (code.includes('hermes-focus-arrival')) {
          if (what === 'stop') {
            controller.abort('interrupted')
          } else {
            invalidatePreviewScriptRunner(tabId)
            markPreviewDocumentReady(tabId)
          }
        }

        return JSON.stringify({ acted: 'x', elements, focused: true, point: { x: 1, y: 1 }, success: true, tag: 'INPUT' })
      })
    )
    markPreviewDocumentReady(tabId)

    const result = await actOnActivePreview({ key: 'Enter', kind, ref: '@e1', text: 'hi' }, controller.signal)

    expect(send.mock.calls.map(([event]) => event.type).filter(type => type !== 'mouseMove')).toEqual([])
    expect(result.success).toBe(false)
    expect(result.error).toMatch(what === 'stop' ? /interrupted/ : /page changed/)
    expect(result.elements).toEqual(what === 'stop' ? undefined : elements)
  })

  it.each(['the page', 'a frame'])('leaves the focus where a widget in %s passed it on to', async where => {
    const rect = vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue(new DOMRect(0, 0, 40, 40))
    document.body.innerHTML = '<iframe></iframe>'
    const doc = where === 'the page' ? document : document.querySelector('iframe')!.contentDocument!
    ;(doc.defaultView as unknown as { Element: typeof Element }).Element.prototype.getBoundingClientRect =
      Element.prototype.getBoundingClientRect
    doc.body.innerHTML = '<div id="combo" role="combobox" tabindex="0"><input id="edit"></div>'
    const [combo, edit] = ['combo', 'edit'].map(id => doc.getElementById(id)!)
    const hasFocus = vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    let at: Element | null = null
    const tabId = openBrowserTab()
    cleanups.push(registerPreviewScriptRunner(tabId, async code => await new Function('return ' + code)()))
    cleanups.push(
      registerPreviewInput(tabId, {
        // The page hears of the focus only now, and passes it on after a redraw.
        focus: () => {
          setTimeout(() => edit.focus(), 10)

          return true
        },
        send: event => {
          at = event.type === 'keyDown' ? doc.activeElement : at
        }
      })
    )

    try {
      combo.focus()
      await actOnActivePreview({ key: 'Enter', kind: 'press', selector: '#combo' })
      expect(at).toBe(edit)
    } finally {
      hasFocus.mockRestore()
      rect.mockRestore()
      document.body.replaceChildren()
      delete (window as unknown as { __hermesActHolder?: unknown }).__hermesActHolder
    }
  })

  it('reports a hidden target as the problem, and the page as live, when it stays off-screen', async () => {
    document.body.innerHTML = '<button id="far">Far</button>'
    const rect = vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 5000,
      height: 40,
      left: 100,
      right: 140,
      top: 4960,
      width: 40,
      x: 100,
      y: 4960,
      toJSON: () => ({})
    })

    const raf = vi.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => {
      callback(0)

      return 1
    })

    const send = vi.fn()
    const tabId = openBrowserTab()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        const raw = new Function('return ' + code)()

        return types.isPromise(raw) ? await raw : raw
      })
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    try {
      const result = await actOnActivePreview({ kind: 'click', selector: '#far' })

      expect(result.success).toBe(false)
      expect(result.error).toContain('That target is hidden')
      // An agent driving this from a chat that is not on screen read the old
      // bare "still off-screen" as "the pane is parked" and gave up on a pane
      // that had just answered it. The error has to rule that out.
      expect(result.error).toContain('page itself is live and answering')
      expect(result.error).toContain('not the browser pane')
      expect(send).not.toHaveBeenCalled()
    } finally {
      raf.mockRestore()
      rect.mockRestore()
      document.body.replaceChildren()
      delete (window as unknown as { __hermesActHolder?: unknown }).__hermesActHolder
    }
  })

  it('reports history verbs with no pane to drive', async () => {
    expect((await actOnActivePreview({ kind: 'reload' })).error).toContain('desktop_preview')
  })

  const withPressedPane = (tag: string) => {
    const tabId = openBrowserTab()
    const send = vi.fn()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('"kind":"locate"')
          ? JSON.stringify({ acted: `looking at ${tag}`, point: { x: 8, y: 8 }, success: true, tag })
          : JSON.stringify({ elements: [], success: true })
      )
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    return send
  }

  it('refuses a printable press on body or html unless the caller opts into a shortcut', async () => {
    for (const tag of ['BODY', 'HTML']) {
      const send = withPressedPane(tag)
      const result = await actOnActivePreview({ key: 'x', kind: 'press', selector: tag.toLowerCase() })

      expect(result.success).toBe(false)
      expect(result.error).toMatch(/shortcut/i)
      expect(keyEvents(send)).toEqual([])
    }

    const opted = withPressedPane('BODY')

    const allowed = await actOnActivePreview({
      allowShortcut: true,
      key: 'x',
      kind: 'press',
      selector: 'body'
    })

    expect(allowed.success).toBe(true)
    expect(
      opted.mock.calls.map(([event]) => event).some(event => event.type === 'keyDown' && event.keyCode === 'x')
    ).toBe(true)
  })

  it('sends an arrow key as a key, never as text', async () => {
    const send = withPressedPane('INPUT')

    expect((await actOnActivePreview({ key: 'ArrowDown', kind: 'press', ref: 'inp-name' })).success).toBe(true)
    expect(keyEvents(send)).toEqual([
      { keyCode: 'Down', type: 'keyDown' },
      { keyCode: 'Down', type: 'keyUp' }
    ])

    // These do enter a character (a form submits on Enter), in any case.
    for (const key of ['Enter', 'enter', 'space', 'Plus', 'num1', 'numdec']) {
      send.mockClear()
      await actOnActivePreview({ key, kind: 'press', ref: 'inp-name' })
      expect(keyEvents(send)).toEqual(['keyDown', 'char', 'keyUp'].map(type => ({ keyCode: key, type })))
    }
  })

  it('chooses a dropdown option without clicking or typing at its menu', async () => {
    const tabId = openBrowserTab()
    const send = vi.fn()

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('"kind":"type"')
          ? JSON.stringify({ acted: 'chose "Canada" in select "Country"', success: true })
          : JSON.stringify({
              acted: 'looking at select "Country"',
              point: { x: 8, y: 8 },
              success: true,
              tag: 'SELECT',
              typable: false
            })
      )
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    const result = await actOnActivePreview({ kind: 'type', ref: 'sel-country', text: 'Canada' })

    expect(result).toMatchObject({ acted: 'chose "Canada" in select "Country"', success: true })
    expect(sentTypes(send).every(type => type === 'mouseMove')).toBe(true)
  })

  it('still presses a named key on body', async () => {
    const send = withPressedPane('BODY')

    const result = await actOnActivePreview({ key: 'Escape', kind: 'press', selector: 'body' })

    expect(result.success).toBe(true)
    expect(
      send.mock.calls.map(([event]) => event).some(event => event.type === 'keyDown' && event.keyCode === 'Escape')
    ).toBe(true)
  })

  /** A real text field keeps its length after select-all. The chord only
   *  highlights; Delete (or Backspace) is what removes the selection. */
  const withRealLengthPane = (initial: number) => {
    const tabId = openBrowserTab()
    const send = vi.fn()
    let fieldLen = initial
    let selected = false

    send.mockImplementation((e: { keyCode?: string; modifiers?: string[]; type: string }) => {
      if (e.type === 'keyDown' && e.keyCode === 'a' && !!e.modifiers?.length) {
        selected = fieldLen > 0

        return
      }

      if (e.type === 'keyDown' && e.keyCode === 'Delete' && selected) {
        fieldLen = 0
        selected = false

        return
      }

      if (e.type === 'keyDown' && e.keyCode === 'Backspace' && fieldLen > 0) {
        fieldLen -= 1
        selected = false

        return
      }

      if (e.type === 'char') {
        fieldLen = selected ? 1 : fieldLen + 1
        selected = false
      }
    })

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code =>
        code.includes('hermes-focus-probe')
          ? JSON.stringify({ focused: true, success: true, tag: 'INPUT' })
          : code.includes('document.activeElement')
            ? JSON.stringify({ success: true, field: true, len: fieldLen })
            : code.includes('"kind":"locate"')
              ? JSON.stringify({
                  acted: 'looking at textbox "Price"',
                  point: { x: 120, y: 80 },
                  success: true,
                  typable: true
                })
              : JSON.stringify({ elements: [], hit: { tag: 'INPUT', trusted: true }, success: true })
      )
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    return send
  }

  it('clears a normal field without one Backspace per character', async () => {
    const send = withRealLengthPane(40)

    const result = await actOnActivePreview({ kind: 'type', ref: '@e1', text: '' })
    const keys = keyDowns(send)

    expect(result.success).toBe(true)
    expect(keys.filter(key => key === 'Backspace')).toHaveLength(0)
  })

  const withLivePage = (html: string, opts: { selectWorks?: boolean } = {}) => {
    const selectWorks = opts.selectWorks !== false
    const editableDesc = Object.getOwnPropertyDescriptor(HTMLElement.prototype, 'isContentEditable')

    Object.defineProperty(HTMLElement.prototype, 'isContentEditable', {
      configurable: true,
      get() {
        const value = this.getAttribute('contenteditable')

        return value === '' || value === 'true' || value === 'plaintext-only'
      }
    })

    document.body.innerHTML = html

    const rect = vi.spyOn(Element.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 40,
      height: 40,
      left: 0,
      right: 40,
      top: 0,
      width: 40,
      x: 0,
      y: 0,
      toJSON: () => ({})
    })

    const raf = vi.spyOn(window, 'requestAnimationFrame').mockImplementation(callback => {
      callback(0)

      return 1
    })

    const send = vi.fn()
    const tabId = openBrowserTab()
    let selected = false
    let undoValue: string | null = null

    const activeEditable = () => {
      const el = document.activeElement as HTMLElement | null

      if (!el) {
        return null
      }

      if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.isContentEditable) {
        return el
      }

      return null
    }

    const readValue = (el: HTMLElement) =>
      el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' ? (el as HTMLInputElement).value : el.textContent || ''

    const writeValue = (el: HTMLElement, value: string) => {
      if (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA') {
        ;(el as HTMLInputElement).value = value
      } else {
        el.textContent = value
      }
    }

    const typeChar = (el: HTMLElement, key: string) => {
      undoValue = undoValue ?? readValue(el)
      const cellOnly = (el.tagName === 'TD' || el.getAttribute('role') === 'gridcell') && !el.isContentEditable
      const replace = selected || (cellOnly && readValue(el) !== '' && !el.dataset.typed)

      if (cellOnly) {
        el.dataset.typed = '1'
      }

      writeValue(el, (replace ? '' : readValue(el)) + key)
      selected = false
    }

    const applyKey = (e: { keyCode?: string; modifiers?: string[]; type: string }) => {
      const focused = document.activeElement as HTMLElement | null
      const el =
        activeEditable() ||
        (focused && (focused.tagName === 'TD' || focused.getAttribute('role') === 'gridcell') ? focused : null)

      if (!el) {
        return
      }

      if (e.type === 'keyDown' && e.modifiers?.length) {
        applyChord(el, e.keyCode)

        return
      }

      applyEditKey(el, e)
    }

    const applyChord = (el: HTMLElement, keyCode?: string) => {
      if (keyCode === 'z' && undoValue !== null) {
        writeValue(el, undoValue)
        undoValue = null

        return
      }

      selected = keyCode === 'a' ? selectWorks && readValue(el).length > 0 : false
    }

    const applyEditKey = (el: HTMLElement, e: { keyCode?: string; type: string }) => {
      const cell = el.tagName === 'TD' || el.getAttribute('role') === 'gridcell'

      if (e.type === 'keyDown' && e.keyCode === 'Delete' && (selected || cell)) {
        undoValue = undoValue ?? readValue(el)
        writeValue(el, '')
        selected = false
      } else if (e.type === 'keyDown' && e.keyCode === 'Backspace') {
        writeValue(el, selected ? '' : readValue(el).slice(0, -1))
        selected = false
      } else if (e.type === 'char' && e.keyCode) {
        typeChar(el, e.keyCode)
      }
    }

    send.mockImplementation((e: { keyCode?: string; modifiers?: string[]; type: string; x?: number; y?: number }) => {
      if (e.type !== 'mouseDown') {
        applyKey(e)

        return
      }

      const target =
        document.elementFromPoint?.(e.x ?? 0, e.y ?? 0) ||
        document.body.querySelector('[contenteditable], td, input, textarea')
      const node = target as HTMLElement | null

      node?.focus?.()
      node?.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, cancelable: true }))
      ;(window as unknown as { __hermesHit?: { tag: string; trusted: boolean } }).__hermesHit = {
        tag: node?.tagName || '?',
        trusted: true
      }
    })

    cleanups.push(
      registerPreviewScriptRunner(tabId, async code => {
        const raw = new Function('return ' + code)()

        return types.isPromise(raw) ? await raw : raw
      })
    )
    cleanups.push(registerPreviewInput(tabId, { focus: vi.fn(), send }))

    return {
      restore: () => {
        raf.mockRestore()
        rect.mockRestore()
        document.body.replaceChildren()
        delete (window as unknown as { __hermesActHolder?: unknown }).__hermesActHolder

        if (editableDesc) {
          Object.defineProperty(HTMLElement.prototype, 'isContentEditable', editableDesc)
        } else {
          delete (HTMLElement.prototype as { isContentEditable?: boolean }).isContentEditable
        }
      },
      send
    }
  }

  it('verifies a contenteditable was cleared before typing the replacement', async () => {
    // Select-all does not land, so a driver that does not read contenteditable
    // length trusts the chord and types onto the old text.
    const page = withLivePage('<div id="body" contenteditable="true" aria-label="Body">keep me</div>', {
      selectWorks: false
    })

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#body', text: 'new' })

      expect(document.getElementById('body')!.textContent).toBe('new')
      expect(result.success).toBe(true)
    } finally {
      page.restore()
    }
  })

  it('lets type replace a td or gridcell instead of refusing it', async () => {
    const page = withLivePage(
      '<table><tr><td id="qty" role="gridcell" aria-label="Qty" tabindex="0">12</td></tr></table>'
    )

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#qty', text: '15' })

      expect(result.error || '').not.toMatch(/not a text field/i)
      expect(result.success).toBe(true)
      expect(document.getElementById('qty')!.textContent).toBe('15')
    } finally {
      page.restore()
    }
  })

  it('refuses to type into a grid cell when the click focused another field', async () => {
    const page = withLivePage(
      '<table><tr><td id="qty" role="gridcell" aria-label="Qty" tabindex="0">12</td></tr></table>' +
        '<input id="other" value="secret-stay" />'
    )
    const other = document.getElementById('other') as HTMLInputElement

    page.send.mockImplementation((e: { type: string }) => {
      if (e.type === 'mouseDown') {
        other.focus()
        ;(window as unknown as { __hermesHit?: { tag: string; trusted: boolean } }).__hermesHit = {
          tag: 'TD',
          trusted: true
        }
      }
    })

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#qty', text: '15' })

      expect(result.success).toBe(false)
      expect(result.error).toMatch(/not focused|nothing typed/i)
      expect(other.value).toBe('secret-stay')
      expect(document.getElementById('qty')!.textContent).toBe('12')
      expect(keyDowns(page.send)).toEqual([])
    } finally {
      page.restore()
    }
  })

  it('types into a grid editor overlay only when it is tied to the aimed cell', async () => {
    const page = withLivePage(
      '<div class="ht-wrapper handsontable"><div class="ht_master handsontable"><table><tr>' +
        '<td id="qty" role="gridcell" aria-label="Qty" aria-selected="true" class="current">12</td>' +
        '</tr></table></div><div class="handsontableInputHolder"><textarea id="editor" class="handsontableInput"></textarea></div></div>'
    )
    const cell = document.getElementById('qty')!
    const editor = document.getElementById('editor') as HTMLTextAreaElement

    page.send.mockImplementation((e: { keyCode?: string; type: string }) => {
      if (e.type === 'mouseDown') {
        editor.focus()
        ;(window as unknown as { __hermesHit?: { tag: string; trusted: boolean } }).__hermesHit = {
          tag: 'TD',
          trusted: true
        }

        return
      }

      if (document.activeElement !== editor) {
        return
      }

      if (e.type === 'keyDown' && e.keyCode === 'Delete') {
        editor.value = ''
        cell.textContent = ''
      }
    })

    try {
      const tied = await actOnActivePreview({ kind: 'type', selector: '#qty', text: '' })

      expect(tied.success).toBe(true)
      expect(editor.value).toBe('')

      editor.value = 'keep'
      cell.setAttribute('aria-selected', 'false')
      cell.className = ''
      editor.value = 'keep'

      const untied = await actOnActivePreview({ kind: 'type', selector: '#qty', text: '15' })

      expect(untied.success).toBe(false)
      expect(editor.value).toBe('keep')
    } finally {
      page.restore()
    }
  })

  const selectAllSent = (send: ReturnType<typeof vi.fn>) =>
    send.mock.calls.some(
      ([event]) => event.type === 'keyDown' && event.keyCode === 'a' && Array.isArray(event.modifiers) && event.modifiers.length > 0
    )

  const cellText = (id: string) => document.getElementById(id)!.textContent

  /** A grid where Ctrl+A selects every cell and Delete then clears them all. */
  const withWipeGrid = () => {
    const page = withLivePage(
      '<table><tr>' +
        '<td id="a" role="gridcell" aria-label="A" tabindex="0">11</td>' +
        '<td id="b" role="gridcell" aria-label="B" tabindex="0">22</td>' +
        '</tr><tr>' +
        '<td id="c" role="gridcell" aria-label="C" tabindex="0">33</td>' +
        '<td id="d" role="gridcell" aria-label="D" tabindex="0">44</td>' +
        '</tr></table>'
    )
    let wipe = false
    const inner = page.send.getMockImplementation()!

    page.send.mockImplementation((event: { keyCode?: string; modifiers?: string[]; type: string }) => {
      const active = document.activeElement
      const editing =
        !!active &&
        (active.tagName === 'INPUT' || active.tagName === 'TEXTAREA' || (active as HTMLElement).isContentEditable)

      // Ctrl+A on a merely focused cell selects the whole grid. Inside an open
      // editor it only selects that editor's text.
      if (event.type === 'keyDown' && event.keyCode === 'a' && event.modifiers?.length && !editing) {
        wipe = true
      }

      if (event.type === 'keyDown' && event.keyCode === 'Delete' && wipe) {
        for (const id of ['a', 'b', 'c', 'd']) {
          document.getElementById(id)!.textContent = ''
        }

        wipe = false

        return
      }

      inner(event)
    })

    return page
  }

  it('never sends select-all to a focused grid cell that has no open editor', async () => {
    const page = withWipeGrid()

    try {
      await actOnActivePreview({ kind: 'type', selector: '#a', text: '15' })

      expect(selectAllSent(page.send)).toBe(false)
      expect(cellText('b')).toBe('22')
      expect(cellText('c')).toBe('33')
      expect(cellText('d')).toBe('44')
    } finally {
      page.restore()
    }
  })

  it('opens a grid editor with F2 and then replaces only that cell', async () => {
    const page = withWipeGrid()
    const cell = document.getElementById('a')!
    const inner = page.send.getMockImplementation()!

    page.send.mockImplementation((event: { keyCode?: string; type: string }) => {
      if (event.type === 'keyDown' && event.keyCode === 'F2') {
        const editor = document.createElement('input')
        editor.id = 'editor'
        editor.value = cell.textContent || ''
        cell.classList.add('ag-cell-inline-editing')
        cell.appendChild(editor)
        editor.focus()

        return
      }

      if (document.activeElement?.id === 'editor' && event.type === 'keyDown' && event.keyCode === 'Enter') {
        cell.textContent = (document.getElementById('editor') as HTMLInputElement).value

        return
      }

      inner(event)
    })

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#a', text: '15' })

      expect(keyDowns(page.send)).toContain('F2')
      expect(result.success).toBe(true)
      expect(cellText('a')).toBe('15')
      expect(cellText('b')).toBe('22')
      expect(cellText('c')).toBe('33')
    } finally {
      page.restore()
    }
  })

  it('clears one grid cell with Delete when F2 and double-click open no editor', async () => {
    const page = withWipeGrid()
    const inner = page.send.getMockImplementation()!

    page.send.mockImplementation((event: { keyCode?: string; type: string }) => {
      if (event.type === 'keyDown' && event.keyCode === 'Delete' && document.activeElement?.id === 'a') {
        document.getElementById('a')!.textContent = ''

        return
      }

      inner(event)
    })

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#a', text: '' })

      expect(selectAllSent(page.send)).toBe(false)
      expect(keyDowns(page.send)).toContain('F2')
      expect(keyDowns(page.send)).toContain('Delete')
      expect(result.success).toBe(true)
      expect(cellText('a')).toBe('')
      expect(cellText('b')).toBe('22')
      expect(cellText('d')).toBe('44')
    } finally {
      page.restore()
    }
  })

  it('types over one grid cell when no editor opens, without select-all', async () => {
    const page = withWipeGrid()
    const inner = page.send.getMockImplementation()!
    let started = false

    page.send.mockImplementation((event: { keyCode?: string; type: string }) => {
      if (event.type === 'char' && event.keyCode && document.activeElement?.id === 'a') {
        const cell = document.getElementById('a')!
        cell.textContent = (started ? cell.textContent || '' : '') + event.keyCode
        started = true

        return
      }

      inner(event)
    })

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#a', text: '15' })

      expect(selectAllSent(page.send)).toBe(false)
      expect(result.success).toBe(true)
      expect(cellText('a')).toBe('15')
      expect(cellText('b')).toBe('22')
      expect(cellText('c')).toBe('33')
    } finally {
      page.restore()
    }
  })

  it('does not treat a Handsontable hidden textarea as an open editor', async () => {
    const page = withLivePage(
      '<div class="ht-wrapper handsontable"><table><tr>' +
        '<td id="a" role="gridcell" class="current" aria-selected="true" tabindex="0">11</td>' +
        '<td id="b" role="gridcell" tabindex="0">22</td>' +
        '</tr></table>' +
        '<div class="handsontableInputHolder ht_editor_hidden" style="opacity:0">' +
        '<textarea class="handsontableInput"></textarea></div></div>'
    )
    const hidden = document.querySelector('textarea') as HTMLTextAreaElement
    let wipe = false

    page.send.mockImplementation((event: { keyCode?: string; modifiers?: string[]; type: string }) => {
      if (event.type === 'mouseDown') {
        hidden.focus()
        ;(window as unknown as { __hermesHit?: { tag: string; trusted: boolean } }).__hermesHit = {
          tag: 'TD',
          trusted: true
        }

        return
      }

      if (event.type === 'keyDown' && event.keyCode === 'a' && event.modifiers?.length) {
        wipe = true
      }

      if (event.type === 'keyDown' && event.keyCode === 'Delete' && wipe) {
        document.getElementById('a')!.textContent = ''
        document.getElementById('b')!.textContent = ''
      }
    })

    try {
      await actOnActivePreview({ kind: 'type', selector: '#a', text: '' })

      expect(selectAllSent(page.send)).toBe(false)
      expect(cellText('b')).toBe('22')
    } finally {
      page.restore()
    }
  })

  it('stops a cell edit when the action is aborted', async () => {
    const page = withWipeGrid()
    const controller = new AbortController()
    const inner = page.send.getMockImplementation()!

    page.send.mockImplementation((event: { keyCode?: string; type: string }) => {
      inner(event)

      if (event.type === 'keyDown' && event.keyCode === 'F2') {
        controller.abort('interrupted')
      }
    })

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#a', text: 'abcdef' }, controller.signal)

      expect(result.success).toBe(false)
      expect(result.error).toMatch(/interrupt/i)
      expect(charKeys(page.send)).toEqual([])
      expect(cellText('b')).toBe('22')
    } finally {
      page.restore()
    }
  })

  it('refuses undo when nothing was edited', async () => {
    const send = withDrivenPane()
    const result = await actOnActivePreview({ kind: 'undo' })

    expect(result.success).toBe(false)
    expect(result.error).toMatch(/nothing to undo/i)
    expect(keyDowns(send)).toEqual([])
  })

  it.each([
    ['input', '<input id="price" value="9.99" />', '#price', '12', '9.99'],
    ['textarea', '<textarea id="note">old note</textarea>', '#note', 'new note', 'old note'],
    ['contenteditable', '<div id="body" contenteditable="true">keep me</div>', '#body', 'new', 'keep me']
  ])('undo restores the previous %s value after a type', async (_kind, html, selector, next, previous) => {
    const page = withLivePage(html)

    try {
      expect((await actOnActivePreview({ kind: 'type', selector, text: next })).success).toBe(true)
      const undone = await actOnActivePreview({ kind: 'undo' })
      const el = document.querySelector(selector) as HTMLInputElement

      expect(undone.success).toBe(true)
      expect(el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' ? el.value : el.textContent).toBe(previous)
    } finally {
      page.restore()
    }
  })

  it('refuses undo when the field changed after the last edit', async () => {
    const page = withLivePage('<input id="price" value="9.99" />')

    try {
      expect((await actOnActivePreview({ kind: 'type', selector: '#price', text: '12' })).success).toBe(true)
      ;(document.getElementById('price') as HTMLInputElement).value = 'someone-else'
      const undone = await actOnActivePreview({ kind: 'undo' })

      expect(undone.success).toBe(false)
      expect(undone.error).toMatch(/later|changed after/i)
      expect((document.getElementById('price') as HTMLInputElement).value).toBe('someone-else')
      expect(page.send.mock.calls.some(([event]) => event.type === 'keyDown' && event.keyCode === 'z')).toBe(false)
    } finally {
      page.restore()
    }
  })

  it('stops undo when a step lands on a value that is not part of the last edit', async () => {
    const page = withLivePage('<input id="price" value="9.99" />')
    const inner = page.send.getMockImplementation()!

    page.send.mockImplementation((event: { keyCode?: string; modifiers?: string[]; type: string }) => {
      if (event.type === 'keyDown' && event.keyCode === 'z' && event.modifiers?.length) {
        ;(document.getElementById('price') as HTMLInputElement).value = 'older-edit'

        return
      }

      inner(event)
    })

    try {
      expect((await actOnActivePreview({ kind: 'type', selector: '#price', text: '12' })).success).toBe(true)
      const undone = await actOnActivePreview({ kind: 'undo' })

      expect(undone.success).toBe(false)
      expect(undone.error).toMatch(/not part of the last edit/i)
      expect(page.send.mock.calls.filter(([event]) => event.type === 'keyDown' && event.keyCode === 'z')).toHaveLength(1)
    } finally {
      page.restore()
    }
  })

  it('refuses undo on a secret field and never returns its value', async () => {
    const page = withLivePage('<input id="pw" type="password" value="Made-Up-Secret-123" />')

    try {
      const typed = await actOnActivePreview({ kind: 'type', selector: '#pw', text: 'Made-Up-Secret-456' })
      const undone = await actOnActivePreview({ kind: 'undo' })
      const blob = JSON.stringify({ typed, undone })

      expect(typed.success).toBe(true)
      expect(undone.success).toBe(false)
      expect(undone.error).toMatch(/secret/i)
      expect(blob).not.toContain('Made-Up-Secret')
      expect(page.send.mock.calls.some(([event]) => event.type === 'keyDown' && event.keyCode === 'z')).toBe(false)
    } finally {
      page.restore()
    }
  })

  it('sends Command+Z on macOS and Control+Z elsewhere for undo', async () => {
    const pin = (platform: string, userAgent: string) => {
      Object.defineProperty(window.navigator, 'platform', { configurable: true, value: platform })
      Object.defineProperty(window.navigator, 'userAgent', { configurable: true, value: userAgent })
    }

    try {
      pin('MacIntel', 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7)')
      const macPage = withLivePage('<input id="price" value="1" />')
      await actOnActivePreview({ kind: 'type', selector: '#price', text: '2' })
      await actOnActivePreview({ kind: 'undo' })
      expect(
        macPage.send.mock.calls.map(([event]) => event).find(event => event.type === 'keyDown' && event.keyCode === 'z')
      ).toMatchObject({ modifiers: ['meta'] })
      macPage.restore()

      pin('Win32', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')
      const winPage = withLivePage('<input id="price" value="1" />')
      await actOnActivePreview({ kind: 'type', selector: '#price', text: '2' })
      await actOnActivePreview({ kind: 'undo' })
      expect(
        winPage.send.mock.calls.map(([event]) => event).find(event => event.type === 'keyDown' && event.keyCode === 'z')
      ).toMatchObject({ modifiers: ['control'] })
      winPage.restore()
    } finally {
      delete (window.navigator as { platform?: string }).platform
      Object.defineProperty(window.navigator, 'userAgent', {
        configurable: true,
        value: 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) jsdom/vitest'
      })
    }
  })

  it('reports a grid that does not undo, and restores one that does', async () => {
    const page = withLivePage(
      '<table><tr><td id="qty" role="gridcell" aria-label="Qty" tabindex="0">12</td></tr></table>'
    )

    try {
      expect((await actOnActivePreview({ kind: 'type', selector: '#qty', text: '15' })).success).toBe(true)
      const undone = await actOnActivePreview({ kind: 'undo' })

      expect(undone.success).toBe(true)
      expect(document.getElementById('qty')!.textContent).toBe('12')
    } finally {
      page.restore()
    }

    const frozen = withLivePage(
      '<table><tr><td id="qty" role="gridcell" aria-label="Qty" tabindex="0">12</td></tr></table>'
    )
    frozen.send.mockImplementation((e: { type: string; keyCode?: string }) => {
      if (e.type === 'mouseDown') {
        document.getElementById('qty')!.focus()
        ;(window as unknown as { __hermesHit?: { tag: string; trusted: boolean } }).__hermesHit = {
          tag: 'TD',
          trusted: true
        }
      }

      if (e.type === 'char' && e.keyCode) {
        document.getElementById('qty')!.textContent = e.keyCode
      }
    })

    try {
      await actOnActivePreview({ kind: 'type', selector: '#qty', text: '9' })
      const refused = await actOnActivePreview({ kind: 'undo' })

      expect(refused.success).toBe(false)
      expect(refused.error).toMatch(/grid|did not restore/i)
    } finally {
      frozen.restore()
    }
  })

  it('refuses undo after the page navigates away from the last edit', async () => {
    const page = withLivePage('<input id="price" value="1" />')
    const nav = vi.fn()

    cleanups.push(registerPreviewNav($rightRailActiveTabId.get()!, { back: nav, forward: nav, reload: nav }))

    try {
      expect((await actOnActivePreview({ kind: 'type', selector: '#price', text: '2' })).success).toBe(true)
      await actOnActivePreview({ kind: 'reload' })
      const result = await actOnActivePreview({ kind: 'undo' })

      expect(result.success).toBe(false)
      expect(result.error).toMatch(/nothing to undo|navigated/i)
    } finally {
      page.restore()
    }
  })

  const withFormCell = () => {
    const page = withLivePage(
      '<form id="sheet"><table><tr>' +
        '<td id="qty" role="gridcell" aria-label="Qty"><input id="qty-input" value="12" /></td>' +
        '<td id="note" role="gridcell">keep</td>' +
        '</tr></table></form>'
    )
    let submits = 0
    document.getElementById('sheet')!.addEventListener('submit', event => {
      event.preventDefault()
      submits += 1
    })
    const inner = page.send.getMockImplementation()!

    page.send.mockImplementation((event: { keyCode?: string; type: string }) => {
      const field = document.getElementById('qty-input') as HTMLInputElement

      if (event.type === 'mouseDown') {
        field.focus()
        ;(window as unknown as { __hermesHit?: { tag: string; trusted: boolean } }).__hermesHit = {
          tag: 'TD',
          trusted: true
        }

        return
      }

      if (event.type === 'keyDown' && event.keyCode === 'Enter' && field.form) {
        field.form.requestSubmit()
      }

      inner(event)
    })

    return { page, submits: () => submits }
  }

  it('types into a form input inside a cell without submitting the form', async () => {
    const form = withFormCell()

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#qty', text: '15' })

      expect(form.submits()).toBe(0)
      expect(result.success).toBe(true)
      expect((document.getElementById('qty-input') as HTMLInputElement).value).toBe('15')
    } finally {
      form.page.restore()
    }
  })

  it('submits a form cell exactly once when submit is requested', async () => {
    const form = withFormCell()

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#qty', submit: true, text: '15' })

      expect(result.success).toBe(true)
      expect(form.submits()).toBe(1)
    } finally {
      form.page.restore()
    }
  })

  it('says the edit was sent when the grid formats the value it reads back', async () => {
    const page = withLivePage(
      '<table><tr><td id="qty" role="gridcell" aria-label="Qty" tabindex="0">12</td></tr></table>'
    )
    const inner = page.send.getMockImplementation()!

    page.send.mockImplementation((event: { keyCode?: string; type: string }) => {
      inner(event)

      if (event.type === 'char' && document.getElementById('qty')!.textContent === '99') {
        document.getElementById('qty')!.textContent = '$99.00'
      }
    })

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#qty', text: '99' })

      expect(result.success).toBe(false)
      expect(result.error).toMatch(/edit was sent/i)
      expect(result.error).toContain('$99.00')
    } finally {
      page.restore()
    }
  })

  it('says the edit was sent when a computed neighbour changes', async () => {
    const page = withLivePage(
      '<table><tr>' +
        '<td id="qty" role="gridcell" aria-label="Qty" tabindex="0">12</td>' +
        '<td id="total" role="gridcell">12</td>' +
        '</tr></table>'
    )
    const inner = page.send.getMockImplementation()!

    page.send.mockImplementation((event: { keyCode?: string; type: string }) => {
      inner(event)
      document.getElementById('total')!.textContent = document.getElementById('qty')!.textContent
    })

    try {
      const result = await actOnActivePreview({ kind: 'type', selector: '#qty', text: '15' })

      expect(document.getElementById('qty')!.textContent).toBe('15')
      expect(result.success).toBe(false)
      expect(result.error).toMatch(/edit was sent/i)
      expect(result.error).toMatch(/neighbour/i)
    } finally {
      page.restore()
    }
  })
})
