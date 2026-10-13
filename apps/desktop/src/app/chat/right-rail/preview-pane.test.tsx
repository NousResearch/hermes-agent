import { EditorView } from '@codemirror/view'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { onComposerAttachImagesRequest } from '@/app/chat/composer/focus'
import { PANE_HIDDEN_ATTR, PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { setTreePaneParked } from '@/components/pane-shell/tree/parked-panes'
import { $rightRailActiveTabId } from '@/store/layout'
import { $previewTabs, closeRightRail, openPreview, previewTabId } from '@/store/preview'
import { $connection, $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { PreviewTilePane } from './preview'
import { forgetPreviewConsole, previewConsoleState } from './preview-console-store'
import { activePreviewInput } from './preview-input'
import { activePreviewNav } from './preview-nav'
import { PreviewPane } from './preview-pane'
import { readActivePreview } from './preview-reader'
import { activePreviewScriptRunner } from './preview-script-runner'

// The consent dialog has its own test file and needs a QueryClientProvider;
// these tests exercise the pane's console/watch/webview wiring, not the
// prompt, so isolate it the way the pane's other collaborators are.
vi.mock('./real-profile-consent-dialog', () => ({
  RealProfileConsentDialog: () => null
}))

function stubPdfObjectUrls() {
  const NativeUrl = URL
  let objectUrlIndex = 0
  const createObjectURL = vi.fn((_blob: Blob) => `blob:pdf-preview-${(objectUrlIndex += 1)}`)
  const revokeObjectURL = vi.fn()

  class TestUrl extends NativeUrl {}

  Object.defineProperties(TestUrl, {
    createObjectURL: { configurable: true, value: createObjectURL },
    revokeObjectURL: { configurable: true, value: revokeObjectURL }
  })
  vi.stubGlobal('URL', TestUrl)

  return { createObjectURL, revokeObjectURL }
}

describe('PreviewPane console state', () => {
  beforeEach(() => {
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) =>
      window.setTimeout(() => callback(Date.now()), 0)
    )
    vi.stubGlobal('cancelAnimationFrame', (id: number) => window.clearTimeout(id))
  })

  afterEach(() => {
    cleanup()
    globalThis.document.documentElement.removeAttribute('data-hermes-desktop-host')
    $previewTabs.set([])
    $rightRailActiveTabId.set(null)
    $connection.set(null)
    $selectedStoredSessionId.set(null)
    $shellChoice.set(false)
    vi.unstubAllGlobals()
  })

  it('does not watch backend-only remote filesystem previews locally', async () => {
    const watchPreviewFile = vi.fn(async () => ({ id: 'watch-1', path: '/remote/file.txt' }))
    const onPreviewFileChanged = vi.fn(() => vi.fn())
    $connection.set({ mode: 'remote' } as never)
    vi.stubGlobal('window', {
      ...window,
      hermesDesktop: {
        onPreviewFileChanged,
        watchPreviewFile
      }
    })

    await act(async () => {
      render(
        <PreviewPane
          target={{
            kind: 'file',
            label: 'file.txt',
            path: '/remote/file.txt',
            previewKind: 'text',
            source: '/remote/file.txt',
            url: 'file:///remote/file.txt'
          }}
        />
      )
    })

    expect(watchPreviewFile).not.toHaveBeenCalled()
    expect(onPreviewFileChanged).not.toHaveBeenCalled()
  })

  // The console lives in the TAB's store (the toggles sit on the tab, not in the
  // titlebar), so a streamed log has to land in the store keyed by tabId — that
  // is what both the panel in the pane and the button on the tab read.
  it('streams console logs into the tab-keyed console store', async () => {
    const tabId = 'url:http://localhost:5174'

    forgetPreviewConsole(tabId)

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          tabId={tabId}
          target={{
            kind: 'url',
            label: 'Preview',
            source: 'http://localhost:5174',
            url: 'http://localhost:5174'
          }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview')

    expect(webview).toBeInstanceOf(HTMLElement)

    act(() => {
      webview?.dispatchEvent(
        Object.assign(new Event('console-message'), {
          level: 0,
          message: 'streamed log line',
          sourceId: 'http://localhost:5174/src/main.tsx'
        })
      )
    })

    expect(previewConsoleState(tabId).$logs.get().at(-1)?.message).toBe('streamed log line')

    forgetPreviewConsole(tabId)
  })

  it('scales console panel resize drag delta by Webapp CSS zoom', async () => {
    const tabId = 'url:http://localhost:5175'
    forgetPreviewConsole(tabId)
    const consoleState = previewConsoleState(tabId)
    consoleState.setHeight(180)
    consoleState.setOpen(true)
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')

    let rendered!: ReturnType<typeof render>

    try {
      await act(async () => {
        rendered = render(
          <PreviewPane
            tabId={tabId}
            target={{
              kind: 'url',
              label: 'Preview',
              source: 'http://localhost:5175',
              url: 'http://localhost:5175'
            }}
          />
        )
      })

      const separator = rendered.getByRole('separator')
      Object.defineProperty(separator, 'currentCSSZoom', { configurable: true, value: 1.25 })

      // Drag up -100 screen px = -80 CSS px -> 180 + 80 = 260 (not 280).
      fireEvent.pointerDown(separator, { button: 0, clientY: 500, pointerId: 1 })
      fireEvent.pointerMove(window, { clientY: 400, pointerId: 1 })
      fireEvent.pointerUp(window, { clientY: 400, pointerId: 1 })

      expect(consoleState.$height.get()).toBe(260)
    } finally {
      window.document.documentElement.style.removeProperty('--browser-ui-scale')
      forgetPreviewConsole(tabId)
    }
  })

  it.each([false, true])('keeps the browser iframe sandbox with V2=%s and gates its address bar', async simplified => {
    globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
    $shellChoice.set(simplified)

    const target = {
      kind: 'url' as const,
      label: 'Preview',
      source: 'https://example.com',
      url: 'https://example.com'
    }

    const tabId = 'url:https://example.com' as const

    $previewTabs.set([{ id: tabId, target }])
    $rightRailActiveTabId.set(tabId)

    const rendered = render(<PreviewPane tabId={tabId} target={target} />)

    const frame = rendered.container.querySelector('iframe')

    expect(frame).toBeInstanceOf(HTMLIFrameElement)
    expect(rendered.container.querySelector('webview')).toBeNull()
    const sandbox = new Set(frame!.getAttribute('sandbox')!.split(/\s+/))
    expect(sandbox.has('allow-forms')).toBe(true)
    expect(sandbox.has('allow-scripts')).toBe(true)
    expect(sandbox.has('allow-popups')).toBe(false)
    expect(sandbox.has('allow-popups-to-escape-sandbox')).toBe(false)
    expect(sandbox.has('allow-top-navigation')).toBe(false)
    expect(sandbox.has('allow-same-origin')).toBe(false)
    expect(frame?.getAttribute('allow')).toBe('fullscreen')
    expect(frame?.getAttribute('allow')).not.toMatch(/camera|clipboard|microphone/)
    expect(rendered.container.querySelector('[data-preview-browser]')).toBeNull()
    const address = rendered.queryByRole('textbox', { name: 'Address' })
    if (simplified) {
      expect(address).toBeTruthy()
      fireEvent.change(address!, { target: { value: 'javascript:alert(1)' } })
      fireEvent.keyDown(address!, { key: 'Enter' })
      expect(frame!.getAttribute('src')).toBe('https://example.com')
      fireEvent.change(address!, { target: { value: 'https://example.com/next' } })
      fireEvent.keyDown(address!, { key: 'Enter' })
      await waitFor(() => expect(frame!.getAttribute('src')).toBe('https://example.com/next'))
      expect(rendered.container.querySelector('iframe')).toBe(frame)
    } else {
      expect(address).toBeNull()
    }
    expect(rendered.queryByRole('button', { name: 'Back' })).toBeNull()
    expect(rendered.queryByRole('button', { name: /DevTools/i })).toBeNull()
    expect(rendered.queryByRole('button', { name: /console/i })).toBeNull()
    expect(activePreviewNav()).toBeNull()
    expect(activePreviewScriptRunner()).toBeNull()
    expect(activePreviewInput()).toBeNull()
    await expect(readActivePreview()).resolves.toMatchObject({
      text: '',
      url: 'https://example.com'
    })
  })

  it('reuses the browser iframe when a tab navigates to another target URL', () => {
    globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'

    const target = {
      kind: 'url' as const,
      label: 'Preview',
      source: 'https://example.com/one',
      url: 'https://example.com/one'
    }

    const rendered = render(<PreviewPane tabId="reuse-browser-frame" target={target} />)
    const frame = rendered.container.querySelector('iframe')!
    const sandbox = frame.getAttribute('sandbox')
    fireEvent.load(frame)

    rendered.rerender(
      <PreviewPane
        tabId="reuse-browser-frame"
        target={{ ...target, source: 'https://example.com/two', url: 'https://example.com/two' }}
      />
    )

    expect(rendered.container.querySelector('iframe')).toBe(frame)
    expect(frame.src).toBe('https://example.com/two')
    // Navigating never widens the sandbox the capability test above pins.
    expect(sandbox).toBeTruthy()
    expect(frame.getAttribute('sandbox')).toBe(sandbox)
    expect(rendered.container.querySelector('webview')).toBeNull()
  })

  it('keeps native guest input available while hidden without focusing the guest', () => {
    const target = {
      kind: 'url' as const,
      label: 'Preview',
      source: 'https://example.com',
      url: 'https://example.com'
    }

    const tabId = 'url:https://example.com' as const

    $previewTabs.set([{ id: tabId, target }])
    $rightRailActiveTabId.set(tabId)
    const rendered = render(<PreviewPane tabId={tabId} target={target} />)
    const webview = rendered.container.querySelector('webview') as HTMLElement
    const focus = vi.spyOn(webview, 'focus')
    const sendInputEvent = vi.fn()
    Object.assign(webview, { sendInputEvent })

    const input = activePreviewInput()!
    input.focus()
    expect(focus).toHaveBeenCalledOnce()
    focus.mockClear()

    rendered.container.setAttribute(PANE_HIDDEN_ATTR, '')
    expect(activePreviewInput()).toBe(input)
    input.focus()
    const event = { type: 'mouseMove' as const, x: 12, y: 34 }
    input.send(event)
    expect(focus).not.toHaveBeenCalled()
    expect(sendInputEvent).toHaveBeenCalledExactlyOnceWith(event)
    expect(rendered.container.querySelector('webview')).toBe(webview)

    rendered.container.removeAttribute(PANE_HIDDEN_ATTR)
    input.focus()
    expect(focus).toHaveBeenCalledOnce()
  })

  it('keeps the original URL available outside an embedded browser preview after loading', () => {
    globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
    const openPreviewInBrowser = vi.fn(async () => undefined)
    vi.stubGlobal('hermesDesktop', { openPreviewInBrowser })

    const target = {
      kind: 'url' as const,
      label: 'Preview',
      source: 'https://example.com/original',
      url: 'https://example.com/original'
    }

    const rendered = render(<PreviewPane embedded target={target} />)

    // Browsers also fire load when framing is denied. Recovery must stay
    // available without guessing whether the frame loaded successfully.
    fireEvent.load(rendered.container.querySelector('iframe')!)
    expect(openPreviewInBrowser).not.toHaveBeenCalled()

    fireEvent.click(rendered.getByRole('button', { name: 'Open in browser' }))
    expect(openPreviewInBrowser).toHaveBeenCalledExactlyOnceWith(target.url)

    const nextTarget = { ...target, source: 'https://example.org/next', url: 'https://example.org/next' }
    rendered.rerender(<PreviewPane embedded target={nextTarget} />)
    fireEvent.load(rendered.container.querySelector('iframe')!)
    expect(openPreviewInBrowser).toHaveBeenCalledTimes(1)

    fireEvent.click(rendered.getByRole('button', { name: 'Open in browser' }))
    expect(openPreviewInBrowser).toHaveBeenCalledTimes(2)
    expect(openPreviewInBrowser).toHaveBeenLastCalledWith(nextTarget.url)
  })

  // The bar is chrome for a LIVE page. A file peek, an artifact, and remote
  // HTML in a sandboxed iframe have no webview to navigate.
  it('shows the browser bar only for a live webview preview', async () => {
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
        />
      )
    })

    expect(rendered.queryByRole('textbox', { name: 'Address' })).not.toBeNull()

    await act(async () => {
      rendered.rerender(
        <PreviewPane
          target={{
            kind: 'file',
            label: 'notes.txt',
            path: '/tmp/notes.txt',
            previewKind: 'text',
            source: '/tmp/notes.txt',
            url: 'file:///tmp/notes.txt'
          }}
        />
      )
    })

    expect(rendered.queryByRole('textbox', { name: 'Address' })).toBeNull()
  })

  it('does not offer the URL-only pop-out action for a local HTML file', async () => {
    vi.stubGlobal('window', {
      ...window,
      hermesDesktop: {
        ...window.hermesDesktop,
        openBrowserWindow: vi.fn(async () => ({ ok: true }))
      }
    })

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          tabId="file:/tmp/report.html"
          target={{
            kind: 'file',
            label: 'report.html',
            path: '/tmp/report.html',
            previewKind: 'html',
            source: '/tmp/report.html',
            url: 'file:///tmp/report.html'
          }}
        />
      )
    })

    expect(rendered.getByRole('textbox', { name: 'Address' })).toBeTruthy()
    expect(rendered.queryByRole('button', { name: 'Pop out' })).toBeNull()
  })

  it('drives the webview from the bar and tracks its history', async () => {
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement & Record<string, unknown>
    const loadURL = vi.fn(async () => undefined)

    Object.assign(webview, {
      canGoBack: () => true,
      canGoForward: () => false,
      goBack: vi.fn(),
      loadURL
    })

    // Back is disabled until the webview reports history, and a navigation is
    // what makes it ask.
    expect((rendered.getByRole('button', { name: 'Back' }) as HTMLButtonElement).disabled).toBe(true)

    act(() => {
      webview.dispatchEvent(Object.assign(new Event('did-navigate'), { url: 'http://localhost:5174/two' }))
    })

    const back = rendered.getByRole('button', { name: 'Back' }) as HTMLButtonElement

    expect(back.disabled).toBe(false)
    fireEvent.click(back)
    expect(webview.goBack).toHaveBeenCalledOnce()

    const address = rendered.getByRole('textbox', { name: 'Address' }) as HTMLInputElement

    expect(address.value).toBe('http://localhost:5174/two')

    fireEvent.focus(address)
    fireEvent.change(address, { target: { value: 'localhost:4000/app' } })
    fireEvent.keyDown(address, { key: 'Enter' })

    // loadURL, not a `src` swap — re-entering the current address must reload.
    // Awaited: navigation first asks main whether the address needs a loopback
    // forward, so the load lands a microtask later.
    await waitFor(() => expect(loadURL).toHaveBeenCalledWith('http://localhost:4000/app'))
    expect(webview.getAttribute('src')).toBe('http://localhost:5174')
  })

  it('Escape goes back only when the webview has history', async () => {
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement & Record<string, unknown>
    const goBack = vi.fn()

    Object.assign(webview, { canGoBack: () => false, goBack, loadURL: vi.fn(async () => undefined) })

    // No history yet: Escape is not claimed (the pane does not fake a back).
    const pane = rendered.container.querySelector('aside') as HTMLElement

    fireEvent.keyDown(pane, { key: 'Escape' })
    expect(goBack).not.toHaveBeenCalled()

    // After an in-page navigation there is history: Escape drives it.
    Object.assign(webview, { canGoBack: () => true })

    fireEvent.keyDown(pane, { key: 'Escape' })
    expect(goBack).toHaveBeenCalledOnce()
  })

  it('Escape keeps its native meaning for editable surfaces inside the pane', async () => {
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement & Record<string, unknown>
    const goBack = vi.fn()

    Object.assign(webview, { canGoBack: () => true, goBack })

    // The browser bar's address input: Escape resets the draft (its own
    // handler), and must not ALSO navigate the webview back.
    const address = rendered.getByRole('textbox', { name: 'Address' }) as HTMLInputElement

    fireEvent.focus(address)
    fireEvent.keyDown(address, { key: 'Escape' })
    expect(goBack).not.toHaveBeenCalled()
  })

  // #120265: an external target.url change must steer the LIVE guest with
  // loadURL(), not destroy the webview and rebuild it (which dropped JS
  // state, cookies, form data, scroll, refs, and detached console/annotate).
  it('reuses the live webview guest when target.url changes instead of rebuilding it', async () => {
    const tabId = 'reuse-guest-tab'
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          tabId={tabId}
          target={{
            kind: 'url',
            label: 'Preview',
            source: 'http://localhost:5174/one',
            url: 'http://localhost:5174/one'
          }}
        />
      )
    })

    const first = rendered.container.querySelector('webview') as HTMLElement & Record<string, unknown>
    expect(first).toBeInstanceOf(HTMLElement)
    const loadURL = vi.fn(async () => undefined)
    Object.assign(first, { loadURL })

    await act(async () => {
      rendered.rerender(
        <PreviewPane
          tabId={tabId}
          target={{
            kind: 'url',
            label: 'Preview',
            source: 'http://localhost:5174/two',
            url: 'http://localhost:5174/two'
          }}
        />
      )
    })

    // Same guest node: JS state, cookies, form data, scroll, and refs survive.
    expect(rendered.container.querySelector('webview')).toBe(first)
    // Steered with loadURL, not a src swap or a rebuild.
    expect(loadURL).toHaveBeenCalledWith('http://localhost:5174/two')
    expect(rendered.container.querySelector('webview')?.getAttribute('src')).toBe('http://localhost:5174/one')
    expect((rendered.getByRole('textbox', { name: 'Address' }) as HTMLInputElement).value).toBe(
      'http://localhost:5174/two'
    )
  })

  // #167906: Electron's `<webview>` methods throw until the guest attaches,
  // and a throw inside an effect takes the whole tile to its error boundary.
  describe('before the guest attaches', () => {
    const UNATTACHED = new Error('The WebView must be attached to the DOM and the dom-ready event emitted')
    const at = (url: string) => ({ kind: 'url', label: 'Preview', source: url, url }) as const

    it('holds a steer until dom-ready and replays only the latest address', async () => {
      const rendered = render(<PreviewPane tabId="early-steer" target={at('https://example.com/one')} />)
      const webview = rendered.container.querySelector('webview') as HTMLElement
      const loaded: string[] = []
      let attached = false

      Object.assign(webview, {
        loadURL: (url: string) => {
          if (!attached) {
            throw UNATTACHED
          }

          loaded.push(url)

          return Promise.resolve()
        }
      })

      await act(async () => rendered.rerender(<PreviewPane tabId="early-steer" target={at('https://example.com/two')} />))
      await act(async () => rendered.rerender(<PreviewPane tabId="early-steer" target={at('https://example.com/three')} />))
      expect(loaded).toEqual([])

      attached = true
      act(() => void webview.dispatchEvent(new Event('dom-ready')))
      expect(loaded).toEqual(['https://example.com/three'])
    })

    it('waits for dom-ready to load only the last typed address without showing a load error', async () => {
      const rendered = render(<PreviewPane tabId="early-address" target={at('https://example.com/one')} />)
      const webview = rendered.container.querySelector('webview') as HTMLElement
      const address = rendered.getByRole('textbox', { name: 'Address' })
      Object.assign(webview, {
        loadURL: () => {
          throw UNATTACHED
        }
      })

      for (const value of ['https://example.com/two', 'https://example.com/three']) {
        await act(async () => {
          fireEvent.change(address, { target: { value } })
          fireEvent.keyDown(address, { key: 'Enter' })
        })
        expect(rendered.container.textContent).not.toContain(UNATTACHED.message)
        expect(webview.parentElement?.className).not.toContain('opacity-0')
      }

      const attachedLoad = vi.fn(async () => undefined)
      Object.assign(webview, { loadURL: attachedLoad })
      act(() => void webview.dispatchEvent(new Event('dom-ready')))
      expect(attachedLoad.mock.calls).toEqual([['https://example.com/three']])
    })

    it('does not let a late address lookup override a newer target', async () => {
      const lookup = Promise.withResolvers<string>()
      const reachPreviewUrl = vi.fn(() => lookup.promise)
      $connection.set({ mode: 'remote' } as never)
      vi.stubGlobal('hermesDesktop', { reachPreviewUrl })
      const rendered = render(<PreviewPane tabId="probe" target={at('https://example.com/one')} />)
      const loadURL = vi.fn(async () => undefined)
      Object.assign(rendered.container.querySelector('webview')!, { loadURL })
      const address = rendered.getByRole('textbox', { name: 'Address' })
      fireEvent.change(address, { target: { value: 'http://localhost:5174/old' } })
      fireEvent.keyDown(address, { key: 'Enter' })
      expect(reachPreviewUrl).toHaveBeenCalledOnce()
      rendered.rerender(<PreviewPane tabId="probe" target={at('https://example.com/new')} />)
      await act(async () => lookup.resolve('http://localhost:5174/old'))
      expect(loadURL.mock.calls).toEqual([['https://example.com/new']])
    })

    it('ignores early DevTools, Escape and registered history commands', () => {
      const target = at('https://example.com/one')
      const tabId = previewTabId(target)
      $previewTabs.set([{ id: tabId, target }])
      const rendered = render(<PreviewPane tabId={tabId} target={target} />)
      const webview = rendered.container.querySelector('webview') as HTMLElement
      const refuse = vi.fn(() => {
        throw UNATTACHED
      })
      Object.assign(webview, { canGoBack: refuse, canGoForward: refuse, isDevToolsOpened: refuse, openDevTools: refuse })

      fireEvent.click(rendered.getByRole('button', { name: /DevTools/i }))
      expect(fireEvent.keyDown(webview, { key: 'Escape' })).toBe(true)
      const nav = activePreviewNav()!
      expect(nav.back).not.toThrow()
      expect(nav.forward).not.toThrow()
      expect(refuse).toHaveBeenCalledTimes(4)
    })

    it('builds a rebuilt guest at the new address instead of steering it there', async () => {
      const loadURL = vi.fn(() => {
        throw UNATTACHED
      })

      Object.assign(HTMLElement.prototype, { loadURL })

      try {
        const rendered = render(<PreviewPane tabId="tab-one" target={at('https://example.com/one')} />)

        await act(async () => rendered.rerender(<PreviewPane tabId="tab-two" target={at('https://example.com/two')} />))
        expect(rendered.container.querySelector('webview')?.getAttribute('src')).toBe('https://example.com/two')
        expect(loadURL).not.toHaveBeenCalled()
      } finally {
        delete (HTMLElement.prototype as { loadURL?: unknown }).loadURL
      }
    })

    it('has nothing to reload yet', async () => {
      const target = at('http://localhost:5174')
      const rendered = render(<PreviewPane reloadRequest={0} tabId="early-reload" target={target} />)

      Object.assign(rendered.container.querySelector('webview') as HTMLElement, {
        reloadIgnoringCache: () => {
          throw UNATTACHED
        }
      })

      await act(async () => rendered.rerender(<PreviewPane reloadRequest={1} tabId="early-reload" target={target} />))
      expect(rendered.container.querySelector('webview')).not.toBeNull()
    })
  })

  it('continues comment numbering in one conversation and resets it when the conversation changes', async () => {
    $selectedStoredSessionId.set('session-one')
    const selectedCrop = 'data:image/png;base64,c2VsZWN0ZWQ='
    const scrolledCrop = 'data:image/png;base64,ZGlmZmVyZW50LXZpc2libGU='
    const savedRect = { height: 20, width: 40, x: 10, y: 20 }

    const attached = new Promise<Blob>(resolve => {
      const unsubscribe = onComposerAttachImagesRequest(({ blobs }) => {
        unsubscribe()
        resolve(blobs[0]!)
      })
    })

    const previousDesktop = window.hermesDesktop
    let captureCount = 0

    window.hermesDesktop = {
      ...previousDesktop,
      beginPreviewGuestActivity: vi.fn(async () => 17),
      endPreviewGuestActivity: vi.fn(async () => {}),
      executePreviewGuestScript: vi.fn(async (_token, code) =>
        (webview.executeJavaScript as (source: string) => Promise<unknown>)(code)
      ),
      capturePreview: vi.fn(async () => {
        captureCount += 1

        return captureCount === 1 ? selectedCrop : scrolledCrop
      })
    }

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement & Record<string, unknown>
    let waitCount = 0
    let releaseNextPick: ((event: unknown) => void) | undefined
    Object.assign(webview, {
      executeJavaScript: vi.fn(async (code: string) => {
        if (code.includes('.wait()')) {
          waitCount += 1

          if (waitCount === 1) {
            return { rect: savedRect, type: 'pick-area' }
          }

          return new Promise(resolve => {
            releaseNextPick = resolve
          })
        }

        return undefined
      }),
      getWebContentsId: () => 7
    })

    fireEvent.click(rendered.getByRole('button', { name: 'Annotate' }))
    fireEvent.click(await rendered.findByRole('button', { name: 'Save' }))
    fireEvent.click(await rendered.findByRole('button', { name: 'Add 1 comment' }))

    expect(await (await attached).text()).toBe('selected')
    await act(async () => {
      releaseNextPick?.({ rect: { ...savedRect, y: 80 }, type: 'pick-area' })
    })
    expect(await rendered.findByRole('form', { name: 'Comment 2' })).toBeTruthy()

    act(() => {
      $selectedStoredSessionId.set('session-two')
    })
    await waitFor(() => expect(rendered.queryByRole('form', { name: 'Comment 2' })).toBeNull())
    expect(rendered.queryByRole('button', { name: 'Add 1 comment' })).toBeNull()
    window.hermesDesktop = previousDesktop
  })

  it('skips an annotate pick whose rect was lost crossing the process boundary', async () => {
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement & Record<string, unknown>
    let waitCount = 0
    let releaseEnd: ((event: unknown) => void) | undefined
    Object.assign(webview, {
      executeJavaScript: vi.fn(async (code: string) => {
        if (code.includes('.wait()')) {
          waitCount += 1

          // The first pick comes back without its rect (#137992) — a value
          // that crossed executeJavaScript, where the in-page emitter's
          // TypeScript shape is not a guarantee. The second wait parks so the
          // skipped pick's state update actually reaches a render.
          if (waitCount === 1) {
            return { type: 'pick-area' }
          }

          return new Promise(resolve => {
            releaseEnd = resolve
          })
        }

        return undefined
      }),
      getWebContentsId: () => 7
    })

    fireEvent.click(rendered.getByRole('button', { name: 'Annotate' }))

    // Before the guard this built a draft with rect undefined, and flushing
    // that render threw "reading 'x'" inside placeAnnotateCard — killing the
    // pane. After it, the loop skips the pick and parks on the next wait.
    await act(async () => {})
    expect(waitCount).toBe(2)
    expect(rendered.container.querySelector('[data-annotate-card]')).toBeNull()

    await act(async () => {
      releaseEnd?.({ type: 'end' })
    })
  })

  // The webview always runs on THIS machine, so a remote agent's localhost is
  // a different computer's localhost. The failure is honest but baffling
  // without saying so.
  it('explains a failed loopback URL when the agent is on a remote gateway', async () => {
    $connection.set({ mode: 'remote' } as never)

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5173', url: 'http://localhost:5173' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement

    await act(async () => {
      webview.dispatchEvent(
        Object.assign(new Event('did-fail-load'), {
          errorCode: -102,
          errorDescription: 'ERR_CONNECTION_REFUSED',
          isMainFrame: true,
          validatedURL: 'http://localhost:5173'
        })
      )
    })

    await waitFor(() => expect(rendered.container.textContent).toContain('machine running your agent'))
  })

  it('stays quiet about loopback when the gateway is local', async () => {
    $connection.set({ mode: 'local' } as never)

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5173', url: 'http://localhost:5173' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement

    await act(async () => {
      webview.dispatchEvent(
        Object.assign(new Event('did-fail-load'), {
          errorCode: -102,
          errorDescription: 'ERR_CONNECTION_REFUSED',
          isMainFrame: true,
          validatedURL: 'http://localhost:5173'
        })
      )
    })

    await waitFor(() => expect(rendered.container.textContent).toContain('ERR_CONNECTION_REFUSED'))
    expect(rendered.container.textContent).not.toContain('machine running your agent')
  })

  // A public host fails for ordinary reasons; the remote-vs-local distinction
  // has nothing to do with it.
  it('stays quiet for a non-loopback host on a remote gateway', async () => {
    $connection.set({ mode: 'remote' } as never)

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'https://example.com', url: 'https://example.com' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement

    await act(async () => {
      webview.dispatchEvent(
        Object.assign(new Event('did-fail-load'), {
          errorCode: -105,
          errorDescription: 'ERR_NAME_NOT_RESOLVED',
          isMainFrame: true,
          validatedURL: 'https://example.com'
        })
      )
    })

    await waitFor(() => expect(rendered.container.textContent).toContain('ERR_NAME_NOT_RESOLVED'))
    expect(rendered.container.textContent).not.toContain('machine running your agent')
  })

  it('ignores a failed subframe after the main page has loaded', async () => {
    const pageUrl = 'https://example.com'

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(<PreviewPane target={{ kind: 'url', label: 'Preview', source: pageUrl, url: pageUrl }} />)
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement

    act(() => {
      webview.dispatchEvent(Object.assign(new Event('did-navigate'), { url: pageUrl }))
      webview.dispatchEvent(new Event('did-stop-loading'))
      webview.dispatchEvent(
        Object.assign(new Event('did-fail-load'), {
          errorCode: -105,
          errorDescription: 'ERR_NAME_NOT_RESOLVED',
          isMainFrame: false,
          validatedURL: 'https://ads.example.invalid/sync.html'
        })
      )
    })

    expect(rendered.container.textContent).not.toContain('ERR_NAME_NOT_RESOLVED')
    expect(rendered.container.textContent).not.toContain('Preview failed to load')
    expect(webview.parentElement?.className).not.toContain('opacity-0')
  })

  it('surfaces a rejected navigation as a load error', async () => {
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement & Record<string, unknown>

    Object.assign(webview, { loadURL: vi.fn(async () => Promise.reject(new Error('ERR_CONNECTION_REFUSED'))) })

    const address = rendered.getByRole('textbox', { name: 'Address' }) as HTMLInputElement

    await act(async () => {
      fireEvent.focus(address)
      fireEvent.change(address, { target: { value: 'http://localhost:4000' } })
      fireEvent.keyDown(address, { key: 'Enter' })
    })

    await waitFor(() => expect(rendered.container.textContent).toContain('ERR_CONNECTION_REFUSED'), {
      container: rendered.container
    })
  })

  // `about:blank` in a webview is a white void that reads as broken against
  // the app's chrome — the pane should say it's empty on purpose.
  it('shows the blank-page empty state instead of a white void', async () => {
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane target={{ kind: 'url', label: 'Browser', source: 'about:blank', url: 'about:blank' }} />
      )
    })

    expect(rendered.container.textContent).toContain('Type an address above')

    const webview = rendered.container.querySelector('webview') as HTMLElement

    // Navigating away dismisses it; the bar and the webview stay put.
    act(() => {
      webview.dispatchEvent(Object.assign(new Event('did-navigate'), { url: 'https://example.com' }))
    })

    expect(rendered.container.textContent).not.toContain('Type an address above')
    expect(rendered.queryByRole('textbox', { name: 'Address' })).not.toBeNull()
  })

  it('workspace edits reload a loopback dev page, never a site the tab browsed to', async () => {
    const target = {
      kind: 'url',
      label: 'Preview',
      source: 'http://localhost:5174',
      url: 'http://localhost:5174'
    } as const

    const rendered = render(<PreviewPane reloadRequest={0} tabId="browser" target={target} />)
    const webview = rendered.container.querySelector('webview') as HTMLElement
    const reloadIgnoringCache = vi.fn()

    Object.assign(webview, { reloadIgnoringCache })

    await act(async () => rendered.rerender(<PreviewPane reloadRequest={1} tabId="browser" target={target} />))
    expect(reloadIgnoringCache).toHaveBeenCalledOnce()

    // The live page decides, not the tab's original address: once the user
    // browses elsewhere an agent's file edit can't change what they're reading.
    act(() => {
      webview.dispatchEvent(Object.assign(new Event('did-navigate'), { url: 'https://x.com/home' }))
    })
    await act(async () => rendered.rerender(<PreviewPane reloadRequest={2} tabId="browser" target={target} />))
    expect(reloadIgnoringCache).toHaveBeenCalledOnce()
  })

  it('renders authenticated remote HTML safely and honors source mode', async () => {
    const dataUrl = `data:text/html;base64,${btoa('<h1>remote</h1>')}`

    const target = {
      dataUrl,
      kind: 'file' as const,
      label: 'report.html',
      path: '/srv/report.html',
      previewKind: 'html' as const,
      source: '/srv/report.html',
      url: 'file:///srv/report.html'
    }

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(<PreviewPane target={target} />)
    })

    const iframe = rendered.container.querySelector('iframe')

    expect(rendered.container.querySelector('webview')).toBeNull()
    expect(iframe?.getAttribute('sandbox')).toBe('')
    expect(iframe?.getAttribute('referrerpolicy')).toBe('no-referrer')
    expect(iframe?.getAttribute('srcdoc')).toContain(`default-src 'none'`)
    expect(iframe?.getAttribute('srcdoc')).toContain('<h1>remote</h1>')
    expect(rendered.container.textContent).not.toContain(dataUrl)

    await act(async () => {
      rendered.rerender(
        <PreviewPane target={{ ...target, dataUrl: undefined, renderMode: 'source', transient: true }} />
      )
    })

    expect(rendered.container.querySelector('iframe')).toBeNull()
    const sourceLink = rendered.container.querySelector('a')

    expect(sourceLink?.getAttribute('href')).toBeNull()
    expect(sourceLink?.getAttribute('target')).toBeNull()
    expect(fireEvent.click(sourceLink!)).toBe(false)
  })

  // A mouse's back/forward buttons over the pane would otherwise walk the app's
  // own history. Native Desktop claims them over every preview, a remote HTML
  // report or a file included, as on main; only a webview has history to walk.
  it('native Desktop claims the mouse back and forward buttons over a preview without a webview', async () => {
    const target = {
      dataUrl: `data:text/html;base64,${btoa('<h1>remote</h1>')}`,
      kind: 'file' as const,
      label: 'report.html',
      path: '/srv/report.html',
      previewKind: 'html' as const,
      source: '/srv/report.html',
      url: 'file:///srv/report.html'
    }

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(<PreviewPane target={target} />)
    })

    const pane = rendered.container.querySelector('aside')!

    expect(fireEvent.mouseDown(pane, { button: 3 })).toBe(false)
    expect(fireEvent.mouseDown(pane, { button: 4 })).toBe(false)
    expect(fireEvent.mouseDown(pane, { button: 0 })).toBe(true)
  })

  // A browser tab's back button belongs to the tab: the pane leaves it alone.
  it('leaves the mouse back button to the browser tab in browser-hosted Desktop', async () => {
    globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
    const target = {
      kind: 'url' as const,
      label: 'Example',
      source: 'https://example.com/',
      url: 'https://example.com/'
    }

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(<PreviewPane tabId="browser-back" target={target} />)
    })

    expect(fireEvent.mouseDown(rendered.container.querySelector('aside')!, { button: 3 })).toBe(true)
  })

  it('renders PDF targets in an embedded viewer', async () => {
    const dataUrl = 'data:application/pdf;base64,JVBERi0xLjQ='
    const readFileDataUrl = vi.fn(async () => dataUrl)
    const { createObjectURL, revokeObjectURL } = stubPdfObjectUrls()
    $connection.set({ mode: 'local' } as never)
    vi.stubGlobal('window', {
      ...window,
      hermesDesktop: {
        readFileDataUrl
      }
    })

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{
            kind: 'file',
            label: 'spec.pdf',
            path: '/tmp/spec.pdf',
            previewKind: 'pdf',
            source: '/tmp/spec.pdf',
            url: 'file:///tmp/spec.pdf'
          }}
        />
      )
    })

    await waitFor(() => expect(rendered.container.querySelector('iframe')).not.toBeNull(), {
      container: rendered.container
    })
    expect(rendered.container.querySelector('iframe')?.getAttribute('src')).toBe('blob:pdf-preview-1')
    expect(readFileDataUrl).toHaveBeenCalledWith('/tmp/spec.pdf')
    const blob = createObjectURL.mock.calls[0]?.[0]

    expect(blob).toBeInstanceOf(Blob)
    expect(blob?.type).toBe('application/pdf')
    expect(await blob?.text()).toBe('%PDF-1.4')

    await act(async () => {
      rendered.rerender(
        <PreviewPane
          target={{
            kind: 'file',
            label: 'other.pdf',
            path: '/tmp/other.pdf',
            previewKind: 'pdf',
            source: '/tmp/other.pdf',
            url: 'file:///tmp/other.pdf'
          }}
        />
      )
    })

    await waitFor(() => expect(createObjectURL).toHaveBeenCalledTimes(2), {
      container: rendered.container
    })
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:pdf-preview-1')
    expect(rendered.container.querySelector('iframe')?.getAttribute('src')).toBe('blob:pdf-preview-2')

    rendered.unmount()
    expect(revokeObjectURL).toHaveBeenCalledWith('blob:pdf-preview-2')
  })

  it('accepts case-insensitive metadata and percent-escaped base64', async () => {
    const readFileDataUrl = vi.fn(async () => 'data:APPLICATION/PDF;BASE64,%4AVBERi0xLjQ=')
    const { createObjectURL } = stubPdfObjectUrls()
    $connection.set({ mode: 'local' } as never)
    vi.stubGlobal('window', {
      ...window,
      hermesDesktop: {
        readFileDataUrl
      }
    })

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{
            kind: 'file',
            label: 'spec.pdf',
            path: '/tmp/spec.pdf',
            previewKind: 'pdf',
            source: '/tmp/spec.pdf',
            url: 'file:///tmp/spec.pdf'
          }}
        />
      )
    })

    await waitFor(() => expect(createObjectURL).toHaveBeenCalledTimes(1), {
      container: rendered.container
    })
    expect(rendered.container.querySelector('iframe')?.getAttribute('src')).toBe('blob:pdf-preview-1')
  })

  it.each([
    ['a non-PDF MIME type', 'data:text/html;base64,JVBERi0xLjQ=', 'Invalid PDF data URL type'],
    ['bytes without a PDF header', 'data:application/pdf;base64,PGh0bWw+', 'Invalid PDF file header'],
    ['a malformed payload', 'data:application/pdf;base64,%', 'Invalid PDF data URL payload']
  ])('rejects %s before creating an object URL', async (_case, dataUrl, expectedError) => {
    const readFileDataUrl = vi.fn(async () => dataUrl)
    const { createObjectURL } = stubPdfObjectUrls()
    $connection.set({ mode: 'local' } as never)
    vi.stubGlobal('window', {
      ...window,
      hermesDesktop: {
        readFileDataUrl
      }
    })

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{
            kind: 'file',
            label: 'spec.pdf',
            path: '/tmp/spec.pdf',
            previewKind: 'pdf',
            source: '/tmp/spec.pdf',
            url: 'file:///tmp/spec.pdf'
          }}
        />
      )
    })

    await waitFor(() => expect(rendered.container.textContent).toContain(expectedError), {
      container: rendered.container
    })
    expect(rendered.container.querySelector('iframe')).toBeNull()
    expect(createObjectURL).not.toHaveBeenCalled()
  })

  it('retries a restored PDF when the filesystem connection becomes remote', async () => {
    const filePath = '/remote/spec.pdf'
    const dataUrl = 'data:application/pdf;base64,JVBERi0xLjQ='
    stubPdfObjectUrls()

    const readFileDataUrl = vi.fn(async () => {
      throw new Error('File preview failed: file does not exist')
    })

    const api = vi.fn(async () => dataUrl)
    $connection.set({ mode: 'local' } as never)
    vi.stubGlobal('window', {
      ...window,
      hermesDesktop: {
        api,
        readFileDataUrl
      }
    })

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{
            kind: 'file',
            label: 'spec.pdf',
            path: filePath,
            previewKind: 'pdf',
            source: filePath,
            url: `file://${filePath}`
          }}
        />
      )
    })

    await waitFor(() => expect(readFileDataUrl).toHaveBeenCalledTimes(1), { container: rendered.container })

    await act(async () => {
      $connection.set({ baseUrl: 'http://macmini', mode: 'remote', profile: 'macmini' } as never)
    })

    await waitFor(() => expect(rendered.container.querySelector('iframe')).not.toBeNull(), {
      container: rendered.container
    })
    expect(api).toHaveBeenCalledWith({
      path: `/api/fs/read-data-url?path=${encodeURIComponent(filePath)}`,
      profile: 'macmini'
    })
  })

  // #101880: guest window.print() segfaults the macOS native print panel —
  // the pane stubs print in every guest document so the panel is never built.
  it('stubs window.print in the guest on dom-ready', async () => {
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
        />
      )
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement & Record<string, unknown>
    const executeJavaScript = vi.fn(async (_code: string) => undefined)

    Object.assign(webview, { executeJavaScript })

    act(() => {
      webview.dispatchEvent(new Event('dom-ready'))
    })

    expect(executeJavaScript).toHaveBeenCalledOnce()
    expect(String(executeJavaScript.mock.calls[0]?.[0])).toContain('window.print')
  })
})

describe('PreviewPane guest external handoff', () => {
  // #112941: a guest page's `_blank` anchor (Streamlit's "Ask Google" button)
  // reaches the OS browser only through the audited `hermes:openExternal` IPC.
  const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
  const initialHermesDesktop = desktopWindow.hermesDesktop

  afterEach(() => {
    if (initialHermesDesktop) {
      desktopWindow.hermesDesktop = initialHermesDesktop
    } else {
      delete desktopWindow.hermesDesktop
    }
  })

  async function renderWebview() {
    const openExternal = vi.fn(async () => undefined)
    desktopWindow.hermesDesktop = { openExternal } as unknown as Window['hermesDesktop']

    let rendered!: ReturnType<typeof render>

    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{
            kind: 'url',
            label: 'Preview',
            source: 'http://localhost:8501',
            url: 'http://localhost:8501'
          }}
        />
      )
    })

    return { openExternal, webview: rendered.container.querySelector('webview') as HTMLElement }
  }

  function guestMessage(webview: HTMLElement, url: string, channel = 'preview-open-external') {
    act(() => {
      webview.dispatchEvent(Object.assign(new Event('ipc-message'), { args: [url], channel }))
    })
  }

  it('opens an admitted guest anchor URL through the audited OS-browser channel', async () => {
    const { openExternal, webview } = await renderWebview()

    guestMessage(webview, 'https://www.google.com/search?q=traceback')

    expect(openExternal).toHaveBeenCalledExactlyOnceWith('https://www.google.com/search?q=traceback')
  })

  it('never opens non-web schemes or messages from a channel the preload does not own', async () => {
    const { openExternal, webview } = await renderWebview()

    guestMessage(webview, 'file:///etc/passwd')
    guestMessage(webview, 'javascript:alert(1)')
    guestMessage(webview, 'mailto:someone@example.com')
    guestMessage(webview, 'https://example.com', 'something-else')

    expect(openExternal).not.toHaveBeenCalled()
  })
})

describe('PreviewPane off-screen guest', () => {
  const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
  const initialHermesDesktop = desktopWindow.hermesDesktop

  const target = {
    kind: 'url',
    label: 'Preview',
    source: 'http://localhost:8502',
    url: 'http://localhost:8502'
  } as const

  afterEach(() => {
    cleanup()

    if (initialHermesDesktop) {
      desktopWindow.hermesDesktop = initialHermesDesktop
    } else {
      delete desktopWindow.hermesDesktop
    }
  })

  // Chromium keeps a hidden guest as the focused webContents, so main's
  // mouse back / ⌘R would act on a page the user cannot see unless the pane
  // tells main the guest left the screen — and that it came back.
  it('tells main when its guest leaves the screen and when it returns', async () => {
    const setPreviewGuestHidden = vi.fn()
    desktopWindow.hermesDesktop = { setPreviewGuestHidden } as unknown as Window['hermesDesktop']

    const pane = (visible: boolean) => (
      <PaneVisibleContext value={visible}>
        <PreviewPane tabId="url:offscreen" target={target} />
      </PaneVisibleContext>
    )

    let rendered!: ReturnType<typeof render>

    await act(async () => {
      rendered = render(pane(true))
    })

    const webview = rendered.container.querySelector('webview') as HTMLElement & { getWebContentsId?: () => number }
    webview.getWebContentsId = () => 41
    setPreviewGuestHidden.mockClear()

    await act(async () => {
      rendered.rerender(pane(false))
    })
    expect(setPreviewGuestHidden).toHaveBeenLastCalledWith(41, true)

    await act(async () => {
      rendered.rerender(pane(true))
    })
    expect(setPreviewGuestHidden).toHaveBeenLastCalledWith(41, false)
  })

  // A guest has no id until it attaches; one that attaches after its session
  // was already parked must still be reported to main and muted.
  it('reports and mutes a guest that attaches while its session is already hidden', async () => {
    const setPreviewGuestHidden = vi.fn()
    desktopWindow.hermesDesktop = { setPreviewGuestHidden } as unknown as Window['hermesDesktop']
    act(() => setTreePaneParked('preview-tile:url:late', true))

    let rendered!: ReturnType<typeof render>

    await act(async () => {
      rendered = render(
        <PaneVisibleContext value={false}>
          <PreviewPane tabId="url:late" target={target} />
        </PaneVisibleContext>
      )
    })

    let muted = false
    const webview = rendered.container.querySelector('webview')!
    Object.assign(webview, {
      getWebContentsId: () => 52,
      isAudioMuted: () => muted,
      setAudioMuted: (next: boolean) => (muted = next)
    })

    await act(async () => {
      webview.dispatchEvent(new Event('dom-ready'))
    })

    expect(setPreviewGuestHidden).toHaveBeenLastCalledWith(52, true)
    expect(muted).toBe(true)
    act(() => setTreePaneParked('preview-tile:url:late', false))
  })

  // A hidden session's kept page keeps running, but is not heard from the chat
  // the user switched to; it comes back with the sound it had.
  async function renderAudibleGuest(tabId: string, mutedBefore: boolean) {
    desktopWindow.hermesDesktop = {} as unknown as Window['hermesDesktop']
    let rendered!: ReturnType<typeof render>

    await act(async () => {
      rendered = render(<PreviewPane tabId={tabId} target={target} />)
    })

    let muted = mutedBefore
    const setAudioMuted = vi.fn((next: boolean) => (muted = next))

    Object.assign(rendered.container.querySelector('webview')!, { isAudioMuted: () => muted, setAudioMuted })

    return { isMuted: () => muted, setAudioMuted }
  }

  it("mutes a hidden session's page and restores its sound on return", async () => {
    const { isMuted, setAudioMuted } = await renderAudibleGuest('url:audible', false)

    act(() => setTreePaneParked('preview-tile:url:audible', true))
    expect(isMuted()).toBe(true)

    act(() => setTreePaneParked('preview-tile:url:audible', false))
    expect(isMuted()).toBe(false)
    expect(setAudioMuted.mock.calls).toEqual([[true], [false]])
  })

  it('never unmutes a page that was already muted before its session left', async () => {
    const { isMuted, setAudioMuted } = await renderAudibleGuest('url:muted', true)

    act(() => setTreePaneParked('preview-tile:url:muted', true))
    act(() => setTreePaneParked('preview-tile:url:muted', false))

    expect(isMuted()).toBe(true)
    expect(setAudioMuted).not.toHaveBeenCalled()
  })
})

describe('PreviewPane local HTML Render|Source toggle', () => {
  const target = {
    kind: 'file' as const,
    label: 'page.html',
    path: '/work/page.html',
    previewKind: 'html' as const,
    source: '/work/page.html',
    url: 'file:///work/page.html'
  }

  const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }

  beforeEach(() => {
    $connection.set({ mode: 'local' } as never)
    desktopWindow.hermesDesktop = {
      readFileText: vi.fn(async () => ({ byteSize: 22, path: target.path, text: '<!doctype html><p>x</p>' }))
    } as unknown as Window['hermesDesktop']
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) =>
      window.setTimeout(() => callback(Date.now()), 0)
    )
    vi.stubGlobal('cancelAnimationFrame', (id: number) => window.clearTimeout(id))
  })

  afterEach(() => {
    cleanup()
    closeRightRail()
    $connection.set(null)
    delete desktopWindow.hermesDesktop
    vi.unstubAllGlobals()
  })

  it('defaults a browsed HTML file to Render and toggles Source on the same tab', async () => {
    openPreview(target)

    const tabId = previewTabId(target)
    let rendered!: ReturnType<typeof render>

    await act(async () => {
      rendered = render(<PreviewTilePane tabId={tabId} />)
    })

    expect(rendered.getAllByRole('button', { name: 'PREVIEW' })).toHaveLength(1)
    expect(rendered.getByRole('button', { name: 'SOURCE' })).toBeTruthy()
    expect(rendered.container.querySelector('webview')).toBeInstanceOf(HTMLElement)
    expect($previewTabs.get()).toHaveLength(1)
    expect($previewTabs.get()[0]?.target.renderMode).toBe('preview')

    await act(async () => {
      fireEvent.click(rendered.getByRole('button', { name: 'SOURCE' }))
    })

    expect(rendered.container.querySelector('webview')).toBeNull()
    expect($previewTabs.get()).toHaveLength(1)
    expect($previewTabs.get()[0]?.id).toBe(tabId)
    expect($previewTabs.get()[0]?.target.renderMode).toBe('source')

    // Source mode keeps one header: the switcher sits on the file header row
    // next to Edit, as it does for Markdown, not on a second bar above it.
    await waitFor(() => expect(rendered.getAllByRole('button', { name: 'PREVIEW' })).toHaveLength(1), {
      container: rendered.container
    })
    expect(rendered.getAllByRole('button', { name: 'SOURCE' })).toHaveLength(1)
    const edit = rendered.getByRole('button', { name: /^Edit/ })
    const previewButton = rendered.getByRole('button', { name: 'PREVIEW' })
    expect(previewButton.closest('.border-b')).toBe(edit.closest('.border-b'))

    await act(async () => {
      fireEvent.click(rendered.getByRole('button', { name: 'PREVIEW' }))
    })

    expect(rendered.container.querySelector('webview')).toBeInstanceOf(HTMLElement)
    expect($previewTabs.get()).toHaveLength(1)
    expect($previewTabs.get()[0]?.id).toBe(tabId)
    expect($previewTabs.get()[0]?.target.renderMode).toBe('preview')
  })

  it('lands on Source, not Diff, when Source is picked for a file with uncommitted changes', async () => {
    desktopWindow.hermesDesktop = {
      ...desktopWindow.hermesDesktop,
      git: { fileDiff: vi.fn(async () => '--- a/page.html\n+++ b/page.html\n-<p>x</p>\n+<p>y</p>\n') },
      gitRoot: vi.fn(async () => '/work')
    } as unknown as Window['hermesDesktop']

    openPreview(target)

    let rendered!: ReturnType<typeof render>

    await act(async () => {
      rendered = render(<PreviewTilePane tabId={previewTabId(target)} />)
    })

    await act(async () => {
      fireEvent.click(rendered.getByRole('button', { name: 'SOURCE' }))
    })

    await waitFor(() => expect(rendered.getByRole('button', { name: 'DIFF' })).toBeTruthy(), {
      container: rendered.container
    })
    const activeMode = (name: string) => rendered.getByRole('button', { name }).classList.contains('underline')

    expect(activeMode('SOURCE')).toBe(true)
    expect(activeMode('DIFF')).toBe(false)
  })

  it('offers no Render mode for a remote HTML file that fell back to source', async () => {
    // local-preview marks a remote HTML file whose data URL failed validation
    // as a source-only transient target; there is nothing to render it with.
    const fallback = { ...target, renderMode: 'source' as const, transient: true }

    let rendered!: ReturnType<typeof render>

    await act(async () => {
      rendered = render(<PreviewPane target={fallback} />)
    })

    await waitFor(() => expect(rendered.getByRole('button', { name: /^Edit/ })).toBeTruthy(), {
      container: rendered.container
    })
    expect(rendered.queryByRole('button', { name: 'PREVIEW' })).toBeNull()
    expect(rendered.container.querySelector('webview')).toBeNull()
  })
})

describe('PreviewPane browser-hosted auto-refresh', () => {
  const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }

  beforeEach(() => {
    globalThis.document.documentElement.dataset.hermesDesktopHost = 'browser'
    $connection.set({ connectionId: 'local', mode: 'remote', profile: 'default' } as never)
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) =>
      window.setTimeout(() => callback(Date.now()), 0)
    )
    vi.stubGlobal('cancelAnimationFrame', (id: number) => window.clearTimeout(id))
  })

  afterEach(() => {
    cleanup()
    globalThis.document.documentElement.removeAttribute('data-hermes-desktop-host')
    $connection.set(null)
    delete desktopWindow.hermesDesktop
    vi.unstubAllGlobals()
  })

  it('watches rendered HTML previews in browser mode, reloads updated HTML on change, and stops watching on unmount', async () => {
    let emitChange: ((payload: { id: string; path: string; url: string }) => void) | null = null
    const watchPreviewFile = vi.fn(async () => ({ id: 'browser-watch-1', path: '/srv/report.html' }))
    const stopPreviewFileWatch = vi.fn(async () => true)
    const onPreviewFileChanged = vi.fn((cb: (payload: { id: string; path: string; url: string }) => void) => {
      emitChange = cb

      return () => {
        if (emitChange === cb) {
          emitChange = null
        }
      }
    })

    const initialDataUrl = `data:text/html;base64,${btoa('<h1>Version 1</h1>')}`
    const updatedDataUrl = `data:text/html;base64,${btoa('<h1>Version 2</h1>')}`
    let serverDataUrl = initialDataUrl
    const api = vi.fn(async () => ({ dataUrl: serverDataUrl }))

    desktopWindow.hermesDesktop = {
      api,
      onPreviewFileChanged,
      stopPreviewFileWatch,
      watchPreviewFile
    } as unknown as Window['hermesDesktop']

    const posted: unknown[] = []
    let rendered!: ReturnType<typeof render>

    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{
            dataUrl: initialDataUrl,
            kind: 'file',
            label: 'report.html',
            path: '/srv/report.html',
            previewKind: 'html',
            source: '/srv/report.html',
            url: 'file:///srv/report.html'
          }}
        />
      )
    })

    await waitFor(() => expect(watchPreviewFile).toHaveBeenCalledWith('file:///srv/report.html'))
    expect(onPreviewFileChanged).toHaveBeenCalledOnce()

    const iframe = rendered.container.querySelector('iframe') as HTMLIFrameElement
    expect(iframe).toBeInstanceOf(HTMLIFrameElement)
    Object.defineProperty(iframe, 'contentWindow', {
      configurable: true,
      value: { postMessage: (msg: unknown) => posted.push(msg) }
    })

    serverDataUrl = updatedDataUrl
    await act(async () => {
      emitChange?.({ id: 'browser-watch-1', path: '/srv/report.html', url: 'file:///srv/report.html' })
      await new Promise(resolve => window.setTimeout(resolve, 260))
    })

    await waitFor(() =>
      expect(api).toHaveBeenCalledWith(
        expect.objectContaining({ path: `/api/fs/read-data-url?path=${encodeURIComponent('/srv/report.html')}` })
      )
    )
    await waitFor(() =>
      expect(posted).toContainEqual(
        expect.objectContaining({
          html: expect.stringContaining('<h1>Version 2</h1>'),
          type: 'hermes-preview-document'
        })
      )
    )

    rendered.unmount()
    expect(stopPreviewFileWatch).toHaveBeenCalledWith('browser-watch-1')
  })

  it('watches markdown file previews in browser mode and reloads content on file change', async () => {
    let emitChange: ((payload: { id: string; path: string; url: string }) => void) | null = null
    let diskText = '# Initial Note'
    const watchPreviewFile = vi.fn(async () => ({ id: 'browser-watch-md', path: '/srv/notes.md' }))
    const stopPreviewFileWatch = vi.fn(async () => true)
    const onPreviewFileChanged = vi.fn((cb: (payload: { id: string; path: string; url: string }) => void) => {
      emitChange = cb

      return () => {
        if (emitChange === cb) {
          emitChange = null
        }
      }
    })
    const api = vi.fn(async (req: { path: string }) => {
      if (req.path.startsWith('/api/fs/read-text')) {
        return {
          binary: false,
          byteSize: diskText.length,
          language: 'markdown',
          path: '/srv/notes.md',
          text: diskText
        }
      }

      return { root: null }
    })

    desktopWindow.hermesDesktop = {
      api,
      onPreviewFileChanged,
      stopPreviewFileWatch,
      watchPreviewFile
    } as unknown as Window['hermesDesktop']

    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{
            kind: 'file',
            label: 'notes.md',
            language: 'markdown',
            path: '/srv/notes.md',
            previewKind: 'text',
            source: '/srv/notes.md',
            url: 'file:///srv/notes.md'
          }}
        />
      )
    })

    await waitFor(() => expect(rendered.container.textContent).toContain('Initial Note'))
    await waitFor(() => expect(watchPreviewFile).toHaveBeenCalledWith('file:///srv/notes.md'))

    diskText = '# Updated Note'
    await act(async () => {
      emitChange?.({ id: 'browser-watch-md', path: '/srv/notes.md', url: 'file:///srv/notes.md' })
      await new Promise(resolve => window.setTimeout(resolve, 260))
    })

    await waitFor(() => expect(rendered.container.textContent).toContain('Updated Note'))

    rendered.unmount()
    expect(stopPreviewFileWatch).toHaveBeenCalledWith('browser-watch-md')
  })

  it('rebinds preview watches when the active connection/profile changes and refreshes rendered HTML after source mode edits', async () => {
    let emitChange: ((payload: { id: string; path: string; url: string }) => void) | null = null
    let watchSeq = 0
    const watchPreviewFile = vi.fn(async () => ({ id: `browser-watch-${++watchSeq}`, path: '/srv/report.html' }))
    const stopPreviewFileWatch = vi.fn(async () => true)
    const onPreviewFileChanged = vi.fn((cb: (payload: { id: string; path: string; url: string }) => void) => {
      emitChange = cb

      return () => {
        if (emitChange === cb) {
          emitChange = null
        }
      }
    })

    const initialDataUrl = `data:text/html;base64,${btoa('<h1>Before</h1>')}`
    const updatedDataUrl = `data:text/html;base64,${btoa('<h1>After Switch</h1>')}`
    const api = vi.fn(async (req: { path: string }) => {
      if (req.path.startsWith('/api/fs/read-data-url')) {
        return { dataUrl: updatedDataUrl }
      }

      if (req.path.startsWith('/api/fs/read-text')) {
        return { binary: false, byteSize: 21, language: 'html', path: '/srv/report.html', text: '<h1>After Switch</h1>' }
      }

      return {}
    })

    desktopWindow.hermesDesktop = {
      api,
      onPreviewFileChanged,
      stopPreviewFileWatch,
      watchPreviewFile
    } as unknown as Window['hermesDesktop']

    const posted: unknown[] = []
    let rendered!: ReturnType<typeof render>

    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{
            dataUrl: initialDataUrl,
            kind: 'file',
            label: 'report.html',
            path: '/srv/report.html',
            previewKind: 'html',
            renderMode: 'source',
            source: '/srv/report.html',
            url: 'file:///srv/report.html'
          }}
        />
      )
    })

    await waitFor(() => expect(watchPreviewFile).toHaveBeenCalledTimes(1))

    // Changing active profile tears down the first watch and establishes a fresh one.
    await act(async () => {
      $connection.set({ connectionId: 'local', mode: 'remote', profile: 'research' } as never)
    })

    await waitFor(() => expect(stopPreviewFileWatch).toHaveBeenCalledWith('browser-watch-1'))
    await waitFor(() => expect(watchPreviewFile).toHaveBeenCalledTimes(2))

    // File changes while viewing source, then user switches back to rendered preview.
    await act(async () => {
      emitChange?.({ id: 'browser-watch-2', path: '/srv/report.html', url: 'file:///srv/report.html' })
      await new Promise(resolve => window.setTimeout(resolve, 260))
    })

    await act(async () => {
      rendered.rerender(
        <PreviewPane
          target={{
            dataUrl: initialDataUrl,
            kind: 'file',
            label: 'report.html',
            path: '/srv/report.html',
            previewKind: 'html',
            renderMode: 'preview',
            source: '/srv/report.html',
            url: 'file:///srv/report.html'
          }}
        />
      )
    })

    const iframe = rendered.container.querySelector('iframe') as HTMLIFrameElement
    expect(iframe).toBeInstanceOf(HTMLIFrameElement)
    Object.defineProperty(iframe, 'contentWindow', {
      configurable: true,
      value: { postMessage: (msg: unknown) => posted.push(msg) }
    })

    await act(async () => {
      iframe.dispatchEvent(new Event('load'))
    })

    await waitFor(() =>
      expect(posted).toContainEqual(
        expect.objectContaining({
          html: expect.stringContaining('<h1>After Switch</h1>'),
          type: 'hermes-preview-document'
        })
      )
    )

    rendered.unmount()
    expect(stopPreviewFileWatch).toHaveBeenCalledWith('browser-watch-2')
  })

  it('preserves unsaved editor drafts and surfaces conflict UI when an automatic file refresh arrives mid-edit', async () => {
    let emitChange: ((payload: { id: string; path: string; url: string }) => void) | null = null
    let diskText = '# Original Note'
    const watchPreviewFile = vi.fn(async () => ({ id: 'browser-watch-edit', path: '/srv/draft.md' }))
    const stopPreviewFileWatch = vi.fn(async () => true)
    const onPreviewFileChanged = vi.fn((cb: (payload: { id: string; path: string; url: string }) => void) => {
      emitChange = cb

      return () => {
        if (emitChange === cb) {
          emitChange = null
        }
      }
    })
    const api = vi.fn(async (req: { path: string }) => {
      if (req.path.startsWith('/api/fs/read-text')) {
        return { binary: false, byteSize: diskText.length, language: 'markdown', path: '/srv/draft.md', text: diskText }
      }

      return { root: null }
    })

    desktopWindow.hermesDesktop = {
      api,
      onPreviewFileChanged,
      stopPreviewFileWatch,
      watchPreviewFile
    } as unknown as Window['hermesDesktop']

    const rangeDescriptors = {
      getBoundingClientRect: Object.getOwnPropertyDescriptor(Range.prototype, 'getBoundingClientRect'),
      getClientRects: Object.getOwnPropertyDescriptor(Range.prototype, 'getClientRects')
    }
    Object.defineProperties(Range.prototype, {
      getBoundingClientRect: { configurable: true, value: () => new DOMRect() },
      getClientRects: { configurable: true, value: () => [] }
    })

    try {
      let rendered!: ReturnType<typeof render>
      await act(async () => {
        rendered = render(
          <PreviewPane
            target={{
              kind: 'file',
              label: 'draft.md',
              language: 'markdown',
              path: '/srv/draft.md',
              previewKind: 'text',
              source: '/srv/draft.md',
              url: 'file:///srv/draft.md'
            }}
          />
        )
      })

      await waitFor(() => expect(rendered.container.textContent).toContain('Original Note'))
      await waitFor(() => expect(watchPreviewFile).toHaveBeenCalledWith('file:///srv/draft.md'))

      fireEvent.click(await screen.findByRole('button', { name: 'Edit' }))
      const editor = EditorView.findFromDOM(rendered.container.querySelector('.cm-content')!)!
      act(() => editor.dispatch({ changes: { from: 0, to: editor.state.doc.length, insert: 'My unsaved user draft' } }))
      expect(editor.state.doc.toString()).toBe('My unsaved user draft')

      // Agent edits the file on disk while the user has unsaved edits open.
      diskText = '# Agent edit on disk'
      await act(async () => {
        emitChange?.({ id: 'browser-watch-edit', path: '/srv/draft.md', url: 'file:///srv/draft.md' })
        await new Promise(resolve => window.setTimeout(resolve, 260))
      })

      // Editor must remain open with the user's unsaved draft intact and show the conflict banner.
      await screen.findByRole('button', { name: /Overwrite/ })
      expect(editor.dom.isConnected).toBe(true)
      expect(editor.state.doc.toString()).toBe('My unsaved user draft')

      // Canceling the editor after a mid-edit watch notification must refresh the read view to disk's new text.
      fireEvent.click(screen.getByRole('button', { name: /Cancel/ }))
      await waitFor(() => expect(rendered.container.textContent).toContain('Agent edit on disk'))

      rendered.unmount()
    } finally {
      for (const key of ['getClientRects', 'getBoundingClientRect'] as const) {
        if (rangeDescriptors[key]) {
          Object.defineProperty(Range.prototype, key, rangeDescriptors[key]!)
        } else {
          delete (Range.prototype as unknown as Record<string, unknown>)[key]
        }
      }
    }
  })

  it('reconciles stale preloaded HTML previews once the browser watch establishes even with no later change event', async () => {
    const staleDataUrl = `data:text/html;base64,${btoa('<h1>Stale v1</h1>')}`
    const fresherDataUrl = `data:text/html;base64,${btoa('<h1>Edited Before Watch v2</h1>')}`
    const watchPreviewFile = vi.fn(async () => ({ id: 'browser-watch-race', path: '/srv/race.html' }))
    const stopPreviewFileWatch = vi.fn(async () => true)
    const onPreviewFileChanged = vi.fn(() => () => undefined)
    const api = vi.fn(async (req: { path: string }) => {
      if (req.path.startsWith('/api/fs/read-data-url')) {
        return { dataUrl: fresherDataUrl }
      }

      return {}
    })

    desktopWindow.hermesDesktop = {
      api,
      onPreviewFileChanged,
      stopPreviewFileWatch,
      watchPreviewFile
    } as unknown as Window['hermesDesktop']

    const posted: unknown[] = []
    let rendered!: ReturnType<typeof render>

    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{
            dataUrl: staleDataUrl,
            kind: 'file',
            label: 'race.html',
            path: '/srv/race.html',
            previewKind: 'html',
            source: '/srv/race.html',
            url: 'file:///srv/race.html'
          }}
        />
      )
    })

    const iframe = rendered.container.querySelector('iframe') as HTMLIFrameElement
    expect(iframe).toBeInstanceOf(HTMLIFrameElement)
    Object.defineProperty(iframe, 'contentWindow', {
      configurable: true,
      value: { postMessage: (msg: unknown) => posted.push(msg) }
    })

    await act(async () => {
      iframe.dispatchEvent(new Event('load'))
    })

    // No onPreviewFileChanged event fires — reconciliation after watch start must still catch v2.
    await waitFor(() =>
      expect(posted).toContainEqual(
        expect.objectContaining({
          html: expect.stringContaining('<h1>Edited Before Watch v2</h1>'),
          type: 'hermes-preview-document'
        })
      )
    )

    rendered.unmount()
  })
})
