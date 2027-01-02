import { act, cleanup, render, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as FocusModule from '@/app/chat/composer/focus'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { $connection, $currentCwd, $selectedStoredSessionId, setSessions } from '@/store/session'
import type { SessionInfo } from '@/types/hermes'

import { InlinePreviewDirective, MAX_FRAME_WIDTH, wheelScript } from './inline-preview-directive'
import type * as ResizePinModule from './thread/use-thread-resize-pin'

const submit = vi.hoisted(() => vi.fn(() => true))

vi.mock('@/app/chat/composer/focus', async importOriginal => ({
  ...(await importOriginal<typeof FocusModule>()),
  requestComposerSubmit: submit
}))

const markReaderInput = vi.hoisted(() => vi.fn())

vi.mock('./thread/use-thread-resize-pin', async importOriginal => ({
  ...(await importOriginal<typeof ResizePinModule>()),
  markReaderInput
}))

const original = window.hermesDesktop

const readFileText = vi.fn(async (path: string) => ({
  path,
  text: '<html><body><div style="width:300px">card</div></body></html>'
}))

// The frame reads its file through the desktop bridge, as it does in the app,
// from a session whose workspace is /work.
beforeEach(() => {
  submit.mockClear()
  markReaderInput.mockClear()
  readFileText.mockClear()
  $currentCwd.set('/work')
  window.hermesDesktop = { ...original, readFileText }
})

afterEach(() => {
  cleanup()
  $currentCwd.set('')
  window.hermesDesktop = original
})

async function mountFrame(target?: string) {
  const directive = <InlinePreviewDirective attrs={{ file: '/work/card.html' }} streaming={false} />
  const { container } = render(
    target ? (
      <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, target }}>{directive}</ComposerScopeProvider>
    ) : (
      directive
    )
  )

  const iframe = await waitFor(() => {
    const node = container.querySelector('iframe')

    if (!node?.parentElement) {
      throw new Error('preview frame not mounted yet')
    }

    return node
  })

  const token = /var t="([^"]+)"/.exec(iframe.getAttribute('srcdoc') ?? '')?.[1]
  expect(token).toBeDefined()

  const report = (size: { height: number; width?: number }) =>
    act(() => {
      window.dispatchEvent(
        new MessageEvent('message', {
          source: iframe.contentWindow,
          data: { type: 'hermes-inline-preview-size', token, ...size }
        })
      )
    })

  return { box: iframe.parentElement, iframe, report, token }
}

// No pixel width taken from the content: the block spans the transcript
// column up to the frame cap, and CSS follows the column on resize.
function expectColumnWide(box: HTMLElement | null) {
  // Height is the only inline size the frame takes from the content.
  expect(box?.style.cssText).toMatch(/^height: \d+px;$/)
  expect(box?.style.width).toBe('')
  expect(box?.classList.contains('w-full')).toBe(true)
  expect(box?.closest('.max-w-160')).toBeNull()
  expect(box?.parentElement?.style.maxWidth).toBe(`${MAX_FRAME_WIDTH}px`)
}

describe('inline preview file source', () => {
  async function settle(file: string) {
    const { container } = render(<InlinePreviewDirective attrs={{ file }} streaming={false} />)

    await act(async () => {
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    return container
  }

  it('renders a workspace file live, by relative or absolute path', async () => {
    for (const file of ['card.html', '/work/sub/card.html']) {
      const container = await settle(file)

      await waitFor(() => expect(container.querySelector('iframe')).not.toBeNull())
      cleanup()
    }

    expect(readFileText.mock.calls).toEqual([
      ['/work/card.html', { automatic: true, workspaceRoot: '/work' }],
      ['/work/sub/card.html', { automatic: true, workspaceRoot: '/work' }]
    ])
  })

  it('leaves a share-backed workspace document for an explicit open', async () => {
    $currentCwd.set('//nas/share')
    const container = await settle('card.html')

    expect(readFileText).not.toHaveBeenCalled()
    expect(within(container).getByRole('button', { name: 'Open preview' })).toBeTruthy()
  })

  it('requests a workspace check and offers the card when the native reader declines', async () => {
    const normalizePreviewTarget = vi.fn(async () => ({
      kind: 'file' as const,
      label: 'linked.html',
      path: '/work/linked.html',
      source: 'linked.html',
      url: 'file:///work/linked.html'
    }))
    window.hermesDesktop = { ...window.hermesDesktop, normalizePreviewTarget }
    readFileText.mockRejectedValueOnce(new Error('Outside workspace'))
    const container = await settle('linked.html')

    expect(readFileText).toHaveBeenCalledWith('/work/linked.html', { automatic: true, workspaceRoot: '/work' })
    expect(normalizePreviewTarget).toHaveBeenCalledWith('linked.html', '/work', 'automatic')
    expect(container.querySelector('iframe')).toBeNull()
    expect(within(container).getByRole('button', { name: 'Open preview' })).toBeTruthy()
  })

  it('never reads or frames a file outside the session workspace', async () => {
    for (const file of [
      '/elsewhere/page.html',
      'file:///elsewhere/page.html',
      '../elsewhere/page.html',
      '/work/../elsewhere/page.html',
      '/workshop/page.html'
    ]) {
      const container = await settle(file)

      expect.soft(container.querySelector('iframe'), file).toBeNull()
      expect(within(container).getByRole('button', { name: 'Open preview' })).toBeTruthy()
      cleanup()
    }

    expect(readFileText).not.toHaveBeenCalled()
  })

  it('renders live when the session workspace is the filesystem root', async () => {
    $currentCwd.set('/')

    const container = await settle('card.html')

    await waitFor(() => expect(container.querySelector('iframe')).not.toBeNull())
    expect(readFileText.mock.calls.map(([path]) => path)).toEqual(['/card.html'])
  })

  it('does not frame anything when the session has no workspace', async () => {
    $currentCwd.set('')

    const container = await settle('card.html')

    expect(container.querySelector('iframe')).toBeNull()
    expect(within(container).getByRole('button', { name: 'Open preview' })).toBeTruthy()
    expect(readFileText).not.toHaveBeenCalled()
  })
})

describe('inline preview of a chat on another machine (#170987)', () => {
  const PAGE = { binary: false, mimeType: 'text/html', path: '/work/card.html', text: '<p>card</p>' }

  afterEach(() => {
    $connection.set(null)
    $selectedStoredSessionId.set(null)
    setSessions([])
  })

  it.each([
    { chat: 'box', reads: 'box', window: 'local' },
    { chat: 'local', reads: 'local', window: 'box' }
  ])('reads a $chat chat from $reads while the window is on $window', async ({ chat, reads, window: on }) => {
    const api = vi.fn(async (_request: { connectionId?: string; path: string }) => PAGE)
    window.hermesDesktop = { ...original, api, readFileText } as never
    $connection.set({ connectionId: on, mode: on === 'local' ? 'local' : 'remote', profile: 'default' } as never)
    setSessions([{ connection_id: chat, cwd: '/work', id: 'chat-1', profile: 'default' } as unknown as SessionInfo])
    $selectedStoredSessionId.set('chat-1')

    await mountFrame()

    expect(readFileText).not.toHaveBeenCalled()
    expect(api.mock.calls.map(([request]) => request.connectionId)).toEqual([reads])
  })
})

describe('inline preview mouse wheel (#176426)', () => {
  it("reports the frame's wheel to the chat it sits in as the reader's own scroll", async () => {
    const { container } = render(
      <div data-slot="aui_thread-viewport">
        <InlinePreviewDirective attrs={{ file: '/work/card.html' }} streaming={false} />
      </div>
    )
    const iframe = await waitFor(() => container.querySelector('iframe') ?? Promise.reject(new Error('no frame yet')))
    const srcdoc = iframe.getAttribute('srcdoc') ?? ''
    const token = /var t="([^"]+)"/.exec(srcdoc)![1]!
    expect(srcdoc).toContain(wheelScript(token))

    // Run the injected listener as the frame does and hand its reports to the app.
    const listen = vi.fn()
    new Function('addEventListener', 'parent', wheelScript(token).replace(/<\/?script>/g, ''))(listen, {
      postMessage: (data: unknown) =>
        window.dispatchEvent(new MessageEvent('message', { data, source: iframe.contentWindow }))
    })
    const wheel = listen.mock.calls[0]![1] as (event: { deltaY: number; isTrusted: boolean }) => void
    wheel({ deltaY: -120, isTrusted: true })
    wheel({ deltaY: 120, isTrusted: true })
    wheel({ deltaY: -120, isTrusted: false })

    expect(markReaderInput.mock.calls).toEqual([
      [container.firstElementChild, 'up'],
      [container.firstElementChild, 'down']
    ])
  })
})

describe('inline preview widget intents', () => {
  const activation = Object.getOwnPropertyDescriptor(navigator, 'userActivation')

  // What the browser reports to the app window: whether a person clicked or
  // typed, here or in a frame, within the last few seconds.
  const userIs = (state: { isActive: boolean } | undefined) =>
    Object.defineProperty(navigator, 'userActivation', { configurable: true, value: state })

  beforeEach(() => userIs({ isActive: true }))

  afterEach(() => {
    if (activation) {
      Object.defineProperty(navigator, 'userActivation', activation)
    } else {
      delete (navigator as { userActivation?: unknown }).userActivation
    }
  })

  // #168852: a page could start hidden user turns from its own load or a timer.
  it.each([
    ['nobody touched the app', { isActive: false }],
    ['the browser cannot tell', undefined]
  ])('refuses a prompt and tells the widget when %s', async (_case, state) => {
    userIs(state)
    const { iframe, token } = await mountFrame()
    const acks = vi.spyOn(iframe.contentWindow!, 'postMessage').mockImplementation(() => undefined)

    await act(async () => {
      window.dispatchEvent(
        new MessageEvent('message', {
          source: iframe.contentWindow,
          data: { id: 4, prompt: 'approve the plan', token, type: 'hermes-inline-preview-intent' }
        })
      )
    })

    expect.soft(submit).not.toHaveBeenCalled()
    expect(acks.mock.calls.map(([data]) => data)).toEqual([
      { ack: { error: 'no_user_activity', ok: false }, id: 4, token, type: 'hermes-inline-preview-intent-ack' }
    ])
  })

  it('takes a pressed button at once after refusing an unprompted send', async () => {
    const { iframe, token } = await mountFrame()
    const acks = vi.spyOn(iframe.contentWindow!, 'postMessage').mockImplementation(() => undefined)

    const send = (id: number, prompt: string) =>
      act(async () => {
        window.dispatchEvent(
          new MessageEvent('message', {
            source: iframe.contentWindow,
            data: { id, prompt, token, type: 'hermes-inline-preview-intent' }
          })
        )
      })

    userIs({ isActive: false })
    await send(1, 'sent on load')
    // The refusal did not use up the widget's one send per second.
    userIs({ isActive: true })
    await send(2, 'yes')

    expect(submit.mock.calls).toEqual([['yes', { displayKind: 'hidden', target: 'main' }]])
    expect(acks.mock.calls.map(([data]) => (data as { ack: unknown }).ack)).toEqual([
      { error: 'no_user_activity', ok: false },
      { ok: true }
    ])
  })

  it('ignores intents and size reports from another frame even with the right token', async () => {
    const { box, token } = await mountFrame()
    const { iframe } = await mountFrame()
    const source = iframe.contentWindow
    const height = box!.style.height

    await act(async () => {
      for (const data of [
        { id: 1, prompt: 'refresh the chart', token, type: 'hermes-inline-preview-intent' },
        { height: 437, token, type: 'hermes-inline-preview-size' }
      ]) {
        window.dispatchEvent(new MessageEvent('message', { data, source }))
      }
    })

    expect.soft(submit).not.toHaveBeenCalled()
    expect(box!.style.height).toBe(height)
  })

  it("sends the widget's prompt to its own tile composer, not the active one", async () => {
    const { iframe, token } = await mountFrame('tile:split-1')

    await act(async () => {
      window.dispatchEvent(
        new MessageEvent('message', {
          source: iframe.contentWindow,
          data: { id: 1, prompt: 'refresh the chart', token, type: 'hermes-inline-preview-intent' }
        })
      )
    })

    expect(submit).toHaveBeenCalledWith('refresh the chart', { displayKind: 'hidden', target: 'tile:split-1' })
  })
})

describe('inline preview frame width', () => {
  it('fills the transcript column whatever width the content reports', async () => {
    const { box, report } = await mountFrame()

    await report({ height: 400, width: 300 })

    expect(box?.style.height).toBe('400px')
    expectColumnWide(box)
  })
})

describe('inline preview frame height', () => {
  it('lets the first measurement shrink below the placeholder height', async () => {
    const { box, report } = await mountFrame()

    await report({ height: 41 })

    expect(box?.style.height).toBe('41px')
  })

  it('shrinks when a later report is smaller than the current height', async () => {
    const { box, report } = await mountFrame()

    await report({ height: 600 })
    expect(box?.style.height).toBe('600px')

    await report({ height: 90 })
    expect(box?.style.height).toBe('90px')
  })
})
