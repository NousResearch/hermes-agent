// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { TooltipProvider } from '@/components/ui/tooltip'
import { CHAT_OVERLAY_AREA, type ChatOverlay, ChatOverlayContext } from '@/lib/chat-overlay'

// @ts-expect-error -- a runtime plugin is plain JavaScript without types
import { snowfallOf } from '../plugins/winter-mode/plugin.js'

import { discoverBundledPlugins } from './plugins'
import { $pluginDecisions, $pluginRecords, setPluginEnabled } from './plugins-store'
import { ContribRender } from './react/boundary'
import { registry } from './registry'

vi.mock('./runtime-loader', () => ({ watchRuntimePlugins: vi.fn() }))

const chat: ChatOverlay = {
  busy: false,
  composer: { left: 100, top: 300, width: 600 },
  focusComposer: () => {},
  focused: true,
  height: 700,
  landing: true,
  onActivity: () => () => {},
  playTextEffect: () => () => {},
  scrolledUp: false,
  sessionId: null,
  width: 800
}

const context: never = new Proxy({} as never, {
  get: (_, key) => () => (key === 'getImageData' ? { data: [0, 0, 0, 255] } : undefined),
  set: () => true
})

const reserve = vi.fn((_pixels: number) => () => {})
const clearance = () => reserve.mock.lastCall?.[0]

interface Pane {
  conversation?: string
  loading?: boolean
  notice?: boolean
}

function pane(overrides: Partial<ChatOverlay> = {}, { conversation, loading = false, notice = false }: Pane = {}) {
  const contribution = registry.getArea(CHAT_OVERLAY_AREA).find(item => item.source === 'plugin:winter-mode')
  return (
    <TooltipProvider>
      <div data-chat-surface="" data-composer-conversation={conversation}>
        <div data-slot="thread">{loading && <div data-slot="transcript-placeholder" />}</div>
        <div data-slot="composer-dock">
          <div data-slot="composer-above">{notice && <div data-slot="composer-connection-notice" />}</div>
          <div data-slot="composer-surface" />
        </div>
        <ChatOverlayContext value={{ chat: { ...chat, ...overrides }, reserve }}>
          {contribution?.render && <ContribRender render={contribution.render} />}
        </ChatOverlayContext>
      </div>
    </TooltipProvider>
  )
}

const show = (...args: Parameters<typeof pane>) => render(pane(...args))

afterEach(async () => {
  cleanup()
  await setPluginEnabled('winter-mode', false)
  localStorage.clear()
  reserve.mockClear()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('bundled Winter Mode plugin', () => {
  async function start(date: string, reducedMotion = true) {
    vi.useFakeTimers({ now: new Date(date), toFake: ['Date'] })
    // jsdom draws nothing: a context that swallows every call.
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context)
    vi.stubGlobal('Path2D', function Path2D() {
      return context
    })
    vi.stubGlobal('matchMedia', () => ({ matches: reducedMotion, addEventListener() {}, removeEventListener() {} }))
    $pluginDecisions.set({ kanban: false, 'hermes-bots': false })
    discoverBundledPlugins()
    await setPluginEnabled('winter-mode', true)
    expect($pluginRecords.get()['winter-mode']).toMatchObject({ kind: 'bundled', status: 'loaded' })
  }

  it('offers one button in a new chat in December, and no snow until it is pressed', async () => {
    await start('2027-12-24T12:00')
    const { container } = show()
    const button = screen.getByRole('button', { name: 'Snow in new chats' })
    expect(screen.getAllByRole('button')).toHaveLength(1)
    expect(button.getAttribute('aria-pressed')).toBe('false')
    expect(container.querySelector('canvas')).toBeNull()

    fireEvent.click(button)
    expect(button.getAttribute('aria-pressed')).toBe('true')
    expect(container.querySelector('canvas')).not.toBeNull()
    expect(localStorage.getItem('hermes.plugin.winter-mode.newChat')).toBe('true')
  })

  it('leaves running chats alone until someone wants snow', async () => {
    await start('2027-12-24T12:00')
    show({ landing: false, sessionId: 'a' })
    expect(screen.queryByRole('button')).toBeNull()
  })

  it('leaves a notice above the composer uncovered', async () => {
    localStorage.setItem('hermes.plugin.winter-mode.newChat', 'true')
    await start('2027-12-24T12:00')
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      const boxes: Record<string, DOMRect> = {
        'composer-above': new DOMRect(95, 300, 610, 40),
        'composer-connection-notice': new DOMRect(100, 300, 200, 34),
        'composer-surface': new DOMRect(100, 340, 600, 54)
      }
      return boxes[this.dataset.slot ?? ''] ?? new DOMRect(0, 0, 800, 700)
    })
    const { container } = show({}, { notice: true })
    const layer = () => container.querySelector('canvas')!.parentElement!
    expect(layer().style.clipPath).toContain('M100 300h200')
    await act(async () => container.querySelector('[data-slot="composer-connection-notice"]')!.remove())
    expect(layer().style.clipPath).toBe('')
  })

  it('treats a new chat that is not centred as a new chat', async () => {
    localStorage.setItem('hermes.plugin.winter-mode.newChat', 'true')
    await start('2027-12-24T12:00')
    const { container } = show({ landing: false })
    expect(screen.getByRole('button', { name: 'Snow in new chats' }).getAttribute('aria-pressed')).toBe('true')
    expect(container.querySelector('canvas')).not.toBeNull()
    expect(clearance()).toBe(0)
  })

  it.each([
    { how: 'its transcript is loading', state: { loading: true } },
    { how: 'its transcript is already painted', state: { conversation: 'stored-a' } }
  ])('waits for the id of a resuming chat when $how', async ({ state }) => {
    localStorage.setItem('hermes.plugin.winter-mode.newChat', 'true')
    localStorage.setItem('hermes.plugin.winter-mode.chats', 'true')
    await start('2027-12-24T12:00')
    const { container, rerender } = show({ landing: false }, state)
    expect(screen.queryByRole('button', { name: 'Snow in new chats' })).toBeNull()
    expect(container.querySelector('canvas')).toBeNull()
    expect(clearance()).toBe(0)

    rerender(pane({ landing: false, sessionId: 'a' }, { conversation: 'stored-a' }))
    expect(container.querySelector('canvas')).not.toBeNull()
    expect(clearance()).toBeGreaterThan(0)
  })

  it('follows a new chat into a stored one without an id in between', async () => {
    localStorage.setItem('hermes.plugin.winter-mode.newChat', 'true')
    await start('2027-12-24T12:00')
    const { container } = show({ landing: false })
    expect(container.querySelector('canvas')).not.toBeNull()
    await act(async () => container.querySelector('[data-chat-surface]')!.setAttribute('data-composer-conversation', 'stored-a'))
    expect(container.querySelector('canvas')).toBeNull()
  })

  it('keeps the snow of the last chats only, and none once it is turned off', async () => {
    await start('2027-12-24T12:00')
    const first = snowfallOf('chat-0')
    expect(snowfallOf('chat-0')).toBe(first)
    for (let i = 1; i <= 100; i++) {
      snowfallOf(`chat-${i}`)
    }
    const last = snowfallOf('chat-100')
    expect(snowfallOf('chat-0')).not.toBe(first)
    expect(snowfallOf('chat-100')).toBe(last)
    await setPluginEnabled('winter-mode', false)
    expect(snowfallOf('chat-100')).not.toBe(last)
  })

  it.each([true, false])('with reduced motion %s it animates only when motion is welcome', async reducedMotion => {
    await start('2027-12-24T12:00', reducedMotion)
    const frames = vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(1)
    const { container } = show()
    expect(frames).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Snow in new chats' }))
    expect(container.querySelector('canvas')).not.toBeNull()
    expect(frames.mock.calls.length > 0).toBe(!reducedMotion)
  })

  it.each([
    ['2027-11-30T23:59', false],
    ['2027-12-01T00:00', true],
    ['2028-01-06T23:59', true],
    ['2028-01-07T00:00', false],
    ['2028-07-01T12:00', false]
  ])('on %s the season is open: %s', async (date, open) => {
    await start(date)
    show()
    expect(screen.queryAllByRole('button')).toHaveLength(open ? 1 : 0)
  })
})
