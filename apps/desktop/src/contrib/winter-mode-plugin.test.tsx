// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { TooltipProvider } from '@/components/ui/tooltip'
import { CHAT_OVERLAY_AREA, type ChatOverlay, ChatOverlayContext } from '@/lib/chat-overlay'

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

function show(overrides: Partial<ChatOverlay> = {}) {
  const contribution = registry.getArea(CHAT_OVERLAY_AREA).find(item => item.source === 'plugin:winter-mode')
  return render(
    <TooltipProvider>
      <ChatOverlayContext value={{ chat: { ...chat, ...overrides }, reserve: () => () => {} }}>
        {contribution?.render && <ContribRender render={contribution.render} />}
      </ChatOverlayContext>
    </TooltipProvider>
  )
}

afterEach(async () => {
  cleanup()
  await setPluginEnabled('winter-mode', false)
  localStorage.clear()
  vi.useRealTimers()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('bundled Winter Mode plugin', () => {
  async function start(date: string) {
    vi.useFakeTimers({ now: new Date(date), toFake: ['Date'] })
    // jsdom draws nothing: a context that swallows every call, and a still scene.
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(context)
    vi.stubGlobal('Path2D', function Path2D() {
      return context
    })
    vi.stubGlobal('matchMedia', () => ({ matches: true, addEventListener() {}, removeEventListener() {} }))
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

  it('shows nothing outside the season', async () => {
    await start('2027-07-01T12:00')
    show()
    expect(screen.queryByRole('button')).toBeNull()
  })
})
