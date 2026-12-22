// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { chooseOverlaySide, computeOverlayLayout } from '@/components/pet/pet-pixel-chrome'
import { setPetInfo } from '@/store/pet'
import { resetPetChat } from '@/store/pet-chat'
import { DEFAULT_PET_GREETINGS } from '@/store/pet-greetings'
import { $petChatOpen, setPetChatOpen } from '@/store/pet-overlay'
import { resetPetPluginMessages } from '@/store/pet-plugin-messages'
import { $busy } from '@/store/session'

// The sprite is a canvas jsdom can't paint, and the hearts field is pure
// cosmetics; the companion panel under test is DOM.
vi.mock('@/components/pet/pet-sprite', () => ({
  PetSprite: () => <canvas aria-label="Boba pet" />,
  roamWalkRow: () => ({ mirror: false, row: undefined })
}))
vi.mock('@/components/chat/vibe-hearts', () => ({
  PetHeartField: () => null,
  playVibeHearts: vi.fn()
}))

import {
  CHAT_CUE_TTL_MS,
  DOUBLE_CLICK_WINDOW_MS,
  EXPRESSION_TTL_MS,
  PetOverlayApp
} from './pet-overlay-app'

const PET = { displayName: 'Boba', enabled: true, frameH: 208, frameW: 192, scale: 0.33, spritesheetBase64: 'stub' }
const ALL_GREETINGS = Object.values(DEFAULT_PET_GREETINGS).flat()

function installApi() {
  const controls: Array<Record<string, unknown>> = []
  let onState: ((payload: Record<string, unknown>) => void) | null = null
  const api = {
    control: vi.fn((payload: Record<string, unknown>) => {
      controls.push(payload)
    }),
    onState: (cb: (payload: Record<string, unknown>) => void) => {
      onState = cb

      return () => {
        onState = null
      }
    },
    setBounds: vi.fn(),
    setFocusable: vi.fn(),
    setIgnoreMouse: vi.fn()
  }

  ;(window as unknown as { hermesDesktop: unknown }).hermesDesktop = { petOverlay: api }

  return { api, controls, fire: (payload: Record<string, unknown>) => act(() => onState?.(payload)) }
}

describe('PetOverlayApp companion chatbox', () => {
  let env: ReturnType<typeof installApi>

  beforeEach(() => {
    env = installApi()
    localStorage.clear()
    resetPetChat()
    resetPetPluginMessages()
    setPetInfo(PET)
    setPetChatOpen(false)
    $busy.set(false)
  })

  afterEach(() => {
    cleanup()
    resetPetChat()
    setPetInfo({ enabled: false })
    setPetChatOpen(false)
    localStorage.clear()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    vi.restoreAllMocks()
  })

  const openState = (overrides: Record<string, unknown> = {}) =>
    env.fire({
      info: PET,
      activity: {},
      busy: false,
      awaiting: false,
      unread: false,
      reaction: null,
      pluginMessages: [],
      chatOpen: true,
      chatSessionId: 's1',
      chatMessages: [],
      ...overrides
    })

  it('renders the panel with the pushed thread and no greeting when history exists', () => {
    render(<PetOverlayApp />)
    openState({
      chatMessages: [
        { id: 'm1', role: 'user', text: 'what happened?', at: 1 },
        { id: 'm2', role: 'pet', text: 'The parser refactor.', at: 2 }
      ]
    })

    const panel = screen.getByLabelText('Pet companion chat')
    expect(panel.textContent).toContain('what happened?')
    expect(panel.textContent).toContain('The parser refactor.')
    expect(ALL_GREETINGS.some(greeting => panel.textContent?.includes(greeting))).toBe(false)
  })

  it('greets a fresh open (empty thread) with a pool line', () => {
    render(<PetOverlayApp />)
    openState()

    const panel = screen.getByLabelText('Pet companion chat')
    expect(ALL_GREETINGS.some(greeting => panel.textContent?.includes(greeting))).toBe(true)
  })

  it('sends a typed question as pet-ask and clears the draft', () => {
    render(<PetOverlayApp />)
    openState()

    const input = screen.getByLabelText('Ask the pet about this session')
    fireEvent.change(input, { target: { value: 'explain the last error' } })
    fireEvent.keyDown(input, { key: 'Enter' })

    expect(env.controls.some(c => c.type === 'pet-ask' && c.text === 'explain the last error')).toBe(true)
    expect((input as HTMLInputElement).value).toBe('')
  })

  it('expand toggles phone size, Escape minimizes, and close sends chat-close', () => {
    render(<PetOverlayApp />)
    openState()

    const panel = screen.getByLabelText('Pet companion chat')
    expect(panel.getAttribute('data-expanded')).toBe('false')

    fireEvent.click(screen.getByLabelText('Expand pet chat'))
    expect(panel.getAttribute('data-expanded')).toBe('true')

    fireEvent.click(screen.getByLabelText('Restore compact pet chat'))
    expect(panel.getAttribute('data-expanded')).toBe('false')

    fireEvent.keyDown(screen.getByLabelText('Ask the pet about this session'), { key: 'Escape' })
    fireEvent.click(screen.getByLabelText('Close pet chat (the pet rests)'))

    expect(env.controls.some(c => c.type === 'chat-minimize')).toBe(true)
    expect(env.controls.some(c => c.type === 'chat-close')).toBe(true)
  })

  it('single click shows surprise (! + Message Icon + ?), double click shows Message Icon only, rapid click shows dizzy eyes + stars, and none auto-open chat', () => {
    vi.useFakeTimers()
    try {
      render(<PetOverlayApp />)
      openState({ chatOpen: false })

      const petCanvas = screen.getByLabelText('Boba pet')
      const clickPet = () => {
        fireEvent.pointerDown(petCanvas, { button: 0, screenX: 100, screenY: 100 })
        fireEvent.pointerUp(petCanvas, { button: 0, screenX: 100, screenY: 100 })
      }

      // 1. Single click -> surprise expression (floating ! + Message Icon + ?)
      clickPet()
      act(() => {
        vi.advanceTimersByTime(DOUBLE_CLICK_WINDOW_MS + 20)
      })
      expect(env.controls.some(c => c.type === 'chat-open')).toBe(false)
      expect(screen.getByLabelText('Pet surprised expression')).toBeTruthy()
      expect(screen.getByLabelText('Open pet chat')).toBeTruthy()
      expect(screen.getByLabelText('Question mark')).toBeTruthy()

      // Let expression return to idle
      act(() => {
        vi.advanceTimersByTime(EXPRESSION_TTL_MS + 50)
      })
      expect(screen.queryByLabelText('Pet surprised expression')).toBeNull()

      // 2. Double click -> attention expression (Message Icon only, NO ?)
      clickPet()
      act(() => {
        vi.advanceTimersByTime(80)
      })
      clickPet()
      expect(env.controls.some(c => c.type === 'chat-open')).toBe(false)
      expect(screen.getByLabelText('Pet attention expression')).toBeTruthy()
      expect(screen.getByLabelText('Open pet chat')).toBeTruthy()
      expect(screen.queryByLabelText('Question mark')).toBeNull()

      // 3. Rapid click (3rd click within window) -> dizzy stars + Message Icon + Dizzy (no dizzy eyes)
      act(() => {
        vi.advanceTimersByTime(80)
      })
      clickPet()
      expect(env.controls.some(c => c.type === 'chat-open')).toBe(false)
      expect(screen.getByLabelText('Pet dizzy expression')).toBeTruthy()
      expect(screen.queryByLabelText('Dizzy pet eyes')).toBeNull()
      expect(screen.getByLabelText('Dizzy symbol')).toBeTruthy()

      // Explicitly clicking the message icon opens chat
      fireEvent.click(screen.getByLabelText('Open pet chat'))
      expect(env.controls.some(c => c.type === 'chat-open')).toBe(true)
    } finally {
      vi.useRealTimers()
    }
  })

  it('auto-dismisses the chat icon bubble after its timeout so it does not stay permanently', () => {
    vi.useFakeTimers()
    try {
      render(<PetOverlayApp />)
      openState({ chatOpen: false })

      const petCanvas = screen.getByLabelText('Boba pet')
      fireEvent.pointerDown(petCanvas, { button: 0, screenX: 100, screenY: 100 })
      fireEvent.pointerUp(petCanvas, { button: 0, screenX: 100, screenY: 100 })
      act(() => {
        vi.advanceTimersByTime(DOUBLE_CLICK_WINDOW_MS + 20)
      })
      expect(screen.getByLabelText('Open pet chat')).toBeTruthy()

      act(() => {
        vi.advanceTimersByTime(CHAT_CUE_TTL_MS + 50)
      })
      expect(screen.queryByLabelText('Open pet chat')).toBeNull()
    } finally {
      vi.useRealTimers()
    }
  })

  it('applies the layout pushed from Settings without showing a layout toggle button inside the chatbox', () => {
    render(<PetOverlayApp />)
    openState({ chatSessionId: 's1', chatMessages: [{ id: 'm1', role: 'pet', text: 'hello there', at: 1 }] })

    const root = screen.getByLabelText('Pet companion chat').closest('.pet-px-root')
    expect(screen.queryByLabelText('Switch pet chat theme')).toBeNull()
    expect(root?.getAttribute('data-pet-style')).toBe('pixel')

    openState({ chatLayout: 'hermes', chatSessionId: 's1', chatMessages: [{ id: 'm1', role: 'pet', text: 'hello there', at: 1 }] })

    expect(root?.getAttribute('data-pet-style')).toBe('hermes')
    expect(screen.getByLabelText('Pet companion chat').textContent).toContain('hello there')
  })

  it('shows sent message immediately, lets clicking the thinking bubble reopen chat, and surfaces send errors inline', () => {
    render(<PetOverlayApp />)
    openState({ chatOpen: true, chatSessionId: 's1', chatMessages: [] })

    const input = screen.getByLabelText('Ask the pet about this session')
    fireEvent.change(input, { target: { value: 'status?' } })
    fireEvent.keyDown(input, { key: 'Enter' })

    // 1. Sent message is immediately visible in the thread
    expect(screen.getByLabelText('Pet companion chat').textContent).toContain('status?')
    expect(screen.getByLabelText('Pet is thinking')).toBeTruthy()

    // 2. Closing while thinking keeps the "..." bubble clickable to reopen immediately
    openState({ chatOpen: false, chatSessionId: 's1', chatMessages: [] })
    const thinkingBtn = screen.getByLabelText('Pet is thinking (click to open chat)')
    fireEvent.click(thinkingBtn)
    expect(env.controls.some(c => c.type === 'chat-open')).toBe(true)

    // 3. A send error from the bridge clears thinking and displays inline
    openState({
      chatOpen: true,
      chatSessionId: 's1',
      chatMessages: [],
      pluginMessages: [{ key: 'pet:m1', pluginId: 'pet', pluginName: 'Boba', seq: 1, text: "couldn't ask: no active session", tone: 'error' }]
    })
    expect(screen.queryByLabelText('Pet is thinking')).toBeNull()
    expect(screen.getByLabelText('Pet companion chat').textContent).toContain("couldn't ask: no active session")
    const msgNodes = screen.getByLabelText('Pet companion chat').querySelectorAll('.pet-px-chat-msg')
    expect(msgNodes.length).toBeGreaterThan(0)
    for (const node of msgNodes) {
      expect(node.getAttribute('data-selectable-text')).toBe('true')
    }
  })

  it('shows thinking dots on send and keeps the "!" bubble until clicked when an answer arrives while closed', () => {
    render(<PetOverlayApp />)
    openState({ chatOpen: true, chatSessionId: 's1', chatMessages: [] })

    const input = screen.getByLabelText('Ask the pet about this session')
    fireEvent.change(input, { target: { value: 'status?' } })
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(screen.getByLabelText('Pet is thinking')).toBeTruthy()

    // User closes/minimizes while waiting, then answer arrives
    openState({ chatOpen: false, chatSessionId: 's1', chatMessages: [] })
    openState({
      chatOpen: false,
      chatSessionId: 's1',
      chatMessages: [
        { id: 'u1', role: 'user', text: 'status?', at: 1 },
        { id: 'p1', role: 'pet', text: 'All tests pass.', at: 2 }
      ]
    })

    // Stays as "!" bubble until explicitly clicked
    const exclaimBtn = screen.getByLabelText('Open pet answer')
    expect(exclaimBtn).toBeTruthy()
    expect(env.controls.some(c => c.type === 'chat-open')).toBe(false)

    fireEvent.click(exclaimBtn)
    expect(env.controls.some(c => c.type === 'chat-open')).toBe(true)
  })

  it('swaps the thread when the focused session changes (session following)', () => {
    render(<PetOverlayApp />)
    openState({
      chatSessionId: 's1',
      chatMessages: [{ id: 'm1', role: 'pet', text: 'thread one', at: 1 }]
    })
    expect(screen.getByLabelText('Pet companion chat').textContent).toContain('thread one')

    openState({
      chatSessionId: 's2',
      chatMessages: [{ id: 'm2', role: 'pet', text: 'thread two', at: 2 }]
    })

    const panel = screen.getByLabelText('Pet companion chat')
    expect(panel.textContent).toContain('thread two')
    expect(panel.textContent).not.toContain('thread one')
  })

  it('does not render the panel when the pushed state says chat is closed', () => {
    render(<PetOverlayApp />)
    openState({ chatOpen: false })

    expect(screen.queryByLabelText('Pet companion chat')).toBeNull()
    expect($petChatOpen.get()).toBe(false)
  })
})

describe('chooseOverlaySide (4-way screen-edge placement)', () => {
  const screen = { availLeft: 0, availTop: 0, availWidth: 1920, availHeight: 1080 }

  it('places bubble to the left when pet is near the right edge', () => {
    expect(
      chooseOverlaySide({ petScreenX: 1800, petScreenY: 500, petW: 64, petH: 56, boxW: 316, boxH: 300, screen })
    ).toBe('left')
  })

  it('places bubble to the right when pet is near the left edge', () => {
    expect(
      chooseOverlaySide({ petScreenX: 40, petScreenY: 500, petW: 64, petH: 56, boxW: 316, boxH: 300, screen })
    ).toBe('right')
  })

  it('flips bubble below when pet is near the top edge', () => {
    expect(
      chooseOverlaySide({ petScreenX: 900, petScreenY: 40, petW: 64, petH: 56, boxW: 316, boxH: 300, screen })
    ).toBe('below')
  })

  it('defaults to above when pet is centered with room above', () => {
    expect(
      chooseOverlaySide({ petScreenX: 900, petScreenY: 700, petW: 64, petH: 56, boxW: 316, boxH: 300, screen })
    ).toBe('above')
  })
})

describe('computeOverlayLayout (multi-monitor bounds & dynamic tail)', () => {
  it('keeps the bubble strictly on Monitor 2 (availLeft = 1920) when pet is near its left edge', () => {
    const monitor2 = { availLeft: 1920, availTop: 0, availWidth: 1920, availHeight: 1080 }
    const layout = computeOverlayLayout({
      petScreenX: 1940,
      petScreenY: 500,
      petW: 64,
      petH: 56,
      boxW: 316,
      boxH: 300,
      screen: monitor2
    })

    expect(layout.side).toBe('right')
    expect(layout.bounds.x).toBeGreaterThanOrEqual(monitor2.availLeft)
    expect(layout.bounds.x + layout.bounds.width).toBeLessThanOrEqual(monitor2.availLeft + monitor2.availWidth)
    expect(layout.tailPx).toBeGreaterThanOrEqual(18)
    expect(layout.tailPx).toBeLessThanOrEqual(300 - 18)
  })

  it('keeps the bubble strictly on a left-side monitor (availLeft = -1920) near its top-right corner', () => {
    const leftMonitor = { availLeft: -1920, availTop: 0, availWidth: 1920, availHeight: 1080 }
    const layout = computeOverlayLayout({
      petScreenX: -80,
      petScreenY: 16,
      petW: 64,
      petH: 56,
      boxW: 316,
      boxH: 300,
      screen: leftMonitor
    })

    expect(layout.side).toBe('left')
    expect(layout.bounds.x).toBeGreaterThanOrEqual(leftMonitor.availLeft)
    expect(layout.bounds.x + layout.bounds.width).toBeLessThanOrEqual(leftMonitor.availLeft + leftMonitor.availWidth)
    expect(layout.bounds.y).toBeGreaterThanOrEqual(leftMonitor.availTop)
    // Pet screen coordinates must stay pinned (0px jump) when bubble opens
    expect(layout.bounds.x + layout.petLocalX).toBe(-80)
    expect(layout.bounds.y + layout.petLocalY).toBe(16)
    expect(layout.tailPx).toBeGreaterThanOrEqual(16)
    expect(layout.tailPx).toBeLessThanOrEqual(300 - 16)
  })
})

describe('PetOverlayApp roaming mode (pushed from Settings)', () => {
  let env: ReturnType<typeof installApi>
  let getDesktopInfo: ReturnType<typeof vi.fn>

  const HOST = { bounds: { x: 200, y: 150, width: 900, height: 600 }, minimized: false, visible: true }
  const DISPLAY = { id: 1, workArea: { x: 0, y: 0, width: 1920, height: 1040 } }

  const push = (roamMode: string | undefined, extra: Record<string, unknown> = {}) =>
    env.fire({
      activity: {},
      awaiting: false,
      busy: false,
      chatOpen: false,
      info: PET,
      pluginMessages: [],
      reaction: null,
      roamMode,
      unread: false,
      ...extra
    })

  // One idle beat is at most 13s (PAUSE_DWELL.maxMs); advance past it.
  const idleBeat = () => act(async () => void (await vi.advanceTimersByTimeAsync(14_000)))

  beforeEach(() => {
    vi.useFakeTimers()
    env = installApi()
    getDesktopInfo = vi.fn(async () => ({ displays: [DISPLAY], host: HOST }))
    ;(env.api as unknown as { getDesktopInfo: unknown }).getDesktopInfo = getDesktopInfo
    localStorage.clear()
    resetPetChat()
    resetPetPluginMessages()
    setPetInfo(PET)
    setPetChatOpen(false)
    $busy.set(false)
    vi.spyOn(Math, 'random').mockReturnValue(0.65)
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    resetPetChat()
    setPetInfo({ enabled: false })
    setPetChatOpen(false)
    localStorage.clear()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
    vi.restoreAllMocks()
  })

  it('Roaming Disabled keeps the pet stationary — it never even asks where it may roam', async () => {
    render(<PetOverlayApp />)
    push('off')
    await idleBeat()

    expect(getDesktopInfo).not.toHaveBeenCalled()
  })

  it('stays stationary before the first push (no mode known yet)', async () => {
    render(<PetOverlayApp />)
    push(undefined)
    await idleBeat()

    expect(getDesktopInfo).not.toHaveBeenCalled()
  })

  it('Desktop Roaming asks the main process for every display and moves the overlay window', async () => {
    render(<PetOverlayApp />)
    push('desktop')

    const before = env.api.setBounds.mock.calls.length

    await idleBeat()

    expect(getDesktopInfo).toHaveBeenCalled()
    expect(env.api.setBounds.mock.calls.length).toBeGreaterThan(before)
  })

  it('Window-Only Roaming pauses while the Hermes window is minimized (and never falls back to the desktop)', async () => {
    getDesktopInfo.mockResolvedValue({ displays: [DISPLAY], host: { ...HOST, minimized: true } })
    render(<PetOverlayApp />)
    push('window')

    const before = env.api.setBounds.mock.calls.length

    await idleBeat()

    expect(getDesktopInfo).toHaveBeenCalled()
    expect(env.api.setBounds.mock.calls.length).toBe(before)
  })

  it('switching the mode live off stops roaming without remounting', async () => {
    render(<PetOverlayApp />)
    push('desktop')
    await idleBeat()

    push('off')

    const calls = getDesktopInfo.mock.calls.length

    await idleBeat()

    expect(getDesktopInfo.mock.calls.length).toBe(calls)
  })

  it('an open chatbox pauses roaming (the panel never fights the pet for the window)', async () => {
    render(<PetOverlayApp />)
    push('desktop', { chatOpen: true, chatSessionId: 's1', chatMessages: [] })
    await idleBeat()

    expect(getDesktopInfo).not.toHaveBeenCalled()
  })

  it('layout changes do not disturb the roaming mode', async () => {
    render(<PetOverlayApp />)
    push('desktop', { chatLayout: 'hermes' })
    push('desktop', { chatLayout: 'pixel' })
    await idleBeat()

    expect(getDesktopInfo).toHaveBeenCalled()
  })
})
