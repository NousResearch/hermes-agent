// @vitest-environment jsdom
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { notifyError } from '@/store/notifications'

import { useGeminiScreenShare } from './use-gemini-screen-share'

const mock = vi.hoisted(() => ({ state: null as null | { sharing: any; start: any; stop: any } }))

vi.mock('@/lib/gemini-screen-share', async () => {
  const { atom } = await import('nanostores')
  const sharing = atom(false)
  const start = vi.fn(async () => {
    sharing.set(true)
  })
  const stop = vi.fn(() => {
    sharing.set(false)
  })
  mock.state = { sharing, start, stop }
  return { $geminiScreenSharing: sharing, startGeminiScreenShare: () => start(), stopGeminiScreenShare: () => stop() }
})
vi.mock('@/store/notifications', () => ({ notifyError: vi.fn(), notify: vi.fn() }))

const wrapper = ({ children }: { children: React.ReactNode }) => (
  <I18nProvider configClient={null} initialLocale="en">
    {children}
  </I18nProvider>
)
const mount = (enabled = true, contextKey: string | null = 'chat-a', visible = true) =>
  renderHook(({ enabled, contextKey, visible }) => useGeminiScreenShare({ contextKey, enabled, visible }), {
    initialProps: { enabled, contextKey, visible },
    wrapper
  })

beforeEach(() => {
  mock.state!.sharing.set(false)
  mock.state!.start.mockClear()
  mock.state!.stop.mockClear()
  vi.mocked(notifyError).mockClear()
  Object.defineProperty(navigator, 'mediaDevices', {
    configurable: true,
    value: { getDisplayMedia: vi.fn() }
  })
})
afterEach(() => {
  cleanup()
  Reflect.deleteProperty(navigator, 'mediaDevices')
})

describe('useGeminiScreenShare', () => {
  it('stays quiet when the user dismisses the picker and reports other failures', async () => {
    const hook = mount()
    for (const name of ['AbortError', 'NotAllowedError']) {
      mock.state!.start.mockRejectedValueOnce(new DOMException('picker closed', name))
      act(() => hook.result.current.onStart())
      await act(async () => {})
      expect(notifyError).not.toHaveBeenCalled()
      expect(hook.result.current.active).toBe(false)
    }

    const failure = new Error('capture failed')
    mock.state!.start.mockRejectedValueOnce(failure)
    act(() => hook.result.current.onStart())
    await act(async () => {})
    expect(notifyError).toHaveBeenCalledWith(failure, 'Could not share your screen')
  })

  it('stops sharing immediately from the visible Stop control', async () => {
    const hook = mount()
    act(() => hook.result.current.onStart())
    await act(async () => {})
    expect(hook.result.current.active).toBe(true)
    act(() => hook.result.current.onStop())
    expect(mock.state!.stop).toHaveBeenCalledTimes(1)
    expect(hook.result.current.active).toBe(false)
  })

  it('stops when the chat switches, the call loses Gemini, or the composer hides', async () => {
    const hook = mount()
    act(() => hook.result.current.onStart())
    await act(async () => {})
    expect(hook.result.current.active).toBe(true)
    hook.rerender({ enabled: true, contextKey: 'chat-b', visible: true })
    expect(mock.state!.stop).toHaveBeenCalledTimes(1)
    expect(hook.result.current.active).toBe(false)

    act(() => {
      mock.state!.sharing.set(true)
    })
    hook.rerender({ enabled: false, contextKey: 'chat-b', visible: true })
    expect(mock.state!.stop).toHaveBeenCalledTimes(2)
    expect(hook.result.current.active).toBe(false)

    act(() => {
      mock.state!.sharing.set(true)
    })
    hook.rerender({ enabled: true, contextKey: 'chat-b', visible: false })
    expect(mock.state!.stop).toHaveBeenCalledTimes(3)
    expect(hook.result.current.active).toBe(false)
  })

  it('stops on unmount and refuses to start when unavailable or ineligible', async () => {
    const hook = mount()
    act(() => hook.result.current.onStart())
    await act(async () => {})
    hook.unmount()
    expect(mock.state!.stop).toHaveBeenCalledTimes(1)

    const hidden = mount(false)
    act(() => hidden.result.current.onStart())
    expect(mock.state!.start).toHaveBeenCalledTimes(1)
    cleanup()

    Reflect.deleteProperty(navigator, 'mediaDevices')
    const unsupported = mount()
    expect(unsupported.result.current.available).toBe(false)
    act(() => unsupported.result.current.onStart())
    expect(mock.state!.start).toHaveBeenCalledTimes(1)
  })

  it('starts directly from the gesture and reflects the shared state', async () => {
    const hook = mount()
    expect(hook.result.current.available).toBe(true)
    expect(hook.result.current.active).toBe(false)
    act(() => hook.result.current.onStart())
    expect(mock.state!.start).toHaveBeenCalledTimes(1)
    await act(async () => {})
    expect(hook.result.current.active).toBe(true)
    expect(hook.result.current.active).toBe(true)
  })
})
