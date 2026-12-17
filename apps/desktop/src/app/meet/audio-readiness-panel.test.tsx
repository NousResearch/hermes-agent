// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import type { MeetingAudioReadiness } from './audio-readiness'
import { MeetingAudioReadinessPanel, type MeetingAudioReadinessProps } from './audio-readiness-panel'
import { syntheticMedia } from './audio-readiness-test-media'

beforeEach(() => vi.useFakeTimers())

afterEach(() => {
  cleanup()
  vi.useRealTimers()
})

function mount(props: Partial<MeetingAudioReadinessProps> = {}, amplitude = 0.2) {
  const rig = syntheticMedia(amplitude)
  const seen: MeetingAudioReadiness[] = []
  const all = {
    mode: 'online' as const,
    media: rig.media,
    checkDurationMs: 1_000,
    permissionTimeoutMs: 5_000,
    onReadinessChange: (r: MeetingAudioReadiness) => seen.push(r),
    ...props
  }
  const view = render(<MeetingAudioReadinessPanel {...all} />)
  const rerender = (next: Partial<MeetingAudioReadinessProps>) =>
    view.rerender(<MeetingAudioReadinessPanel {...all} {...next} />)

  return { ...rig, ...view, seen, rerender, last: () => seen.at(-1)! }
}

const overall = () => screen.getByTestId('meeting-audio-overall').textContent
const micState = () =>
  screen.getByTestId('meeting-audio-readiness').querySelector('[data-source="mic"]')!.getAttribute('data-state')

async function testMic(rig: { grant: () => void }, ms = 1_100) {
  fireEvent.click(screen.getByRole('button', { name: 'Test microphone' }))
  rig.grant()
  await act(() => vi.advanceTimersByTimeAsync(ms))
}

describe('MeetingAudioReadinessPanel', () => {
  it('opens no device until the user presses Test', async () => {
    const rig = mount()
    await act(() => vi.advanceTimersByTimeAsync(5_000))
    expect(rig.media.getUserMedia).not.toHaveBeenCalled()
    expect(rig.last()).toMatchObject({ overall: 'needs-mic-check', canStart: false })
  })

  it('online: working mic + no system route shows remote audio unavailable; a verified route makes it ready', async () => {
    const rig = mount()
    await testMic(rig)
    expect(micState()).toBe('heard')
    expect(rig.track.stop).toHaveBeenCalled()
    expect(rig.last()).toMatchObject({ overall: 'remote-audio-unavailable', canStart: false })
    expect(overall()).toMatch(/Remote participants cannot be heard/)
    expect(screen.getByText('No capture route can confirm remote audio')).toBeTruthy()
    expect(screen.queryByRole('checkbox')).toBeNull()

    rig.rerender({ systemAudio: { state: 'denied' } })
    expect(rig.last()).toMatchObject({ overall: 'remote-audio-unavailable', system: { state: 'denied' } })

    rig.rerender({ systemAudio: { state: 'verified', routeLabel: 'Local capture' } })
    expect(rig.last()).toMatchObject({ overall: 'ready', canStart: true })
  })

  it('in-person: mic-only capture needs the explicit confirmation, reset by a mode switch', async () => {
    const rig = mount({ mode: 'in-person' })
    await testMic(rig)
    expect(rig.last()).toMatchObject({ overall: 'needs-confirmation', canStart: false })

    fireEvent.click(screen.getByRole('checkbox'))
    expect(rig.last()).toMatchObject({ overall: 'ready', canStart: true, micOnlyConfirmed: true })

    rig.rerender({ mode: 'online' })
    expect(rig.last()).toMatchObject({ overall: 'remote-audio-unavailable', micOnlyConfirmed: false })
    rig.rerender({ mode: 'in-person' })
    expect(rig.last()).toMatchObject({ overall: 'needs-confirmation', micOnlyConfirmed: false })
  })

  it.each([
    [
      'an OS device change',
      () => {
        act(() => {
          navigator.mediaDevices.dispatchEvent(new Event('devicechange'))
        })
      }
    ],
    ['a new device id', (rig: ReturnType<typeof mount>) => rig.rerender({ deviceId: 'other' })]
  ])('in-person: %s after a passed check drops the result and the mic-only confirmation', async (_label, change) => {
    const devices = new EventTarget()
    Object.defineProperty(navigator, 'mediaDevices', { configurable: true, value: devices })

    try {
      const rig = mount({ mode: 'in-person' })
      await testMic(rig)
      fireEvent.click(screen.getByRole('checkbox'))
      expect(rig.last()).toMatchObject({ overall: 'ready', canStart: true, micOnlyConfirmed: true })

      change(rig)
      expect(micState()).toBe('idle')
      expect(rig.last()).toMatchObject({ overall: 'needs-mic-check', canStart: false, micOnlyConfirmed: false })
      expect(screen.queryByRole('checkbox')).toBeNull()
    } finally {
      Reflect.deleteProperty(navigator, 'mediaDevices')
    }
  })

  it.each([
    ['dismiss', (rig: ReturnType<typeof mount>) => fireEvent.click(screen.getByRole('button', { name: 'Close' }))],
    ['mode change', (rig: ReturnType<typeof mount>) => rig.rerender({ mode: 'in-person' })],
    ['device change', (rig: ReturnType<typeof mount>) => rig.rerender({ deviceId: 'other' })],
    ['sleep signal', (rig: ReturnType<typeof mount>) => rig.rerender({ suspended: true })],
    [
      'window hidden',
      (rig: ReturnType<typeof mount>) => {
        const doc = rig.baseElement.ownerDocument
        Object.defineProperty(doc, 'visibilityState', { configurable: true, value: 'hidden' })
        doc.dispatchEvent(new Event('visibilitychange'))
        Object.defineProperty(doc, 'visibilityState', { configurable: true, value: 'visible' })
      }
    ]
  ])('stops tracks and context on %s mid-check', async (_label, trigger) => {
    const onDismiss = vi.fn()
    const rig = mount({ onDismiss })
    await testMic(rig, 200)
    expect(micState()).toBe('measuring')

    act(() => trigger(rig))
    expect(rig.track.stop).toHaveBeenCalled()
    expect(rig.contexts).toEqual([{ closed: true }])
    expect(micState()).toBe('interrupted')
    expect(rig.last().canStart).toBe(false)
  })

  it('unmount during the permission prompt releases a late grant', async () => {
    const rig = mount()
    fireEvent.click(screen.getByRole('button', { name: 'Test microphone' }))
    rig.unmount()
    rig.grant()
    await act(() => vi.advanceTimersByTimeAsync(2_000))
    expect(rig.track.stop).toHaveBeenCalled()
    expect(rig.contexts).toEqual([])
  })

  it('shows permission denial and uses parent copy', async () => {
    const rig = mount({ copy: { micDenied: 'Mikrofon verweigert', testMic: 'Mikrofon testen' } })
    fireEvent.click(screen.getByRole('button', { name: 'Mikrofon testen' }))
    rig.deny('NotAllowedError')
    await act(() => vi.advanceTimersByTimeAsync(0))
    expect(screen.getByText('Mikrofon verweigert')).toBeTruthy()
    expect(rig.last()).toMatchObject({ overall: 'mic-unavailable', canStart: false })
  })

  it('renders the Japanese catalog through the i18n provider, with per-key overrides kept', async () => {
    const rig = syntheticMedia(0.2)
    render(
      <I18nProvider configClient={null} initialLocale="ja">
        <MeetingAudioReadinessPanel
          checkDurationMs={1_000}
          copy={{ dismiss: '閉じる（会議UI）' }}
          media={rig.media}
          mode="online"
          onDismiss={() => undefined}
        />
      </I18nProvider>
    )

    expect(screen.getByRole('region', { name: '会議の音声チェック' })).toBeTruthy()
    expect(screen.getByText('オンライン通話')).toBeTruthy()
    expect(screen.getByText('相手側の音声を確認できるキャプチャ経路がありません')).toBeTruthy()
    expect(screen.getByRole('button', { name: '閉じる（会議UI）' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'マイクをテスト' }))
    rig.grant()
    await act(() => vi.advanceTimersByTimeAsync(1_100))
    expect(screen.getByText('マイクが音を拾っています')).toBeTruthy()
    expect(overall()).toMatch(/^準備ができていません/)
    expect(screen.getByRole('button', { name: 'もう一度テスト' })).toBeTruthy()
  })
})
