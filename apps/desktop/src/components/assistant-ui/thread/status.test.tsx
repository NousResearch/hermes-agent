import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { __resetElapsedTimerRegistryForTests } from '@/components/chat/activity-timer'
import { I18nProvider } from '@/i18n'
import { $hudMode } from '@/store/hud'
import { type ApprovalRequest, clearAllPrompts, setApprovalRequest } from '@/store/prompts'
import { $providerWaitSessions, $thinkingSessions, setSessionModelThinking, setSessionProviderWait } from '@/store/provider-wait'
import { $activeSessionId, $currentModel, $turnStartedAt } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { ResponseLoadingIndicator } from './status'

const COMPUTER_USE = {
  command: "computer_use: click named control 'Budget' in window 1",
  description: 'Allow computer_use to perform `click`?'
}

function renderIndicator() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ResponseLoadingIndicator />
    </I18nProvider>
  )
}

describe('ResponseLoadingIndicator timer', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.setSystemTime(new Date('2026-01-01T00:00:00.000Z'))
    // useViewedInterval gates ticking on document focus + visibility; jsdom's
    // hasFocus() is unreliable across runners, so pin it (same as the
    // background-sync backstop tests).
    vi.spyOn(globalThis.document, 'hasFocus').mockReturnValue(true)
    __resetElapsedTimerRegistryForTests()
  })

  afterEach(() => {
    cleanup()
    $activeSessionId.set(null)
    $turnStartedAt.set(null)
    $providerWaitSessions.set({})
    $thinkingSessions.set({})
    clearAllPrompts()
    $hudMode.set(false)
    $currentModel.set('')
    __resetElapsedTimerRegistryForTests()
    vi.restoreAllMocks()
    vi.useRealTimers()
  })

  it('preserves each running session timer while switching between sessions', () => {
    $activeSessionId.set('session-a')
    $turnStartedAt.set(Date.now())
    const sessionA = renderIndicator()

    act(() => vi.advanceTimersByTime(5_000))
    expect(screen.getAllByText((_, node) => node?.textContent === '5s').length).toBeGreaterThan(0)
    sessionA.unmount()

    $activeSessionId.set('session-b')
    $turnStartedAt.set(Date.now())
    const sessionB = renderIndicator()

    act(() => vi.advanceTimersByTime(3_000))
    expect(screen.getAllByText((_, node) => node?.textContent === '3s').length).toBeGreaterThan(0)
    sessionB.unmount()

    $activeSessionId.set('session-a')
    $turnStartedAt.set(new Date('2026-01-01T00:00:00.000Z').getTime())
    renderIndicator()

    expect(screen.getAllByText((_, node) => node?.textContent === '8s').length).toBeGreaterThan(0)
  })

  it('names a prolonged provider wait in the existing response status row', () => {
    $activeSessionId.set('session-a')
    $turnStartedAt.set(Date.now())
    setSessionProviderWait('session-a', '⏳ waiting on local-model — 30s with no output yet')

    renderIndicator()

    expect(screen.getByText('⏳ waiting on local-model — 30s with no output yet')).toBeTruthy()
  })

  it.each([
    ['en', "can't reach localhost:11434", 'Press Stop'],
    ['de', 'localhost:11434 ist nicht erreichbar', 'Stopp']
  ] as const)('says in %s that the network is what the turn waits for, and how to stop it', (locale, reason, stop) => {
    $activeSessionId.set('session-a')
    $turnStartedAt.set(Date.now())
    setSessionProviderWait(
      'session-a',
      "🌐 Waiting for network — can't reach localhost:11434. The turn continues by itself when it's back (up to 360 min); press Esc to stop"
    )
    render(
      <I18nProvider configClient={null} initialLocale={locale}>
        <ResponseLoadingIndicator />
      </I18nProvider>
    )

    const label = screen.getByRole('status').getAttribute('aria-label')
    expect(label).toContain(reason)
    expect(label).toContain(stop)
    expect(screen.getByText(label!)).toBeTruthy()
  })

  it('keeps the ticking timer out of the live region accessibility tree', () => {
    $activeSessionId.set('session-a')
    $turnStartedAt.set(Date.now())
    renderIndicator()

    act(() => vi.advanceTimersByTime(2_000))

    const status = screen.getByRole('status')
    const timer = [...status.querySelectorAll('[aria-hidden="true"]')].find(el => el.textContent === '2s')

    expect(status.getAttribute('aria-live')).toBe('polite')
    expect(timer).toBeDefined()
  })

  it('surfaces dynamic truthful TTFT phases with model name and Portal spinner', () => {
    $shellChoice.set(true)
    $activeSessionId.set('session-a')
    $currentModel.set('anthropic/claude-opus-4.6')
    $turnStartedAt.set(Date.now())

    const { container } = renderIndicator()
    expect(screen.getByText('Processing request · Opus 4.6')).toBeTruthy()
    expect(container.querySelector('[data-slot="aui_wait-glyph"]')).not.toBeNull()
    expect(container.querySelector('.dither')).toBeNull()

    void act(() => vi.advanceTimersByTime(10_000))
    expect(screen.getByText('Processing request · Opus 4.6')).toBeTruthy()

    void act(() => vi.advanceTimersByTime(35_000))
    expect(screen.getByText('Still processing · Opus 4.6')).toBeTruthy()
    expect(container.querySelector('[data-slot="aui_response-loading"]')?.getAttribute('data-prolonged')).toBe('true')
    $currentModel.set('')
    $shellChoice.set(null)
  })

  it('keeps the wait truthful across the 45-second boundary when the model name is unknown', () => {
    $activeSessionId.set('session-a')
    $currentModel.set('')
    $turnStartedAt.set(Date.now())
    renderIndicator()

    void act(() => vi.advanceTimersByTime(44_000))
    expect(screen.getByRole('status', { name: 'Processing request' })).toBeTruthy()

    void act(() => vi.advanceTimersByTime(1_000))
    expect(screen.getByRole('status', { name: 'Still processing' }).getAttribute('data-prolonged')).toBe('true')
  })

  it('says Thinking once the model opens a thinking block, before any of its text exists', () => {
    $activeSessionId.set('session-a')
    $currentModel.set('anthropic/claude-opus-4.6')
    $turnStartedAt.set(Date.now())
    renderIndicator()

    void act(() => vi.advanceTimersByTime(11_000))
    expect(screen.getByRole('status', { name: 'Processing request · Opus 4.6' })).toBeTruthy()

    act(() => setSessionModelThinking('session-b', true))
    expect(screen.getByRole('status', { name: 'Processing request · Opus 4.6' })).toBeTruthy()

    act(() => setSessionModelThinking('session-a', true))
    expect(screen.getByRole('status', { name: 'Thinking' })).toBeTruthy()
  })

  it('leaves an open computer-use card in the HUD alone, then times the real wait from the answer', () => {
    $hudMode.set(true)
    $activeSessionId.set('session-a')
    $currentModel.set('anthropic/claude-opus-4.6')
    $turnStartedAt.set(Date.now())
    renderIndicator()

    void act(() => setApprovalRequest({ ...COMPUTER_USE, sessionId: 'session-a' }))
    void act(() => vi.advanceTimersByTime(12_000))
    expect(screen.queryByRole('status')).toBeNull()

    act(() => clearAllPrompts('session-a'))
    expect(screen.getByRole('status', { name: 'Processing request · Opus 4.6' }).textContent).toContain('0s')

    void act(() => vi.advanceTimersByTime(10_000))
    expect(screen.getByRole('status', { name: 'Processing request · Opus 4.6' })).toBeTruthy()
  })

  it.each([
    ['a computer-use card in ordinary chat', false, COMPUTER_USE],
    ['a terminal card in the HUD', true, { command: 'rm -rf build', description: 'recursive delete' }],
    ['a site card in the HUD', true, { command: '', description: '', kind: 'network', target: { host: 'example.com' } }],
    ['a folder card in the HUD', true, { command: '', description: '', kind: 'access', target: { path: '/tmp' } }]
  ])('keeps the wait and its clock under %s', (_, hud, card) => {
    $hudMode.set(hud)
    $activeSessionId.set('session-a')
    $currentModel.set('anthropic/claude-opus-4.6')
    $turnStartedAt.set(Date.now())
    renderIndicator()

    void act(() => setApprovalRequest({ ...card, sessionId: 'session-a' } as ApprovalRequest))
    void act(() => vi.advanceTimersByTime(12_000))
    act(() => clearAllPrompts('session-a'))
    expect(screen.getByRole('status', { name: 'Processing request · Opus 4.6' }).textContent).toContain('12s')
  })

  it('starts hidden-thinking copy from when thinking began, not earlier TTFT wait', () => {
    $activeSessionId.set('session-a')
    $turnStartedAt.set(Date.now())

    const view = render(
      <I18nProvider configClient={null} initialLocale="en">
        <ResponseLoadingIndicator />
      </I18nProvider>
    )

    // Wait 30s before reasoning arrives; switching to thinking must start at
    // "Thinking" rather than immediately jumping to "Still thinking".
    void act(() => vi.advanceTimersByTime(30_000))
    view.rerender(
      <I18nProvider configClient={null} initialLocale="en">
        <ResponseLoadingIndicator thinking />
      </I18nProvider>
    )

    expect(screen.getByRole('status', { name: 'Thinking' })).toBeTruthy()
    expect(screen.getAllByText((_, node) => node?.textContent === '30s').length).toBeGreaterThan(0)

    void act(() => vi.advanceTimersByTime(25_000))
    expect(screen.getByRole('status', { name: 'Still thinking' })).toBeTruthy()
  })
})
