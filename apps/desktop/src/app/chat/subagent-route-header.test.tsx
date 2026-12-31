import { act, cleanup, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { I18nProvider } from '@/i18n'
import * as gateway from '@/store/gateway'
import { _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import * as windows from '@/store/windows'

import { ChatHeader } from './chat-header'
import { PRIMARY_SESSION_VIEW, SessionViewProvider } from './session-view'

const child = 'subagent-child-route'
const request = vi.fn()

function tree(sessionId = child, visible = true) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      <PaneVisibleContext.Provider value={visible}>
        <SessionViewProvider value={{ ...PRIMARY_SESSION_VIEW, $runtimeId: atom(sessionId) }}>
          <ChatHeader
            activeSessionId={sessionId}
            isRoutedSessionView={true}
            onDeleteSelectedSession={vi.fn()}
            onToggleSelectedPin={vi.fn()}
            selectedSessionId={sessionId}
          />
        </SessionViewProvider>
      </PaneVisibleContext.Provider>
    </I18nProvider>
  )
}

describe('child watch route label', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.spyOn(windows, 'isWatchWindow').mockReturnValue(true)
    vi.spyOn(window.document, 'visibilityState', 'get').mockReturnValue('visible')
    request.mockReset()
    vi.spyOn(gateway, 'requestGatewayForAgent').mockImplementation(request as never)
    setSessionOwnerHint(child, { connectionId: 'remote-owner', profile: 'work' })
    setSessionOwnerHint('other-child', { connectionId: 'remote-other', profile: 'research' })
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.restoreAllMocks()
    _resetSessionOwnerHintsForTests()
  })

  const tick = (ms = 0) =>
    act(async () => {
      await vi.advanceTimersByTimeAsync(ms)
    })

  it('reads the scoped child route, updates on fallback and retains the settled route', async () => {
    request.mockResolvedValueOnce({ subagent_route: { model: 'one/full-model-id', provider: 'first', effort: 'high' } })
    request.mockResolvedValueOnce({
      subagent_route: { model: 'other/model-id', provider: 'fallback', effort: 'low', finished: true }
    })
    render(tree())
    await tick()
    expect(screen.getByText('Model: one/full-model-id')).toBeTruthy()
    expect(screen.getByText('Provider: first')).toBeTruthy()
    expect(screen.getByText('Effort: High')).toBeTruthy()
    expect(request).toHaveBeenCalledWith('remote-owner', 'work', 'session.info', { session_id: child })
    await tick(5_000)
    expect(screen.getByText('Model: other/model-id')).toBeTruthy()
    expect(screen.getByText('Provider: fallback')).toBeTruthy()
    expect(screen.getByText('Effort: Low')).toBeTruthy()
    await tick(15_000)
    expect(request).toHaveBeenCalledTimes(2)
  })

  it('displays unknown, default, and unsupported without borrowing another child’s picks', async () => {
    request.mockResolvedValueOnce({})
    request.mockResolvedValueOnce({ subagent_route: { model: 'm', provider: 'p', effort: 'provider_default' } })
    request.mockResolvedValueOnce({ subagent_route: { model: 'other', provider: 'other', effort: 'unsupported' } })
    const view = render(tree())
    await tick()
    expect(screen.getByText('Effort: Unknown')).toBeTruthy()
    await tick(5_000)
    expect(screen.getByText('Effort: Provider default')).toBeTruthy()
    view.rerender(tree('other-child'))
    expect(screen.getByText('Effort: Unknown')).toBeTruthy()
    await tick()
    expect(screen.getByText('Effort: Not supported')).toBeTruthy()
    expect(screen.getByText('Model: other')).toBeTruthy()
  })

  it('does not poll hidden panes', async () => {
    request.mockResolvedValue({})
    const view = render(tree(child, false))
    await tick(15_000)
    expect(request).not.toHaveBeenCalled()
    view.rerender(tree(child, true))
    await tick()
    expect(request).toHaveBeenCalledTimes(1)
  })
})
