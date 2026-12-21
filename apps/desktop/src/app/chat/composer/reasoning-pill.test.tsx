import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatBarState } from '@/app/chat/composer/types'
import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import { applySessionInfoStatePatch, sessionInfoStatePatch } from '@/app/session/hooks/use-message-stream/utils'
import { ReasoningMenuPanel } from '@/app/shell/reasoning-menu-panel'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { I18nProvider } from '@/i18n'
import { createClientSessionState } from '@/lib/chat-runtime'
import { queryClient } from '@/lib/query-client'
import {
  $activeSessionId,
  $defaultReasoningEffort,
  $selectedStoredSessionId,
  setCurrentReasoningEffort
} from '@/store/session'
import { $sessionStates, publishSessionState } from '@/store/session-states'
import { $shellChoice } from '@/store/shell-variant'

import { ReasoningPill } from './reasoning-pill'
const modelState = (over: Partial<ChatBarState['model']> = {}): ChatBarState['model'] => ({
  canSwitch: true,
  model: 'gpt-6',
  provider: 'openai',
  reasoningMenuContent: <div>menu</div>,
  ...over
})

const tileView = (reasoningEffort: string, reasoningEffortWire = ''): SessionView => ({
  kind: 'tile',
  $awaitingResponse: atom(false),
  $busy: atom(false),
  $cwd: atom(''),
  $fast: atom(false),
  $lastVisibleIsUser: atom(false),
  $messages: atom([]),
  $messagesEmpty: atom(true),
  $model: atom('tile/claude-sonnet'),
  $provider: atom('anthropic'),
  $reasoningEffort: atom(reasoningEffort),
  $reasoningEffortPending: atom(false),
  $reasoningEffortWire: atom(reasoningEffortWire),
  $runtimeId: atom('tile-runtime'),
  $storedId: atom('stored-tile'),
  $transcriptStoredId: atom('stored-tile'),
  $turnStartedAt: atom<number | null>(null)
})

afterEach(() => {
  cleanup()
  $defaultReasoningEffort.set('')
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $sessionStates.set({})
  $shellChoice.set(null)
  queryClient.clear()
})

describe('ReasoningPill', () => {
  it('shows a clamped pick as what the route sends, never as a distinct level (#61634)', () => {
    // The gateway says this route clamps `ultra` to `max`: compact "Ultra→Max".
    const { unmount } = render(
      <SessionViewProvider value={tileView('ultra', 'max')}>
        <ReasoningPill disabled={false} model={modelState()} />
      </SessionViewProvider>
    )

    const pill = screen.getByTestId('reasoning-pill')

    expect(pill.textContent).toBe('Ultra→Max')
    unmount()

    // A verbatim wire level (or one the gateway has not stamped yet) makes no claim.
    render(
      <SessionViewProvider value={tileView('high', 'high')}>
        <ReasoningPill disabled={false} model={modelState()} />
      </SessionViewProvider>
    )

    expect(screen.getByTestId('reasoning-pill').textContent).toBe('High')
  })

  it("shows THIS surface's live effort, falling back to the profile default when the session has none", () => {
    $defaultReasoningEffort.set('high')

    const { unmount } = render(
      <SessionViewProvider value={tileView('low')}>
        <ReasoningPill disabled={false} model={modelState()} />
      </SessionViewProvider>
    )

    expect(screen.getByTestId('reasoning-pill').textContent).toBe('Low')
    unmount()

    render(
      <SessionViewProvider value={tileView('')}>
        <ReasoningPill disabled={false} model={modelState()} />
      </SessionViewProvider>
    )

    expect(screen.getByTestId('reasoning-pill').textContent).toBe('High')
  })

  it("never paints the profile default while a resumed session's own effort is still loading (#79807)", () => {
    // Profile says ultra; the session being reopened is pinned to max.
    $defaultReasoningEffort.set('ultra')
    setCurrentReasoningEffort('')
    $selectedStoredSessionId.set('stored-1')
    $activeSessionId.set(null)

    render(
      <SessionViewProvider value={PRIMARY_SESSION_VIEW}>
        <ReasoningPill disabled={false} model={modelState()} />
      </SessionViewProvider>
    )

    const label = () => screen.getByTestId('reasoning-pill').textContent

    // session.resume in flight: no runtime slice yet.
    expect(label()).not.toContain('Ultra')

    // Cold resume answered before the agent build, so no effort was reported.
    act(() => {
      publishSessionState('rt-1', { ...createClientSessionState('stored-1'), reasoningEffortPending: true })
      $activeSessionId.set('rt-1')
    })
    expect(label()).not.toContain('Ultra')

    // The built agent's session.info carries the session's real level.
    act(() => {
      const state = $sessionStates.get()['rt-1']!
      publishSessionState('rt-1', applySessionInfoStatePatch(state, sessionInfoStatePatch({ reasoning_effort: 'max' })))
    })
    expect(label()).toBe('Max')
  })

  it('re-stamps the wire level when a new pick is confirmed, so an old clamp never sticks', () => {
    $selectedStoredSessionId.set('stored-1')

    act(() => {
      // Ultra on the direct Responses route was confirmed as "sends max".
      publishSessionState('rt-1', {
        ...createClientSessionState('stored-1'),
        reasoningEffort: 'ultra',
        reasoningEffortWire: 'max'
      })
      $activeSessionId.set('rt-1')
    })

    render(
      <SessionViewProvider value={PRIMARY_SESSION_VIEW}>
        <ReasoningPill disabled={false} model={modelState()} />
      </SessionViewProvider>
    )

    const label = () => screen.getByTestId('reasoning-pill').textContent

    expect(label()).toBe('Ultra→Max')

    // The menu wrote Medium optimistically before this patch existed (old wire kept),
    // then the gateway confirmed medium/medium: only the wire differs from the state.
    act(() => {
      const state = $sessionStates.get()['rt-1']!
      publishSessionState('rt-1', { ...state, reasoningEffort: 'medium' })
    })
    act(() => {
      const state = $sessionStates.get()['rt-1']!

      publishSessionState(
        'rt-1',
        applySessionInfoStatePatch(
          state,
          sessionInfoStatePatch({ reasoning_effort: 'medium', reasoning_effort_wire: 'medium' })
        )
      )
    })
    expect(label()).toBe('Med')
  })

  it('falls back to the profile default once the runtime reports the session has no pin of its own', () => {
    $defaultReasoningEffort.set('ultra')
    $selectedStoredSessionId.set('stored-1')

    act(() => {
      publishSessionState('rt-1', { ...createClientSessionState('stored-1'), reasoningEffortPending: true })
      $activeSessionId.set('rt-1')
    })

    render(
      <SessionViewProvider value={PRIMARY_SESSION_VIEW}>
        <ReasoningPill disabled={false} model={modelState()} />
      </SessionViewProvider>
    )

    act(() => {
      const state = $sessionStates.get()['rt-1']!
      publishSessionState('rt-1', applySessionInfoStatePatch(state, sessionInfoStatePatch({ reasoning_effort: '' })))
    })
    expect(screen.getByTestId('reasoning-pill').textContent).toBe('Ultra')
  })

  it('hides when the catalog says the model has no reasoning control, but not while that is unknown', () => {
    const { unmount } = render(
      <SessionViewProvider value={tileView('medium')}>
        <ReasoningPill disabled={false} model={modelState({ supportsReasoning: false })} />
      </SessionViewProvider>
    )

    expect(screen.queryByTestId('reasoning-pill')).toBeNull()
    unmount()

    render(
      <SessionViewProvider value={tileView('medium')}>
        <ReasoningPill disabled={false} model={modelState({ supportsReasoning: undefined })} />
      </SessionViewProvider>
    )

    expect(screen.getByTestId('reasoning-pill')).toBeTruthy()
  })

  it('keeps the disclosure caret on ReasoningPill and opens a scoped floating surface in Portal', () => {
    $shellChoice.set(true)

    render(
      <SessionViewProvider value={tileView('high', 'high')}>
        <ReasoningPill disabled={false} model={modelState({ reasoningMenuContent: <div>Direct effort menu</div> })} />
      </SessionViewProvider>
    )

    const pill = screen.getByTestId('reasoning-pill')

    expect(pill.querySelector('.portal-composer-pill-caret')).toBeTruthy()
    fireEvent.pointerDown(pill)
    fireEvent.click(pill)

    const content = pill.ownerDocument.querySelector('[data-slot="dropdown-menu-content"]')

    expect(content?.getAttribute('data-model-picker-surface')).toBe('true')
  })

  it('closes its menu when the keep-alive pane hides and refuses to open while hidden', async () => {
    const pill = (visible: boolean) => (
      <PaneVisibleContext.Provider value={visible}>
        <SessionViewProvider value={tileView('high', 'high')}>
          <ReasoningPill
            disabled={false}
            model={modelState({ reasoningMenuContent: <div>Effort choices</div> })}
          />
        </SessionViewProvider>
      </PaneVisibleContext.Provider>
    )

    const { rerender } = render(pill(true))
    const trigger = screen.getByTestId('reasoning-pill')

    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false })
    expect(screen.queryByRole('menu')).not.toBeNull()

    rerender(pill(false))
    await waitFor(() => expect(screen.queryByRole('menu')).toBeNull())

    // The controlled Root stays closed even if a press somehow reaches the
    // hidden trigger: `open` is false while the pane is hidden.
    fireEvent.pointerDown(trigger, { button: 0, ctrlKey: false })
    expect(screen.queryByRole('menu')).toBeNull()
  })

  it('renders a localized current-model context header in ReasoningMenuPanel for Portal and updates only the active surface', async () => {
    $shellChoice.set(true)
    const requestSpy = vi.fn(async (method: string, _params?: Record<string, unknown>) => {
      if (method === 'model.options') {
        return {
          providers: [
            {
              capabilities: { 'claude-sonnet-4-6': { can_disable_reasoning: true, reasoning: true } },
              models: ['claude-sonnet-4-6'],
              name: 'Anthropic',
              slug: 'anthropic'
            }
          ]
        }
      }

      return {}
    })
    const requestGateway = <T,>(method: string, params?: Record<string, unknown>) =>
      requestSpy(method, params) as Promise<T>
    const view: SessionView = { ...tileView('medium'), $model: atom('anthropic/claude-sonnet-4-6') }

    const { unmount } = render(
      <QueryClientProvider client={queryClient}>
        <I18nProvider configClient={null} initialLocale="en">
          <SessionViewProvider value={view}>
            <DropdownMenu modal={false} open>
              <DropdownMenuContent>
                <ReasoningMenuPanel onSelectModel={vi.fn()} requestGateway={requestGateway} />
              </DropdownMenuContent>
            </DropdownMenu>
          </SessionViewProvider>
        </I18nProvider>
      </QueryClientProvider>
    )

    const context = await screen.findByText('Effort · Sonnet 4.6')

    expect(context.getAttribute('data-slot')).toBe('reasoning-menu-context')
    expect(context.getAttribute('data-model-picker-heading')).toBe('context')

    fireEvent.click(screen.getByRole('menuitemradio', { name: 'High' }))
    await waitFor(() =>
      expect(requestSpy).toHaveBeenCalledWith('config.set', {
        key: 'reasoning',
        session_id: 'tile-runtime',
        value: 'high'
      })
    )
    unmount()

    // Localized Portal header (German) renders Aufwand · Sonnet 4.6.
    const deRender = render(
      <QueryClientProvider client={queryClient}>
        <I18nProvider configClient={null} initialLocale="de">
          <SessionViewProvider value={view}>
            <DropdownMenu modal={false} open>
              <DropdownMenuContent>
                <ReasoningMenuPanel onSelectModel={vi.fn()} requestGateway={requestGateway} />
              </DropdownMenuContent>
            </DropdownMenu>
          </SessionViewProvider>
        </I18nProvider>
      </QueryClientProvider>
    )

    expect(await screen.findByText('Aufwand · Sonnet 4.6')).toBeTruthy()
    deRender.unmount()

    // Classic shell keeps the reasoning panel without the Portal context header.
    $shellChoice.set(false)
    const classicRender = render(
      <QueryClientProvider client={queryClient}>
        <I18nProvider configClient={null} initialLocale="de">
          <SessionViewProvider value={view}>
            <DropdownMenu modal={false} open>
              <DropdownMenuContent>
                <ReasoningMenuPanel onSelectModel={vi.fn()} requestGateway={requestGateway} />
              </DropdownMenuContent>
            </DropdownMenu>
          </SessionViewProvider>
        </I18nProvider>
      </QueryClientProvider>
    )

    expect(classicRender.baseElement.querySelector('[data-slot="reasoning-menu-context"]')).toBeNull()
  })
})
