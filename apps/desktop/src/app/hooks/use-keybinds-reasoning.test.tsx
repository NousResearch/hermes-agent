import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, render, renderHook, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ReasoningPill } from '@/app/chat/composer/reasoning-pill'
import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import { useModelMenuController } from '@/app/shell/use-model-menu-controller'
import { createClientSessionState } from '@/lib/chat-runtime'
import { getComposerReasoningEffort, setComposerReasoningEffort } from '@/store/composer-reasoning-effort'
import { composerSpeed } from '@/store/composer-speed'
import { resetBinding, setBinding } from '@/store/keybinds'
import { $notifications } from '@/store/notifications'
import {
  $activeSessionId,
  $currentReasoningEffort,
  $selectedStoredSessionId,
  setComposerSelectionOwner,
  setCurrentReasoningEffort,
  setDefaultReasoningEffort
} from '@/store/session'
import { $sessionStates, clearAllSessionStates, sessionTileDelegate } from '@/store/session-states'
import { deferred } from '@/test/deferred'

import { type KeybindRuntimeDeps, useKeybinds } from './use-keybinds'

vi.mock('@/store/session-states', async original => ({
  ...(await original<Record<string, unknown>>()),
  sessionTileDelegate: vi.fn(() => null)
}))

vi.mock('@/themes/context', () => ({ useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() }) }))

function setup(
  requestGateway: KeybindRuntimeDeps['requestGateway'] = vi.fn(async () => ({ value: 'medium' }) as never)
) {
  renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession: vi.fn(),
        openNewSessionTab: vi.fn(),
        requestGateway,
        startFreshSession: vi.fn(),
        toggleCommandCenter: vi.fn(),
        toggleSelectedPin: vi.fn()
      }),
    { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
  )
  render(
    <ReasoningPill
      disabled={false}
      model={{
        canSwitch: true,
        model: 'example-model',
        provider: 'example',
        reasoningMenuContent: <div>menu</div>
      }}
    />
  )

  return requestGateway
}

function press(direction: 'up' | 'down') {
  act(() => {
    const event = new KeyboardEvent('keydown', {
      altKey: true,
      bubbles: true,
      cancelable: true,
      code: direction === 'up' ? 'ArrowUp' : 'ArrowDown',
      key: direction === 'up' ? 'ArrowUp' : 'ArrowDown'
    })

    window.dispatchEvent(event)
    expect(event.defaultPrevented).toBe(true)
  })
}

beforeEach(() => {
  vi.mocked(sessionTileDelegate).mockReturnValue(null)
  clearAllSessionStates()
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  setComposerSelectionOwner('example', 'default')
  setComposerReasoningEffort('')
  setCurrentReasoningEffort('low')
  setDefaultReasoningEffort('high')
  setBinding('composer.reasoningDown', ['alt+down'])
  setBinding('composer.reasoningUp', ['alt+up'])
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  resetBinding('composer.reasoningDown')
  resetBinding('composer.reasoningUp')
})

describe('reasoning shortcuts', () => {
  it.each([
    ['', 'down', 'Med', 'medium'],
    ['none', 'up', 'Min', 'minimal']
  ] as const)('steps the visible draft pick %s and supplies the create getter', (pick, direction, label, effort) => {
    setComposerReasoningEffort(pick)
    const request = setup()
    press(direction)
    expect.soft(screen.getByTestId('reasoning-pill').textContent).toBe(label)
    expect(getComposerReasoningEffort()).toBe(effort)
    expect(request).not.toHaveBeenCalled()
  })

  it.each(['', 'none'])('rolls back a failed live edit to its mirror and deliberate pick (%s)', async pick => {
    setComposerReasoningEffort(pick)
    $activeSessionId.set('runtime-a')
    setCurrentReasoningEffort('high')
    const state = { ...createClientSessionState(null), reasoningEffort: 'high' }
    $sessionStates.set({ 'runtime-a': state })
    vi.mocked(sessionTileDelegate).mockReturnValue({
      updateSession: (id, update) => {
        const next = update($sessionStates.get()[id])
        $sessionStates.set({ ...$sessionStates.get(), [id]: next })

        return next
      }
    } as ReturnType<typeof sessionTileDelegate>)
    const write = deferred<never>()
    const request = setup(vi.fn(() => write.promise))
    press('down')
    expect.soft(getComposerReasoningEffort()).toBe('medium')
    expect(screen.getByTestId('reasoning-pill').textContent).toBe('Med')
    await act(async () => {})
    expect(request).toHaveBeenCalledWith('config.set', { key: 'reasoning', session_id: 'runtime-a', value: 'medium' })
    await act(async () => {
      write.reject(new Error('fixture failure'))
      await write.promise.catch(() => {})
    })
    expect(getComposerReasoningEffort()).toBe(pick)
    expect($currentReasoningEffort.get()).toBe('high')
    expect(PRIMARY_SESSION_VIEW.$reasoningEffort.get()).toBe('high')
  })

  it('keeps a newer draft pick when an old live request settles', async () => {
    $activeSessionId.set('runtime-a')
    setCurrentReasoningEffort('high')
    const write = deferred<never>()
    setup(vi.fn(() => write.promise))
    press('down')
    act(() => {
      $activeSessionId.set(null)
      setComposerSelectionOwner('example', 'other')
      setComposerReasoningEffort('none')
      setCurrentReasoningEffort('none')
    })
    press('up')
    await act(async () => {
      write.reject(new Error('fixture failure'))
      await write.promise.catch(() => {})
    })
    expect(getComposerReasoningEffort()).toBe('minimal')
    expect(screen.getByTestId('reasoning-pill').textContent).toBe('Min')
  })
})

describe('overlapping live reasoning shortcuts', () => {
  // Steps: a level by shortcut or menu, a speed, leaving for a new chat, and the gateway's next answer.
  it.each([
    { steps: ['down', 'leave', 'refused'], sent: ['medium'], pick: 'xhigh', runs: 'high', notices: ['error'] },
    { steps: ['menu', 'leave', 'refused'], sent: ['low'], pick: 'xhigh', runs: 'high', notices: ['error'] },
    {
      steps: ['down', 'menu', 'leave', 'refused', 'refused'],
      sent: ['medium', 'low'],
      pick: 'xhigh',
      runs: 'high',
      notices: ['error']
    },
    {
      steps: ['down', 'menu', 'leave', 'ok', 'refused'],
      sent: ['medium', 'low'],
      pick: 'medium',
      runs: 'medium',
      notices: ['error']
    },
    { steps: ['down', 'down', 'leave', 'ok', 'ok'], sent: ['medium', 'low'], pick: 'low', runs: 'low', notices: [] },
    // `outdated`: the gateway drops the first press because the second replaced it. Nothing was lost, so no error.
    {
      steps: ['down', 'down', 'leave', 'outdated', 'ok'],
      sent: ['medium', 'low'],
      pick: 'low',
      runs: 'low',
      notices: []
    },
    { steps: ['down', 'leave', 'later'], sent: ['medium'], pick: 'medium', runs: 'medium', notices: ['info'] },
    { steps: ['down', 'leave', 'adjusted'], sent: ['medium'], pick: 'low', runs: 'low', notices: [] },
    { steps: ['speed', 'leave', 'refused'], sent: ['fast'], pick: 'xhigh', runs: 'high', notices: ['error'] }
  ])('the last choice nobody refused stays for the chat and for new chats: $steps', async ({ steps, sent, ...end }) => {
    composerSpeed.set('ultrafast')
    setComposerReasoningEffort('xhigh')
    $notifications.set([])
    $activeSessionId.set('runtime-a')
    $sessionStates.set({
      'runtime-a': { ...createClientSessionState(null), reasoningEffort: 'high', serviceTier: 'normal' }
    })
    vi.mocked(sessionTileDelegate).mockReturnValue({
      updateSession: (id, update) => {
        $sessionStates.set({ ...$sessionStates.get(), [id]: update($sessionStates.get()[id]) })

        return $sessionStates.get()[id]
      }
    } as ReturnType<typeof sessionTileDelegate>)
    const values: unknown[] = []
    const answers: ReturnType<typeof deferred<never>>[] = []

    const request = vi.fn((method: string, params?: Record<string, unknown>) => {
      if (method !== 'config.set') {
        return Promise.resolve({ providers: [] } as never)
      }

      values.push(params?.value)
      const answer = deferred<never>()
      answers.push(answer)

      return answer.promise
    })

    setup(request)
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    const { result } = renderHook(
      () => useModelMenuController({ requestGateway: request as never, onSelectModel: vi.fn() }),
      { wrapper: ({ children }) => <QueryClientProvider client={client}>{children}</QueryClientProvider> }
    )

    const row = { model: 'example-model', provider: 'example', isActive: true }

    for (const step of steps) {
      if (step === 'down') {
        press('down')
      } else {
        await act(async () => {
          if (step === 'menu') {
            result.current.controller.setOptions({ effort: 'low' }, row)
          } else if (step === 'speed') {
            result.current.controller.setOptions({ fast: true }, row)
          } else if (step === 'leave') {
            $activeSessionId.set(null)
          } else if (step === 'ok') {
            answers.shift()!.resolve({} as never)
          } else if (step === 'later') {
            // A reply is running: the level applies from the next message, and the user is told.
            answers.shift()!.resolve({ status: 'deferred', value: 'medium' } as never)
          } else if (step === 'adjusted') {
            answers.shift()!.resolve({ value: 'low' } as never)
          } else {
            const reason = step === 'outdated' ? 'revision_conflict' : 'invalid_params'
            answers.shift()!.reject(Object.assign(new Error(step), { data: { reason } }))
          }
        })
      }
    }

    expect(values).toEqual(sent)
    expect([getComposerReasoningEffort(), composerSpeed.get()]).toEqual([end.pick, 'ultrafast'])
    expect($sessionStates.get()['runtime-a']).toMatchObject({ reasoningEffort: end.runs, serviceTier: 'normal' })
    expect([...new Set($notifications.get().map(note => note.kind))]).toEqual(end.notices)
    composerSpeed.set('')
    client.clear()
  })

  it.each([false, true])('does not repaint a different profile after an old request settles (%s)', async success => {
    $activeSessionId.set('runtime-a')
    setCurrentReasoningEffort('high')
    const write = deferred<never>()
    const request = setup(vi.fn(() => write.promise))
    press('down')
    await waitFor(() => expect(request).toHaveBeenCalledOnce())
    act(() => {
      setComposerSelectionOwner('example', 'other')
      setComposerReasoningEffort('none')
      setCurrentReasoningEffort('none')
    })
    await act(async () => {
      if (success) {
        write.resolve({ value: 'medium' } as never)
      } else {
        write.reject(new Error('fixture failure'))
      }

      await write.promise.catch(() => {})
    })
    expect(getComposerReasoningEffort()).toBe('none')
    expect($currentReasoningEffort.get()).toBe('none')
  })
})
