// @vitest-environment jsdom
import { AssistantRuntimeProvider, type ThreadMessageLike, useAui, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, renderHook, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n/context'
import { $backendTransitions } from '@/store/backend-transition'
import { $desktopBoot, completeDesktopBoot } from '@/store/boot'
import { addComposerAttachment, clearComposerAttachments } from '@/store/composer'
import { $resumeExhaustedSessionId, setGatewayState } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { useChatConnectionStatus } from '../connection-status'

import { ComposerConnectionNotice, ComposerStartingNotice } from './connection-notice'
import { useComposerConnection } from './hooks/use-composer-connection'
import { refusesExternalSubmit } from './hooks/use-composer-submit'

import { ChatBar } from './index'

beforeEach(() => {
  completeDesktopBoot()
  setGatewayState('open')
})

afterEach(() => {
  cleanup()
  vi.useRealTimers()
  clearComposerAttachments()
  $backendTransitions.set({})
  $resumeExhaustedSessionId.set(null)
  setGatewayState('open')
})

const statusArgs = {
  connectionId: null,
  hasPaintedTranscript: true,
  isPrimary: true,
  onRetryResume: () => undefined,
  ownerConnectionId: null,
  profile: null,
  resumeError: undefined,
  resumeId: 'stored-1'
}

describe('useComposerConnection with this chat’s own machine down', () => {
  it('holds Send and its controls but keeps the draft editable', () => {
    const { result } = renderHook(() => useComposerConnection(false, null, true))

    expect(result.current.disabled).toBe(true)
    expect(result.current.inputDisabled).toBe(false)
    expect(result.current.reconnecting).toBe(true)
  })

  it('leaves an open machine alone', () => {
    const { result } = renderHook(() => useComposerConnection(false, null, false))

    expect(result.current.disabled).toBe(false)
    expect(result.current.inputDisabled).toBe(false)
    expect(result.current.reconnecting).toBe(false)
  })

  it('still lets a planned backend restart queue the message', () => {
    $backendTransitions.set({ default: { kind: 'restarting', profile: 'default', since: 0, source: 'launcher' } })

    const { result } = renderHook(() => useComposerConnection(false, null, true))

    expect(result.current.disabled).toBe(false)
    expect(result.current.inputDisabled).toBe(false)
  })
})

describe('ComposerConnectionNotice', () => {
  it('names the machine and offers a compact Retry', () => {
    const retry = vi.fn()

    render(
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerConnectionNotice machine="Homelab" onRetry={retry} />
      </I18nProvider>
    )

    expect(screen.getByRole('status').textContent).toContain('Homelab is unreachable')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(retry).toHaveBeenCalledTimes(1)
  })

  it('renders the connection’s own copy when the resume failed but the machine answers', () => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerConnectionNotice machine="Homelab" message="Couldn't reconnect to this session" />
      </I18nProvider>
    )

    expect(screen.getByRole('status').textContent).toContain("Couldn't reconnect to this session")
  })

  it('says “Machine unreachable” when the machine has no saved name', () => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerConnectionNotice machine={null} />
      </I18nProvider>
    )

    expect(screen.getByRole('status').textContent).toContain('Machine unreachable')
    expect(screen.queryByRole('button')).toBeNull()
  })
})

describe('useChatConnectionStatus', () => {
  it('holds Send immediately but only offers Retry for a sustained wait on the same chat', async () => {
    vi.useFakeTimers()
    const { result, rerender } = renderHook(
      ({ resumeId, resumePending }) => useChatConnectionStatus({ ...statusArgs, resumeId, resumePending }),
      { initialProps: { resumeId: 'first', resumePending: true } }
    )

    expect(result.current.blocksFullPane).toBe(false)
    expect(result.current.connectionUnusable).toBe(true)
    expect(result.current.notice).toBe('Reconnecting this chat…')
    expect(result.current.banner).toBeNull()
    await act(() => vi.advanceTimersByTimeAsync(1_500))
    rerender({ resumeId: 'second', resumePending: true })
    await act(() => vi.advanceTimersByTimeAsync(500))
    expect(result.current.banner).toBeNull()
    await act(() => vi.advanceTimersByTimeAsync(1_500))
    expect(result.current.banner).toBe('Reconnecting this chat…')
    expect(result.current.reconnecting).toBe(true)
    rerender({ resumeId: 'third', resumePending: true })
    expect(result.current.banner).toBeNull()
    rerender({ resumeId: 'third', resumePending: false })
    await act(() => vi.advanceTimersByTimeAsync(2_000))
    expect(result.current.connectionUnusable).toBe(false)
    expect(result.current.notice).toBeNull()
    expect(result.current.banner).toBeNull()
  })

  it('holds Send for a launch still starting Hermes, without calling it a reconnect', async () => {
    vi.useFakeTimers()
    $desktopBoot.set({ ...$desktopBoot.get(), running: true })
    setGatewayState('connecting')

    const status = renderHook(() => useChatConnectionStatus({ ...statusArgs, resumePending: true })).result
    const composer = renderHook(() => useComposerConnection(true, null, true)).result
    await act(() => vi.advanceTimersByTimeAsync(5_000))

    expect(status.current).toMatchObject({ banner: null, connectionUnusable: true, reconnecting: false })
    expect(composer.current).toMatchObject({ disabled: true, inputDisabled: false, reconnecting: false })

    act(() => completeDesktopBoot())
    await act(() => vi.advanceTimersByTimeAsync(2_000))
    expect(status.current.banner).toBe('Reconnecting this chat…')
    expect(composer.current.reconnecting).toBe(true)
  })

  it('disables Send while a painted resume failed but the machine answers', () => {
    $resumeExhaustedSessionId.set('stored-1')

    const { result } = renderHook(() => useChatConnectionStatus({ ...statusArgs, resumePending: true }))

    expect(result.current.connectionLost).toBe(false)
    expect(result.current.connectionUnusable).toBe(true)
    expect(result.current.banner).toBe("Couldn't reconnect to this session")
  })

  it('stands the unreachable notice down across a planned backend restart', () => {
    $backendTransitions.set({ default: { kind: 'restarting', profile: 'default', since: 0, source: 'launcher' } })
    setGatewayState('closed')

    const { result } = renderHook(() => useChatConnectionStatus({ ...statusArgs, resumePending: true }))

    expect(result.current.connectionLost).toBe(false)
    expect(result.current.connectionUnusable).toBe(false)
    expect(result.current.notice).toBeNull()
  })

  it('reports an unreachable machine and disables Send', () => {
    setGatewayState('error')

    const { result } = renderHook(() => useChatConnectionStatus({ ...statusArgs, resumePending: true }))

    expect(result.current.connectionLost).toBe(true)
    expect(result.current.connectionUnusable).toBe(true)
    expect(result.current.banner).toBe('Machine unreachable')
  })
})

describe('refusesExternalSubmit', () => {
  it('refuses an external submit while Send is held for an unreachable machine', () => {
    expect(refusesExternalSubmit(true, false, null)).toBe(true)
  })

  it('still lets a planned restart queue the external submit', () => {
    expect(refusesExternalSubmit(true, false, 'restarting')).toBe(false)
  })
})

describe('ComposerStartingNotice', () => {
  it('stays hidden until slow start and then shows immediately when a draft hides the placeholder', async () => {
    vi.useFakeTimers()
    $desktopBoot.set({ ...$desktopBoot.get(), error: null, running: true })

    const view = render(
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerStartingNotice visible={false} />
      </I18nProvider>
    )

    expect(screen.queryByRole('status')).toBeNull()
    await act(() => vi.advanceTimersByTimeAsync(1_000))
    // No draft yet: placeholder owns the starting copy.
    expect(screen.queryByRole('status')).toBeNull()

    // User starts typing once slow-start has already elapsed: notice appears without restarting the delay.
    view.rerender(
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerStartingNotice visible={true} />
      </I18nProvider>
    )
    const status = screen.getByRole('status')
    expect(status.textContent).toContain('Starting Hermes...')
    expect(status.getAttribute('data-state')).toBe('reconnecting')
    expect(screen.queryByRole('button')).toBeNull()

    // Clears once boot finishes.
    act(() => completeDesktopBoot())
    expect(screen.queryByRole('status')).toBeNull()
  })

  it('stays hidden during a fast start and clears on boot error', async () => {
    vi.useFakeTimers()
    $desktopBoot.set({ ...$desktopBoot.get(), error: null, running: true })

    render(
      <I18nProvider configClient={null} initialLocale="en">
        <ComposerStartingNotice visible={true} />
      </I18nProvider>
    )

    await act(() => vi.advanceTimersByTimeAsync(500))
    expect(screen.queryByRole('status')).toBeNull()

    await act(() => vi.advanceTimersByTimeAsync(500))
    expect(screen.getByRole('status').textContent).toContain('Starting Hermes...')

    act(() => $desktopBoot.set({ ...$desktopBoot.get(), error: 'failed', running: false }))
    expect(screen.queryByRole('status')).toBeNull()
  })

  it('shows Starting Hermes once with an attachment alone and switches to the notice once text is typed', async () => {
    vi.useFakeTimers()
    $shellChoice.set(true)
    setGatewayState('connecting')
    $desktopBoot.set({ ...$desktopBoot.get(), error: null, running: true })

    let setText!: (value: string) => void

    function Harness() {
      const aui = useAui()
      setText = value => aui.composer().setText(value)

      return (
        <ChatBar
          busy={false}
          disabled
          gateway={null}
          onCancel={vi.fn()}
          onSubmit={vi.fn(async () => true)}
          sessionId={null}
          state={{
            model: { canSwitch: false, model: '', provider: '' },
            tools: { enabled: false, label: '' },
            voice: { active: false, enabled: true }
          }}
        />
      )
    }

    function Wrapper() {
      const runtime = useExternalStoreRuntime<ThreadMessageLike>({
        convertMessage: message => message,
        isRunning: false,
        messages: [],
        onNew: async () => undefined
      })

      return (
        <AssistantRuntimeProvider runtime={runtime}>
          <MemoryRouter>
            <I18nProvider configClient={null} initialLocale="en">
              <Harness />
            </I18nProvider>
          </MemoryRouter>
        </AssistantRuntimeProvider>
      )
    }

    const { container } = render(<Wrapper />)
    await act(() => vi.advanceTimersByTimeAsync(1_100))

    const startingCopy = () =>
      [
        ...container.querySelectorAll(
          '[data-slot="portal-composer-placeholder"],[data-slot="composer-connection-notice"]'
        )
      ].map(element => element.textContent)

    expect(startingCopy()).toEqual(['Starting Hermes...'])

    await act(async () => {
      addComposerAttachment({ id: 'att-1', kind: 'file', label: 'note.txt', path: '/project/note.txt' })
    })
    expect(startingCopy()).toEqual(['Starting Hermes...'])
    expect(container.querySelector('[data-slot="composer-connection-notice"]')).toBeNull()

    await act(async () => {
      setText('hello')
    })
    expect(startingCopy()).toEqual(['Starting Hermes...'])
    expect(container.querySelector('[data-slot="composer-connection-notice"]')).not.toBeNull()
  })

  it('shows Connecting immediately during a returning remote launch and clears when connected', async () => {
    const { $remoteLaunchActive, _resetRemoteLaunchForTests } = await import('@/store/remote-launch')
    $remoteLaunchActive.set(true)
    $desktopBoot.set({ ...$desktopBoot.get(), error: null, running: true })

    try {
      render(
        <I18nProvider configClient={null} initialLocale="en">
          <ComposerStartingNotice visible={true} />
        </I18nProvider>
      )
      const status = screen.getByRole('status')
      expect(status.textContent).toContain('Connecting')
      expect(status.getAttribute('data-state')).toBe('reconnecting')

      act(() => {
        $remoteLaunchActive.set(false)
        completeDesktopBoot()
      })
      expect(screen.queryByRole('status')).toBeNull()
    } finally {
      _resetRemoteLaunchForTests()
    }
  })

  it('keeps input editable and blocks repeated sends while disconnected until connected', async () => {
    const { composerEnterGuard } = await import('./hooks/use-composer-connection')
    const guardDisconnected = composerEnterGuard({
      blockPendingPaste: () => false,
      disabled: true,
      loading: 'Loading',
      notice: 'Connecting',
      placeholder: 'Connecting',
      replyPaused: false,
      sessionLoading: false,
      title: 'Wait'
    })
    // Repeated Enter while disconnected is blocked (returns true); draft is untouched.
    expect(guardDisconnected(true)).toBe(true)
    expect(guardDisconnected(true)).toBe(true)

    const guardConnected = composerEnterGuard({
      blockPendingPaste: () => false,
      disabled: false,
      loading: 'Loading',
      notice: null,
      placeholder: 'Ask',
      replyPaused: false,
      sessionLoading: false,
      title: 'Wait'
    })
    expect(guardConnected(true)).toBe(false)
  })
})
