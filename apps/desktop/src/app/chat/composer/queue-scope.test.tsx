import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { registry } from '@/contrib/registry'
import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import { mainComposerScope } from '@/store/composer'
import { $queuedPromptsBySession, enqueueQueuedPrompt } from '@/store/composer-queue'
import { $sessionStates } from '@/store/session-states'

import { COMPOSER_AREAS, type ComposerFollowUpProps } from './contrib'
import type { ChatBarProps, ChatBarState } from './types'

import { ChatBar } from './index'

afterEach(() => {
  cleanup()
  $queuedPromptsBySession.set({})
  $sessionStates.set({})
  mainComposerScope.clear()
  localStorage.clear()
})

const chatBarState: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { enabled: false, active: false }
}

function Harness({ queueSessionKey, ...props }: Partial<ChatBarProps>) {
  const runtime = useExternalStoreRuntime({
    convertMessage: (message: ThreadMessageLike) => message,
    isRunning: true,
    messages: [] as ThreadMessageLike[],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <MemoryRouter>
        <I18nProvider configClient={null} initialLocale="en">
          <ChatBar
            busy
            disabled={false}
            freshDraftKey="__new__:fresh"
            gateway={null}
            onCancel={vi.fn()}
            onSubmit={vi.fn(async () => true)}
            queueSessionKey={queueSessionKey}
            // The runtime of the chat just left is still active for a frame after the switch.
            sessionId="session-a"
            state={chatBarState}
            {...props}
          />
        </I18nProvider>
      </MemoryRouter>
    </AssistantRuntimeProvider>
  )
}

it('a new chat does not show the queue of the session just left (#139190)', async () => {
  $sessionStates.set({ 'session-a': { storedSessionId: 'session-a' } as ClientSessionState })
  enqueueQueuedPrompt('session-a', { attachments: [], text: 'for A' })

  const view = render(<Harness queueSessionKey="session-a" />)
  expect(await screen.findByText(en.composer.queued(1))).toBeTruthy()

  view.rerender(<Harness queueSessionKey={null} />)
  expect(screen.queryByText(en.composer.queued(1))).toBeNull()
})

const policy = vi.hoisted(() => vi.fn(() => 'interrupt'))
vi.mock('@/app/session/hooks/use-busy-input-mode', () => ({ useBusyInputMode: policy }))

it('gives a busy contribution the tile’s real actions and only the applicable shortcuts', async ({ onTestFinished }) => {
  policy.mockReturnValue('interrupt')
  const onSteer = vi.fn(async () => true)
  const onSubmit = vi.fn(async () => true)
  let followUp!: ComposerFollowUpProps
  const dispose = registry.register({
    area: COMPOSER_AREAS.followUp,
    id: 'test-actions',
    data: { render: (props: ComposerFollowUpProps) => { followUp = props; return <span>follow-ups</span> } }
  })
  onTestFinished(dispose)
  const props = { onSteer, onSubmit, queueSessionKey: 'stored-a' }
  const view = render(<Harness {...props} />)
  const editor = screen.getByRole('textbox')
  const type = async (text: string) => {
    editor.textContent = text
    fireEvent.input(editor)
    await waitFor(() => expect(text.startsWith('/') ? followUp.enter === null : followUp.available.queue).toBe(true))
  }
  expect(followUp.enter).toBe('interrupt')
  expect(Object.values(followUp.available).some(Boolean)).toBe(false)
  expect(followUp.shortcuts.interrupt).toBeNull()
  await type('keep the tests')
  expect(followUp.shortcuts.interrupt).toContain('↵')
  expect(followUp.shortcuts.queue).toContain('↵')
  editor.textContent = 'keep the tests too'
  await act(async () => followUp.send('steer'))
  expect(onSteer).toHaveBeenCalledWith('keep the tests too', 'steer')
  policy.mockReturnValue('steer')
  await type('start over')
  expect(followUp.enter).toBe('steer')
  await act(async () => followUp.send('interrupt'))
  expect(onSteer).toHaveBeenCalledWith('start over', 'interrupt')
  await type('how far?')
  await act(async () => followUp.send('aside'))
  expect(onSubmit).toHaveBeenCalledWith('/btw how far?', expect.anything())
  await type('later')
  await act(async () => followUp.send('queue'))
  expect($queuedPromptsBySession.get()['stored-a']?.[0]?.text).toBe('later')
  await type('/help')
  expect(followUp.enter).toBeNull()
  expect(Object.values(followUp.available).some(Boolean)).toBe(false)
  await type('new draft')
  const stale = followUp.send
  view.rerender(<Harness {...props} sessionLoading />)
  expect(followUp.enter).toBeNull()
  await act(async () => { stale('steer'); followUp.send('interrupt') })
  expect(onSteer).toHaveBeenCalledTimes(2)
  view.rerender(<Harness {...props} busy={false} />)
  expect(screen.queryByText('follow-ups')).toBeNull()
})

it('opts into checkpoint-only empty Enter without changing stock queue delivery after removal', async () => {
  const onSteer = vi.fn(async () => false)
  const onCancel = vi.fn()
  enqueueQueuedPrompt('stored-b', { attachments: [], text: 'next' })
  const dispose = registry.register({
    area: COMPOSER_AREAS.followUp,
    id: 'test-queue',
    data: { safeQueue: true, render: () => null }
  })
  render(<Harness onCancel={onCancel} onSteer={onSteer} queueSessionKey="stored-b" sessionId="session-b" />)
  const enter = () => fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' })
  try {
    await act(async () => { enter() })
    expect(onSteer).toHaveBeenCalledExactlyOnceWith('next', 'steer')
    expect(onCancel).not.toHaveBeenCalled()
    expect($queuedPromptsBySession.get()['stored-b']?.[0]?.text).toBe('next')
  } finally {
    act(dispose)
  }
  enter()
  await waitFor(() => expect(onCancel).toHaveBeenCalledTimes(1))
  expect(onSteer).toHaveBeenLastCalledWith('next')
})
