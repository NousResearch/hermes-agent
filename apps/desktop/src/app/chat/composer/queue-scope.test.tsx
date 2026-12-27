import { AssistantRuntimeProvider, type ThreadMessageLike, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type { ClientSessionState } from '@/app/types'
import { registry } from '@/contrib/registry'
import type { HermesConnection } from '@/global'
import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import { mainComposerScope } from '@/store/composer'
import { $queuedPromptsBySession, enqueueQueuedPrompt } from '@/store/composer-queue'
import { clearReplyTarget, setReplyTarget } from '@/store/reply-target'
import { $connection } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import { COMPOSER_AREAS, type ComposerFollowUpProps } from './contrib'
import { composerPlainText, RICH_INPUT_SLOT } from './rich-editor'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from './scope'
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

function Harness({ queueSessionKey, onSubmit = async () => true, ...props }: Partial<ChatBarProps>) {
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
            onSubmit={onSubmit}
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

it.each([
  ['new input', ['second message'], undefined, true, 'second message'],
  ['active composition', [], 'active', true, 'first message'],
  ['composition commits the same text', [], 'committed', true, 'first message'],
  ['cancelled composition', [], 'cancelled', true, ''],
  ['retyped identical draft', ['', 'first message'], undefined, true, 'first message'],
  ['unchanged draft', [], undefined, true, ''],
  ['rejected queue', [], undefined, false, 'first message']
] as const)('settles a server queue receipt with %s', async (_case, edits, composition, accepted, expected) => {
  const previousConnection = $connection.get()
  $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as HermesConnection)

  try {
    const ack = Promise.withResolvers<boolean>()
    const onSubmit = vi.fn<ChatBarProps['onSubmit']>(() => ack.promise)
    const { container } = render(<Harness onSubmit={onSubmit} queueSessionKey="session-a" />)
    const editor = container.querySelector<HTMLElement>(`[data-slot="${RICH_INPUT_SLOT}"]`)!
    // Hold the input flush: the gateway may answer between a DOM edit and its next frame.
    vi.spyOn(window, 'requestAnimationFrame').mockImplementation(() => 1)
    await act(async () => {
      editor.textContent = 'first message'
      fireEvent.input(editor)
      fireEvent.keyDown(editor, { ctrlKey: true, key: 'Enter' })
    })
    expect(onSubmit).toHaveBeenCalledExactlyOnceWith('first message', expect.objectContaining({ fromQueue: true }))

    if (composition) {
      fireEvent.compositionStart(editor)
      if (composition !== 'active') {
        fireEvent.compositionEnd(editor, { data: composition === 'committed' ? 'first message' : '' })
      }
    }

    for (const text of edits) {
      editor.textContent = text
      fireEvent.input(editor)
    }

    await act(async () => {
      ack.resolve(accepted)
    })

    expect(composerPlainText(editor)).toBe(expected)
    expect(onSubmit).toHaveBeenCalledTimes(1)
  } finally {
    cleanup()
    vi.restoreAllMocks()
    $connection.set(previousConnection)
  }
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
  // The turn is over but still settling a job card: the gateway hands a steer back, so it runs next.
  onSteer.mockResolvedValueOnce(false)
  await type('one more thing')
  await act(async () => followUp.send('steer'))
  expect($queuedPromptsBySession.get()['stored-a']?.map(entry => entry.text)).toEqual(['later', 'one more thing'])
  await type('/help')
  expect(followUp.enter).toBeNull()
  expect(Object.values(followUp.available).some(Boolean)).toBe(false)
  await type('new draft')
  const stale = followUp.send
  view.rerender(<Harness {...props} sessionLoading />)
  expect(followUp.enter).toBeNull()
  await act(async () => { stale('steer'); followUp.send('interrupt') })
  expect(onSteer).toHaveBeenCalledTimes(3)
  view.rerender(<Harness {...props} busy={false} />)
  expect(screen.queryByText('follow-ups')).toBeNull()
})

it('offers Queue for a quote instead of advertising a correction that cannot carry it', async ({ onTestFinished }) => {
  policy.mockReturnValue('interrupt')
  const replyTo = { author: 'assistant' as const, excerpt: 'earlier', messageId: 'old' }
  const sessionKey = 'stored-a'
  setReplyTarget(sessionKey, replyTo)
  onTestFinished(() => clearReplyTarget(sessionKey))
  let actions!: ComposerFollowUpProps
  onTestFinished(registry.register({
    area: COMPOSER_AREAS.followUp,
    id: 'quoted-actions',
    data: { render: (props: ComposerFollowUpProps) => { actions = props; return null } }
  }))
  render(
    <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, sessionKey }}>
      <Harness onSteer={vi.fn(async () => true)} queueSessionKey={sessionKey} />
    </ComposerScopeProvider>
  )
  const editor = screen.getByRole('textbox')
  editor.textContent = 'About that answer'
  fireEvent.input(editor)
  await waitFor(() => expect(actions.available.queue).toBe(true))
  expect(actions.enter).toBe('queue')
  expect(actions.shortcuts.queue).toContain('↵')
  expect(actions.available).toEqual({ interrupt: false, steer: false, aside: false, queue: true })
  await act(async () => actions.send('queue'))
  expect($queuedPromptsBySession.get()[sessionKey]?.[0]).toMatchObject({ replyTo, text: 'About that answer' })
})

it('uses native attachment routing for Redirect and sends the draft files with an aside', async ({ onTestFinished }) => {
  policy.mockReturnValue('interrupt')
  const onCancel = vi.fn()
  const onSubmit = vi.fn(async () => true)
  let actions!: ComposerFollowUpProps
  onTestFinished(registry.register({
    area: COMPOSER_AREAS.followUp,
    id: 'attached-actions',
    data: { render: (props: ComposerFollowUpProps) => { actions = props; return null } }
  }))
  render(<Harness onCancel={onCancel} onSubmit={onSubmit} queueSessionKey="stored-a" />)
  const file = { id: 'n', label: 'notes.md', kind: 'file' as const, occurrenceId: 'note' }
  act(() => mainComposerScope.$attachments.set([file]))
  expect(actions.enter).toBe('interrupt')
  expect(actions.available).toEqual({ interrupt: true, steer: false, aside: false, queue: true })
  const editor = screen.getByRole('textbox')
  editor.textContent = 'Read this?'
  fireEvent.input(editor)
  await waitFor(() => expect(actions.available.aside).toBe(true))
  await act(async () => actions.send('aside'))
  expect(onSubmit).toHaveBeenCalledWith('/btw Read this?', expect.objectContaining({ attachments: [file] }))
  expect(onCancel).not.toHaveBeenCalled()
  act(() => mainComposerScope.$attachments.set([file]))
  await act(async () => actions.send('interrupt'))
  expect(onCancel).toHaveBeenCalledTimes(1)
  expect($queuedPromptsBySession.get()['stored-a']?.[0]).toMatchObject({ attachments: [file], interruptTurn: true })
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
  expect(onSteer).toHaveBeenLastCalledWith('next', 'interrupt')
})
