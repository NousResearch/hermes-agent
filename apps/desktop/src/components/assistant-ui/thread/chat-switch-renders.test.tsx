import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
import { type ComponentProps, type ReactNode, useState } from 'react'
import { flushSync } from 'react-dom'
import { afterEach, expect, it, vi } from 'vitest'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE, useComposerScope } from '@/app/chat/composer/scope'
import type * as Tooltips from '@/components/ui/tooltip'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { TranscriptWindowProvider } from './transcript-window'

import { Thread } from '.'

const buttons = vi.hoisted(() => ({ renders: 0 }))

// Every message has tooltipped buttons: they render again when the message's content does.
vi.mock('@/components/ui/tooltip', async importOriginal => {
  const original = await importOriginal<typeof Tooltips>()

  return {
    ...original,
    Tip: (props: ComponentProps<typeof original.Tip>) => {
      buttons.renders += 1

      return <original.Tip {...props} />
    }
  }
})

vi.mock('@/app/chat/composer/scope', async importOriginal => {
  const original = await importOriginal<Record<string, unknown>>()

  return { ...original, useComposerScope: vi.fn(original.useComposerScope as () => unknown) }
})

stubThreadEnvironment()
stubThreadViewportSize()
afterEach(cleanup)

const TURNS = 8

const prompts = (chat: string) =>
  Array.from(
    { length: TURNS },
    (_, turn) =>
      ({
        id: `${chat}-${turn}`,
        role: 'user',
        content: [{ type: 'text', text: `${chat} prompt ${turn}` }],
        attachments: [],
        createdAt: new Date('2026-08-01T00:00:00.000Z'),
        metadata: { custom: {} }
      }) as unknown as ThreadMessage
  )

const chats = { a: prompts('a'), b: prompts('b') }
const transcriptWindow = { expandWindow: () => {}, olderAvailable: false }
let showScope!: (chat: 'a' | 'b') => void
let showMessages!: (chat: 'a' | 'b') => void

const scopes = { a: { ...MAIN_COMPOSER_SCOPE, sessionKey: 'a' }, b: { ...MAIN_COMPOSER_SCOPE, sessionKey: 'b' } }

function Messages() {
  const [shown, setShown] = useState<'a' | 'b'>('a')
  showMessages = setShown

  const runtime = useExternalStoreRuntime<ThreadMessage>({
    isRunning: false,
    messages: chats[shown],
    onNew: async () => {}
  })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <TranscriptWindowProvider value={transcriptWindow}>
        <Thread sessionId={shown} sessionKey={shown} />
      </TranscriptWindowProvider>
    </AssistantRuntimeProvider>
  )
}

// Only the scope moves with this state: its child element stays the same.
function Scope({ children }: { children: ReactNode }) {
  const [scope, setScope] = useState<'a' | 'b'>('a')
  showScope = setScope

  return <ComposerScopeProvider value={scopes[scope]}>{children}</ComposerScopeProvider>
}

const chat = (
  <Scope>
    <Messages />
  </Scope>
)

const mounted = () => screen.getAllByText(/^a prompt/).length
const scopesRead = () => vi.mocked(useComposerScope).mock.results.map(result => result.value.sessionKey)

it('leaves the messages of the old chat alone while a switch waits for the new ones', async () => {
  render(chat)
  // Older messages mount in the background: count only once they are all there.
  await waitFor(() => expect(mounted()).toBe(TURNS))
  expect(buttons.renders).toBeGreaterThanOrEqual(mounted())

  buttons.renders = 0
  let whileWaiting = -1
  await act(async () => {
    flushSync(() => showScope('b'))
    whileWaiting = buttons.renders
    flushSync(() => showMessages('b'))
  })

  expect(whileWaiting).toBe(0)
  await screen.findByText('b prompt 7')
})

it('lets messages that stay follow a chat that got a new id', async () => {
  render(chat)
  await screen.findByText('a prompt 7')
  vi.mocked(useComposerScope).mockClear()

  await act(async () => showScope('b'))

  expect(scopesRead().filter(key => key === 'b').length).toBeGreaterThanOrEqual(mounted())
})
