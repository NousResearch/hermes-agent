// Bug #178467: a finished turn folds the notes written between tool calls under "Worked for", but
// Read aloud still took every text part of the bubble, so it read the notes out before the answer.
// A plain click reads the answer whether or not the line is open; Shift-click reads everything.
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { type GatewayFrame, playFrames } from '@/app/session/hooks/use-message-stream/test-harness'
import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { coalesceToolOnlyAssistants, createToolMergeCache, toRuntimeMessage } from '@/lib/chat-runtime'
import { playSpeechText } from '@/lib/voice-playback'
import { $showToolActivity } from '@/store/tool-activity'
import { $toolDisclosureStates } from '@/store/tool-view'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment, stubThreadViewportSize } from '../test-utils'

import { Thread } from '.'

// The audio boundary: what Read aloud hands to playback, with nothing synthesized or played.
vi.mock('@/lib/voice-playback', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  playSpeechText: vi.fn()
}))

const CHAT = 'chat-178467'
const NOTE = 'Now checking free disk space with df.'
const ANSWER = 'The disk is 41% full and the system has been up for nine days.'

let clock = 0

const said = (content: string, extra: Partial<SessionMessage> = {}): SessionMessage => ({
  role: 'assistant',
  content,
  timestamp: ++clock,
  ...extra
})

const prompt = () => said('How full is the disk?', { role: 'user' })

/** A stored model response that says `content`, then runs one tool. */
function worked(content: string, name = 'terminal'): SessionMessage[] {
  const id = `call-${++clock}`

  return [
    said(content, { tool_calls: [{ id, type: 'function', function: { name, arguments: '{"command":"df"}' } }] }),
    said('ok', { role: 'tool', tool_call_id: id, tool_name: name })
  ]
}

const stored = () => toChatMessages([prompt(), ...worked(NOTE), said(ANSWER)])

/** The same turn as the gateway streams it; `sealed` when interim delivery closes the note's bubble. */
async function streamed(sealed: boolean): Promise<ChatMessage[]> {
  const reply = await playFrames(CHAT, [
    ['message.start', {}],
    ['message.delta', { text: NOTE }],
    ...(sealed ? [['message.interim', { already_streamed: true, text: NOTE }] satisfies GatewayFrame] : []),
    ['tool.start', { args: { command: 'df' }, name: 'terminal', tool_id: 'call-live' }],
    ['tool.complete', { name: 'terminal', result: 'ok', tool_id: 'call-live' }],
    ['message.delta', { text: ANSWER }],
    ['message.complete', { text: ANSWER }]
  ])

  return [...toChatMessages([prompt()]), ...reply]
}

// How text parts are joined is not this bug's concern, only which of them are there and in what order.
const bare = (...texts: string[]) => texts.join('').replace(/\s+/g, '')

function Chat({ messages, running }: { messages: ThreadMessage[]; running: boolean }) {
  const runtime = useExternalStoreRuntime<ThreadMessage>({ isRunning: running, messages, onNew: async () => {} })

  return (
    <AssistantRuntimeProvider runtime={runtime}>
      <Thread sessionKey={CHAT} />
    </AssistantRuntimeProvider>
  )
}

function renderChat(messages: ChatMessage[]) {
  const writeText = vi.fn().mockResolvedValue(undefined)
  vi.stubGlobal('navigator', { ...navigator, clipboard: { writeText } })
  const cache = createToolMergeCache()
  const draw = (next: ChatMessage[]) => coalesceToolOnlyAssistants(next, cache).map(toRuntimeMessage)
  const view = render(<Chat messages={draw(messages)} running={false} />)

  const button = async (name: RegExp) => {
    const bar = await waitFor(() => {
      const last = [...view.container.querySelectorAll<HTMLElement>('[data-slot="aui_msg-actions"]')].at(-1)
      expect(last).toBeDefined()

      return last!
    })

    return within(bar).getByRole('button', { name })
  }

  return {
    copy: async () => {
      fireEvent.click(await button(/^copy$/i))
      await waitFor(() => expect(writeText).toHaveBeenCalledOnce())

      return bare(writeText.mock.calls[0]![0] as string)
    },
    line: () => view.container.querySelector<HTMLElement>('[data-slot="aui_turn-work-summary"] button[aria-expanded]'),
    show: (next: ChatMessage[], running: boolean) => view.rerender(<Chat messages={draw(next)} running={running} />),
    speak: async (shiftKey = false) => {
      vi.mocked(playSpeechText).mockClear()
      fireEvent.click(await button(/^read aloud/i), { shiftKey })
      await waitFor(() => expect(playSpeechText).toHaveBeenCalledOnce())

      return bare(vi.mocked(playSpeechText).mock.calls[0]![0])
    },
    text: () => view.container.textContent ?? ''
  }
}

stubThreadViewportSize()

beforeEach(() => {
  stubThreadEnvironment()
  vi.mocked(playSpeechText).mockReset().mockResolvedValue(true)
  $showToolActivity.set(true)
  $toolDisclosureStates.set({})
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it.each([
  ['reloaded from history', async () => stored()],
  ['streamed into one bubble', () => streamed(false)],
  ['streamed with the note sealed', () => streamed(true)]
])('a click reads only the answer of a turn %s, and Shift-click its notes too', async (_shape, turn) => {
  const chat = renderChat(await turn())

  expect(await chat.speak()).toBe(bare(ANSWER))
  expect(await chat.speak(true)).toBe(bare(NOTE, ANSWER))

  // Looking at the notes does not change what is read.
  fireEvent.click(chat.line()!)
  expect(chat.text()).toContain(NOTE)
  expect(await chat.speak()).toBe(bare(ANSWER))
})

it('Copy still takes the whole reply', async () => {
  expect(await renderChat(stored()).copy()).toBe(bare(NOTE, ANSWER))
})

it('what no "Worked for" line holds is read as it is shown', async () => {
  // The only call draws no row, so nothing folds.
  const quiet = renderChat(toChatMessages([prompt(), ...worked(NOTE, 'todo'), said(ANSWER)]))
  expect(await quiet.speak()).toBe(bare(NOTE, ANSWER))
  cleanup()

  // Tool activity off: the notes are part of the reply on screen.
  const chat = renderChat(stored())
  act(() => $showToolActivity.set(false))
  expect(chat.line()).toBeNull()
  expect(await chat.speak()).toBe(bare(NOTE, ANSWER))
})

it('a follow-up turn that comes and goes leaves the answer the only thing read', async () => {
  const answered = stored()
  const chat = renderChat(answered)
  expect(await chat.speak()).toBe(bare(ANSWER))

  const wake: ChatMessage = { afterHiddenPrompt: true, id: 'wake', parts: [], pending: true, role: 'assistant' }
  chat.show([...answered, wake], true)
  await waitFor(() => expect(chat.line()).toBeNull())
  chat.show(answered, false)
  await waitFor(() => expect(chat.line()).not.toBeNull())

  expect(await chat.speak()).toBe(bare(ANSWER))
})
