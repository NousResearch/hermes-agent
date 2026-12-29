// Bug #178467: a finished turn folds the notes written between tool calls under "Worked for", but the
// footer's Read aloud, Copy and Reply still took every text part of the bubble, so they read the notes
// out before the answer. The default actions take the targeted answer whether or not the notes are on
// screen; Shift-click Read aloud and Copy full response take everything the assistant wrote.
import { AssistantRuntimeProvider, type ThreadMessage, useExternalStoreRuntime } from '@assistant-ui/react'
import { act, cleanup, fireEvent, render, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '@/app/chat/composer/scope'
import { type GatewayFrame, playFrames } from '@/app/session/hooks/use-message-stream/test-harness'
import { type ChatMessage, toChatMessages } from '@/lib/chat-messages'
import { coalesceToolOnlyAssistants, createToolMergeCache, toRuntimeMessage } from '@/lib/chat-runtime'
import { playSpeechText } from '@/lib/voice-playback'
import { $replyTargets, replyExcerpt, replyTargetFor } from '@/store/reply-target'
import { $showToolActivity } from '@/store/tool-activity'
import { $toolDisclosureStates } from '@/store/tool-view'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime } from '../test-utils'

import { Thread } from '.'

// The audio boundary: what Read aloud hands to playback, with nothing synthesized or played.
vi.mock('@/lib/voice-playback', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  playSpeechText: vi.fn()
}))

const CHAT = 'chat-178467'
// Longer than a reply quote (240 characters), so a leaked note crowds the answer out of it.
const NOTE = `Checking the shards first. ${'Each shard is opened and counted in turn. '.repeat(7)}`.trim()
const RECHECK = 'Counting once more to be sure.'
const ANSWER = 'All 18 shards are healthy.'

let clock = 0

const said = (content: string, extra: Partial<SessionMessage> = {}): SessionMessage => ({
  role: 'assistant',
  content,
  timestamp: ++clock,
  ...extra
})

const prompt = (content = 'Are the shards healthy?') => said(content, { role: 'user' })

/** A stored model response that says `content`, then runs one tool. */
function worked(content: string, name = 'terminal'): SessionMessage[] {
  const id = `call-${++clock}`

  return [
    said(content, { tool_calls: [{ id, type: 'function', function: { name, arguments: '{"command":"ls"}' } }] }),
    said('ok', { role: 'tool', tool_call_id: id, tool_name: name })
  ]
}

/** The same turn as the gateway streams it; `sealed` when interim delivery closes the note's bubble. */
async function streamed(sealed: boolean): Promise<ChatMessage[]> {
  const reply = await playFrames(CHAT, [
    ['message.start', {}],
    ['message.delta', { text: NOTE }],
    ...(sealed ? [['message.interim', { already_streamed: true, text: NOTE }] satisfies GatewayFrame] : []),
    ['tool.start', { args: { command: 'ls' }, name: 'terminal', tool_id: 'call-live' }],
    ['tool.complete', { name: 'terminal', result: 'ok', tool_id: 'call-live' }],
    ['message.delta', { text: ANSWER }],
    ['message.complete', { text: ANSWER }]
  ])

  return [...toChatMessages([prompt()]), ...reply]
}

// How text parts are joined is not this bug's concern, only which of them are there and in what order.
const bare = (...texts: string[]) => texts.join('').replace(/\s+/g, '')

async function renderReply(messages: ChatMessage[]) {
  const writeText = vi.fn().mockResolvedValue(undefined)
  vi.stubGlobal('navigator', { ...navigator, clipboard: { writeText } })
  const drawn = coalesceToolOnlyAssistants(messages, createToolMergeCache())

  const { container } = render(
    <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, sessionKey: CHAT }}>
      <ThreadRuntime messages={drawn.map(toRuntimeMessage)}>
        <Thread sessionKey={CHAT} />
      </ThreadRuntime>
    </ComposerScopeProvider>
  )

  const actions = await waitFor(() => {
    const bars = container.querySelectorAll<HTMLElement>('[data-slot="aui_msg-actions"]')
    expect(bars).toHaveLength(1)

    return within(bars[0]!)
  })

  const speak = async (shiftKey = false) => {
    vi.mocked(playSpeechText).mockClear()
    fireEvent.click(actions.getByRole('button', { name: /^read aloud/i }), { shiftKey })
    await waitFor(() => expect(playSpeechText).toHaveBeenCalledOnce())

    return vi.mocked(playSpeechText).mock.calls[0]![0]
  }

  const copy = async (name: RegExp) => {
    writeText.mockClear()
    fireEvent.click(actions.getByRole('button', { name }))
    await waitFor(() => expect(writeText).toHaveBeenCalledOnce())

    return writeText.mock.calls[0]![0] as string
  }

  const quote = () => {
    fireEvent.click(actions.getByRole('button', { name: /^reply$/i }))

    return replyTargetFor(CHAT)?.excerpt
  }

  return {
    actions,
    bubbles: drawn.filter(message => message.role === 'assistant'),
    container,
    copyFull: () => copy(/^copy full response$/i),
    defaults: async () => ({ copied: await copy(/^copy$/i), quoted: quote(), spoken: await speak() }),
    lines: () => [
      ...container.querySelectorAll<HTMLElement>('[data-slot="aui_turn-work-summary"] button[aria-expanded]')
    ],
    speakFull: () => speak(true)
  }
}

stubThreadViewportSize()

beforeEach(() => {
  stubThreadEnvironment()
  vi.mocked(playSpeechText).mockReset().mockResolvedValue(true)
  $replyTargets.set({})
  $showToolActivity.set(true)
  $toolDisclosureStates.set({})
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

describe('default Read aloud, Copy and Reply', () => {
  it.each([
    ['reloaded from history', 1, async () => toChatMessages([prompt(), ...worked(NOTE), said(ANSWER)])],
    ['streamed into one bubble', 1, () => streamed(false)],
    ['streamed with the note sealed', 2, () => streamed(true)]
  ])('take only the answer of a turn %s', async (_shape, bubbles, turn) => {
    const reply = await renderReply(await turn())

    expect(reply.bubbles).toHaveLength(bubbles)
    expect(reply.lines()).toHaveLength(1)
    expect(await reply.defaults()).toEqual({ copied: ANSWER, quoted: ANSWER, spoken: ANSWER })
  })

  // Three lines: the long finding and the delivered file are answers the fold keeps in view, and they
  // cut the work around them. The first line holds NOTE, the last one RECHECK.
  it.each<[string, number[], boolean, boolean, boolean]>([
    ['with every line closed', [], true, false, false],
    ['with only the first line open', [0], true, true, false],
    ['with every line open', [0, 1, 2], true, true, true],
    ['with a line opened and closed again', [0, 0], true, false, false],
    ['with tool activity hidden, which draws the notes inline', [], false, true, true]
  ])('keep every answer and skip the notes %s', async (_view, clicks, toolActivity, noteShown, recheckShown) => {
    const finding = `Full finding. ${'Every column was read back and matched. '.repeat(20)}`.trim()
    const file = 'The log is attached.\n\n[build.log](#media:%2Ftmp%2Fbuild.log)'

    const reply = await renderReply(
      toChatMessages([prompt(), ...worked(NOTE), ...worked(finding), ...worked(file), ...worked(RECHECK), said(ANSWER)])
    )

    expect(reply.lines()).toHaveLength(3)
    clicks.forEach(line => fireEvent.click(reply.lines()[line]!))
    act(() => $showToolActivity.set(toolActivity))
    expect([NOTE, RECHECK].map(note => reply.container.textContent!.includes(note))).toEqual([noteShown, recheckShown])

    const { copied, quoted, spoken } = await reply.defaults()

    expect(bare(spoken)).toBe(bare(finding, file, ANSWER))
    expect(copied).toBe(spoken)
    expect(quoted).toBe(replyExcerpt(spoken))
  })

  it('take what a stopped turn leaves in view, though a call follows it', async () => {
    const partial = 'So far 12 shards are healthy.'
    // How the backend closes a turn stopped during its tool run: no reply, an empty hidden row.
    const stop: Partial<SessionMessage> = { display_kind: 'hidden', display_metadata: '{"interrupted": true}' }
    const reply = await renderReply(toChatMessages([prompt(), ...worked(NOTE), ...worked(partial), said('', stop)]))

    expect(reply.container.querySelector('[data-slot="aui_assistant-message-stopped"]')).not.toBeNull()
    expect(await reply.defaults()).toEqual({ copied: partial, quoted: partial, spoken: partial })
  })

  it.each([
    ['no tool ran', () => [said(ANSWER)], [ANSWER]],
    ['the only call came after the answer', () => worked(ANSWER), [ANSWER]],
    [
      'the only call draws no row, so nothing folds',
      () => [...worked(RECHECK, 'todo'), said(ANSWER)],
      [RECHECK, ANSWER]
    ]
  ])('take the whole reply, with no full-response copy, when %s', async (_why, rows, texts) => {
    const reply = await renderReply(toChatMessages([prompt(), ...rows()]))
    const { copied, quoted, spoken } = await reply.defaults()

    expect([copied, quoted!, spoken].map(text => bare(text))).toEqual(Array(3).fill(bare(...texts)))
    expect(reply.actions.queryByRole('button', { name: /copy full response/i })).toBeNull()
  })
})

describe('Shift-click Read aloud and Copy full response', () => {
  it('keep the notes of a reply that is a single bubble', async () => {
    const reply = await renderReply(toChatMessages([prompt(), ...worked(NOTE), said(ANSWER)]))

    expect(reply.bubbles).toHaveLength(1)
    expect(bare(await reply.speakFull())).toBe(bare(NOTE, ANSWER))
    expect(bare(await reply.copyFull())).toBe(bare(NOTE, ANSWER))
  })

  it('span a background continuation whose default scope is its last answer', async () => {
    const started = 'The count is running.'
    const notice = '[IMPORTANT: Background process proc_example completed normally (exit code 0).\nOutput:\n18.]'

    const reply = await renderReply(
      toChatMessages([prompt(), said(started), prompt(notice), ...worked(NOTE), said(ANSWER)])
    )

    expect(reply.bubbles).toHaveLength(2)
    expect(bare(await reply.speakFull())).toBe(bare(started, NOTE, ANSWER))
    expect(bare(await reply.copyFull())).toBe(bare(started, NOTE, ANSWER))
    expect(await reply.defaults()).toEqual({ copied: ANSWER, quoted: ANSWER, spoken: ANSWER })
  })
})

// While any turn of a response runs, all of it is drawn unfolded. The answer an earlier turn finished keeps the
// footer until the next one says something, and is still only the answer.
describe('a finished answer while the next turn of its response runs', () => {
  const answered = () => [prompt(), ...worked(NOTE), said(ANSWER)]
  const notice = '[IMPORTANT: Background process proc_example completed normally (exit code 0).\nOutput:\n18.]'

  const receipted = (messages: ChatMessage[]) =>
    messages.map((message, index) =>
      index === messages.length - 1 ? { ...message, persistedTurn: { complete: true, row_ids: [2, 3, 4] } } : message
    )

  /** The next turn's bubble before anything is in it. */
  const wake = (extra: Partial<ChatMessage> = {}): ChatMessage => ({
    id: 'wake',
    role: 'assistant',
    parts: [],
    pending: true,
    ...extra
  })

  it.each<[string, () => ChatMessage[]]>([
    ['a delivered result', () => [...toChatMessages([...answered(), prompt(notice)]), wake()]],
    ['a hidden prompt', () => [...toChatMessages(answered()), wake({ afterHiddenPrompt: true })]],
    ['its own receipt', () => [...receipted(toChatMessages(answered())), wake()]]
  ])('is all the defaults take when %s ends its turn', async (_boundary, turns) => {
    const reply = await renderReply(turns())

    expect(reply.bubbles).toHaveLength(2)
    expect(reply.lines()).toHaveLength(0)
    expect(reply.container.textContent).toContain(NOTE)
    expect(await reply.defaults()).toEqual({ copied: ANSWER, quoted: ANSWER, spoken: ANSWER })
    expect(bare(await reply.speakFull())).toBe(bare(NOTE, ANSWER))
    expect(bare(await reply.copyFull())).toBe(bare(NOTE, ANSWER))
  })

  it('is all Copy takes before the next turn has a bubble', async () => {
    const writeText = vi.fn().mockResolvedValue(undefined)
    vi.stubGlobal('navigator', { ...navigator, clipboard: { writeText } })
    const messages = receipted(toChatMessages(answered())).map(toRuntimeMessage)

    function Started() {
      const runtime = useExternalStoreRuntime<ThreadMessage>({ messages, isRunning: true, onNew: async () => {} })

      return (
        <AssistantRuntimeProvider runtime={runtime}>
          <Thread sessionKey={CHAT} />
        </AssistantRuntimeProvider>
      )
    }

    const { container } = render(<Started />)

    const footer = await waitFor(() => {
      const bar = container.querySelector<HTMLElement>('[data-slot="aui_msg-actions"]')
      expect(bar).not.toBeNull()

      return bar!
    })

    fireEvent.click(within(footer).getByRole('button', { name: /^copy$/i }))

    await waitFor(() => expect(writeText).toHaveBeenCalledWith(ANSWER))
  })

  it('is not guessed at in a turn nothing has ended', async () => {
    const reply = await renderReply([...toChatMessages([prompt(), ...worked(NOTE), said(RECHECK)]), wake()])
    const { copied, quoted, spoken } = await reply.defaults()

    expect([copied, spoken].map(text => bare(text))).toEqual(Array(2).fill(bare(NOTE, RECHECK)))
    expect(quoted).toBe(replyExcerpt(spoken))
  })
})
