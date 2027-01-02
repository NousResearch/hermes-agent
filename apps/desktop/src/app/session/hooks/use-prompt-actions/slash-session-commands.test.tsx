import { JsonRpcGatewayError } from '@hermes/shared'
import { cleanup } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { CanonicalDesktopProtocol } from '@/api/canonical-protocol'
import { returnSlashFiles } from '@/app/chat/composer/hooks/return-slash-files'
import { getSessionMessages } from '@/hermes'
import { en } from '@/i18n/en'
import { type ChatMessage, textPart } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { createComposerAttachmentScope } from '@/store/composer'
import { $queuedPromptsBySession } from '@/store/composer-queue'
import { $connection } from '@/store/session'
import { dropSessionState, publishSessionState } from '@/store/session-states'

import { actRender, Harness, type HarnessHandle, RUNTIME_SESSION_ID } from './index-test-utils'
import { clearSingleFlightSessionResumeState } from './single-flight-resume'
import { truncateRewoundMessages } from './slash-session-commands'

// /undo, /retry, /steer and /queue run against the session owner's canonical verbs (the Ink TUI's
// behaviour on the same gateway), never as `slash.exec`, which the shared gateway refuses.

// The paginated REST transcript the /undo and /retry target derivation reads (never a bare session.resume).
// `capabilities`: what the serving backend names in its reply (absent on an older one).
const READS = vi.hoisted(() => ['session-history-reads-v1'])
const rest = vi.hoisted(() => ({ capabilities: undefined as string[] | undefined, rows: [] as unknown[] }))

vi.mock('@/hermes', () => ({
  getAllSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getLatestSessionMessages: vi.fn(async () => ({ messages: rest.rows, session_id: 'session' })),
  getOlderSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'session' })),
  getSessionMessages: vi.fn(async () => ({ capabilities: rest.capabilities, messages: rest.rows, session_id: 'session' })),
  LATEST_SESSION_MESSAGES_LIMIT: 120,
  TOOL_OUTPUT_PREVIEW_CHARS: 2048,
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  getSession: vi.fn(),
  PROMPT_SUBMIT_REQUEST_TIMEOUT_MS: 1_800_000,
  setApiRequestProfile: vi.fn(),
  transcribeAudio: vi.fn()
}))

vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  requestGatewayForAgent: vi.fn()
}))

const copy = en.promptNotices.sessionCommands

const SNAPSHOT = {
  revision: 4,
  execution_generation: 2,
  messages: [
    { role: 'user', content: 'first question', row_id: 11 },
    { role: 'assistant', content: 'first answer', row_id: 12 },
    { role: 'user', content: '[CONTEXT COMPACTION] summary', row_id: 13 },
    { role: 'user', content: 'second question', row_id: 14 },
    { role: 'assistant', content: 'second answer', row_id: 15 }
  ]
}

type Responder = (method: string, params?: Record<string, unknown>) => unknown

// A canonical client answers the replay-only rewind probe locally while nothing is retained
// (CanonicalDesktopProtocol.localAnswer); these single-shot peers retain nothing.
function gateway(respond: Responder) {
  return vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'session.rewind' && params?.replay_only) {
      return { status: 'nothing', rewound_count: 0 } as never
    }

    const result = respond(method, params) ?? {}

    // A resume snapshot's rows are served by the REST read; the (omit_messages) resume keeps only
    // the CAS metadata, as the owner does.
    if (method === 'session.resume' && result && typeof result === 'object' && 'messages' in result) {
      const { messages, ...metadata } = result as { messages: unknown[] }
      rest.rows = messages

      return metadata as never
    }

    return result as never
  })
}

async function mount(requestGateway: ReturnType<typeof gateway>, seedMessages?: ChatMessage[]) {
  let handle: HarnessHandle | null = null
  await actRender(
    <Harness
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway}
      seedMessages={seedMessages}
    />
  )

  return handle!
}

// The replay-only probe each /undo and /retry sends first (answered locally while nothing is
// retained) is asserted on its own; these lists hold the requests that name a target.
const callsOf = (requestGateway: ReturnType<typeof gateway>, method: string) =>
  requestGateway.mock.calls
    .filter(([name, params]) => name === method && !(params as { replay_only?: unknown } | undefined)?.replay_only)
    .map(([, params]) => params)

const renderedText = (handle: HarnessHandle) =>
  handle
    .state()
    .messages.flatMap(message => message.parts.map(part => ('text' in part ? String(part.text) : '')))
    .join('\n')

/** The composer a command is typed in, wired through the same give-back callback ChatBar passes. */
function composerWith(typed = '') {
  let draft = typed

  const onAttachmentsUnconsumed = returnSlashFiles(
    createComposerAttachmentScope(),
    () => 'typed-in',
    () => 'typed-in',
    en.desktop,
    { get: () => draft, set: next => void (draft = next) }
  )

  return { options: { onAttachmentsUnconsumed }, text: () => draft }
}

const queuedTexts = () =>
  Object.values($queuedPromptsBySession.get())
    .flat()
    .map(entry => entry.text)

const canonical = () => $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as never)

// The shared owner's typed refusal of a rewind while a turn runs, as the wire delivers it.
const BUSY = new JsonRpcGatewayError('session_busy', { code: 4001, data: { reason: 'session_busy' } })

// The same refusal while another writer holds the compression lock: Stop does not end it.
const COMPRESSING = new JsonRpcGatewayError('session_busy', {
  code: 4001,
  data: { field: 'compression', reason: 'session_busy' }
})

beforeEach(() => {
  rest.rows = []
  rest.capabilities = READS
  clearSingleFlightSessionResumeState()
  window.localStorage.removeItem('hermes.desktop.composerQueue.v1')
  $queuedPromptsBySession.set({})
})

afterEach(() => {
  cleanup()
  $connection.set(null)
  dropSessionState(RUNTIME_SESSION_ID)
  vi.restoreAllMocks()
})

describe('/undo on a canonical session', () => {
  beforeEach(canonical)

  it('rewinds the newest user turn by its durable row id and puts its text in the composer', async () => {
    const requestGateway = gateway(method => {
      if (method === 'session.resume') {
        return SNAPSHOT
      }

      if (method === 'session.rewind') {
        return { rewound_count: 2, target_message: { content: 'second question' } }
      }
    })

    const composer = composerWith()
    const handle = await mount(requestGateway)
    await handle.submitText('/undo', composer.options)

    expect(requestGateway.mock.calls.filter(([name]) => name === 'session.rewind').map(([, params]) => params)).toEqual(
      [
        { session_id: RUNTIME_SESSION_ID, derived_target: true, replay_only: true },
        { session_id: RUNTIME_SESSION_ID, target_message_id: 14, derived_target: true, expected_revision: 4, expected_generation: 2 }
      ]
    )
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    expect(composer.text()).toBe('second question')
    expect(renderedText(handle)).toContain(copy.undidOther('2'))
  })

  it('returns the text to the split pane it was typed in, even when another chat is in the foreground', async () => {
    const requestGateway = gateway(method => {
      if (method === 'session.resume') {
        return SNAPSHOT
      }

      if (method === 'session.rewind') {
        return { rewound_count: 2, target_message: { content: 'second question' } }
      }
    })

    const composer = composerWith()
    const handle = await mount(requestGateway)
    await handle.submitText('/undo', { ...composer.options, sessionId: 'runtime-pane', storedSessionId: 'stored-pane' })

    expect(callsOf(requestGateway, 'session.rewind')).toMatchObject([
      { session_id: 'runtime-pane', target_message_id: 14, derived_target: true }
    ])
    expect(composer.text()).toBe('second question')
  })

  it('/undo N targets the Nth newest user turn, skipping compaction carriers', async () => {
    const requestGateway = gateway(method => {
      if (method === 'session.resume') {
        return SNAPSHOT
      }

      if (method === 'session.rewind') {
        return { rewound_count: 5, target_message: { content: 'first question' } }
      }
    })

    const handle = await mount(requestGateway)
    await handle.submitText('/undo 2')

    expect(callsOf(requestGateway, 'session.rewind')).toEqual([
      { session_id: RUNTIME_SESSION_ID, target_message_id: 11, derived_target: true, expected_revision: 4, expected_generation: 2 }
    ])
  })

  it('says nothing to undo when there are fewer user turns, without a rewind', async () => {
    const requestGateway = gateway(method => (method === 'session.resume' ? SNAPSHOT : undefined))

    const handle = await mount(requestGateway)
    await handle.submitText('/undo 3')

    expect(callsOf(requestGateway, 'session.rewind')).toEqual([])
    expect(renderedText(handle)).toContain(copy.undoNothing)
  })

  it('refuses during a running turn with main’s stop-first guidance, leaving the composer alone', async () => {
    const requestGateway = gateway(method => {
      if (method === 'session.resume') {
        return SNAPSHOT
      }

      if (method === 'session.rewind') {
        throw BUSY
      }
    })

    publishSessionState(RUNTIME_SESSION_ID, { ...createClientSessionState(RUNTIME_SESSION_ID), busy: true })
    const composer = composerWith('half-typed follow-up')
    const handle = await mount(requestGateway)
    await handle.submitText('/undo', composer.options)

    expect(renderedText(handle)).toContain('Stop the current reply first')
    expect(renderedText(handle)).toContain('then run /undo')
    expect(renderedText(handle)).not.toContain('error: session_busy')
    expect(composer.text()).toBe('half-typed follow-up')
    expect(callsOf(requestGateway, 'session.interrupt')).toEqual([])
    expect(callsOf(requestGateway, 'prompt.submit')).toEqual([])
    expect(queuedTexts()).toEqual([])
  })
})

describe('/undo on a remote legacy gateway', () => {
  // No owner route: /undo falls through to command.dispatch, which soft-deletes the rows server-side
  // and answers with a prefill directive that carries no row ids.
  const TRANSCRIPT: ChatMessage[] = [
    { id: 'u1', role: 'user', parts: [textPart('first question')] },
    { id: 'a1', role: 'assistant', parts: [textPart('first answer')] },
    { id: 'u2', role: 'user', parts: [textPart('second question')] },
    { id: 'a2', role: 'assistant', parts: [textPart('second answer')] }
  ]

  const legacyGateway = (message: string, notice: string) =>
    gateway(method => {
      if (method === 'slash.exec') {
        throw new Error('pending-input command')
      }

      if (method === 'command.dispatch') {
        return { type: 'prefill', message, notice }
      }
    })

  it('drops the undone exchange from the transcript and keeps the notice and prefill', async () => {
    const notice = '↶ Undid 1 turn (2 message(s)). Edit and resubmit, or send a new message.'
    const handle = await mount(legacyGateway('second question', notice), TRANSCRIPT)
    await handle.submitText('/undo')

    expect(
      handle
        .state()
        .messages.filter(message => message.role !== 'system')
        .map(message => message.id)
    ).toEqual(['u1', 'a1'])
    expect(renderedText(handle)).toContain(notice)
    expect($composerDraft.get()).toBe('second question')
  })

  it('/undo N drops the N newest exchanges', async () => {
    const handle = await mount(legacyGateway('first question', '↶ Undid 2 turns (4 message(s)).'), TRANSCRIPT)
    await handle.submitText('/undo 2')

    expect(handle.state().messages.filter(message => message.role !== 'system')).toEqual([])
    expect($composerDraft.get()).toBe('first question')
  })

  it('/undo N past the rendered turns clears every exchange on screen', async () => {
    const handle = await mount(legacyGateway('first question', '↶ Undid 2 turns (4 message(s)).'), TRANSCRIPT)
    await handle.submitText('/undo 5')

    expect(handle.state().messages.filter(message => message.role !== 'system')).toEqual([])
  })
})

describe('/retry on a canonical session', () => {
  beforeEach(canonical)

  it('rewinds the newest user turn, then resubmits its text as a new prompt', async () => {
    const requestGateway = gateway(method => {
      if (method === 'session.resume') {
        return SNAPSHOT
      }

      if (method === 'session.rewind') {
        return { rewound_count: 2, target_message: { content: [{ type: 'text', text: 'second question' }] } }
      }
    })

    const handle = await mount(requestGateway)
    await handle.submitText('/retry')

    expect(callsOf(requestGateway, 'session.rewind')).toEqual([
      { session_id: RUNTIME_SESSION_ID, target_message_id: 14, derived_target: true, expected_revision: 4, expected_generation: 2 }
    ])
    expect(callsOf(requestGateway, 'prompt.submit')).toEqual([
      expect.objectContaining({ session_id: RUNTIME_SESSION_ID, text: 'second question' })
    ])
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
  })

  it('refuses a media turn before archiving anything', async () => {
    const requestGateway = gateway(method =>
      method === 'session.resume'
        ? { ...SNAPSHOT, messages: [{ role: 'user', content: [{ type: 'image_url', image_url: 'x' }], row_id: 3 }] }
        : undefined
    )

    const handle = await mount(requestGateway)
    await handle.submitText('/retry')

    expect(callsOf(requestGateway, 'session.rewind')).toEqual([])
    expect(callsOf(requestGateway, 'prompt.submit')).toEqual([])
    expect(renderedText(handle)).toContain(copy.retryUnsupported)
  })

  it('refuses during a running turn with main’s stop-first guidance and resubmits nothing', async () => {
    const requestGateway = gateway(method => {
      if (method === 'session.resume') {
        return SNAPSHOT
      }

      if (method === 'session.rewind') {
        throw BUSY
      }
    })

    publishSessionState(RUNTIME_SESSION_ID, { ...createClientSessionState(RUNTIME_SESSION_ID), busy: true })
    const handle = await mount(requestGateway)
    await handle.submitText('/retry')

    expect(renderedText(handle)).toContain('Stop the current reply first')
    expect(renderedText(handle)).toContain('then run /retry')
    expect(callsOf(requestGateway, 'prompt.submit')).toEqual([])
    expect(callsOf(requestGateway, 'session.interrupt')).toEqual([])
    expect(queuedTexts()).toEqual([])
  })
})

describe('/undo and /retry while a compression holds the session', () => {
  beforeEach(canonical)

  for (const command of ['undo', 'retry'] as const) {
    it(`/${command} says to wait for the compression instead of pressing Stop`, async () => {
      const requestGateway = gateway(method => {
        if (method === 'session.resume') {
          return SNAPSHOT
        }

        if (method === 'session.rewind') {
          throw COMPRESSING
        }
      })

      const handle = await mount(requestGateway)
      await handle.submitText(`/${command}`)

      expect(renderedText(handle)).toContain(`a /compress is running; run /${command} when it finishes`)
      expect(renderedText(handle)).not.toContain('Stop the current reply first')
      expect(callsOf(requestGateway, 'session.interrupt')).toEqual([])
      expect(callsOf(requestGateway, 'prompt.submit')).toEqual([])
    })
  }

  it('keeps the wait text for a busy refusal only, not another refusal naming the same field', async () => {
    const other = new JsonRpcGatewayError('invalid_params', {
      code: 4001,
      data: { field: 'compression', reason: 'invalid_params' }
    })

    const requestGateway = gateway(method => {
      if (method === 'session.resume') {
        return SNAPSHOT
      }

      if (method === 'session.rewind') {
        throw other
      }
    })

    const handle = await mount(requestGateway)
    await handle.submitText('/undo')

    expect(renderedText(handle)).toContain('error: invalid_params')
    expect(renderedText(handle)).not.toContain('a /compress is running')
  })
})

describe('#173070: /undo and /retry never inline the transcript', () => {
  beforeEach(canonical)

  for (const command of ['/undo', '/retry'] as const) {
    it(`${command} primes CAS with a metadata-only resume and reads rows over REST`, async () => {
      const requestGateway = gateway(method => {
        if (method === 'session.resume') {
          return SNAPSHOT
        }

        if (method === 'session.rewind') {
          return { rewound_count: 2, target_message: { content: 'second question' } }
        }
      })

      const handle = await mount(requestGateway)
      await handle.submitText(command)

      const resumes = callsOf(requestGateway, 'session.resume')
      expect(resumes).toEqual([{ session_id: RUNTIME_SESSION_ID, omit_messages: true }])
      expect(resumes.every(params => (params as { omit_messages?: unknown }).omit_messages === true)).toBe(true)
      expect(callsOf(requestGateway, 'session.rewind')).toEqual([
        { session_id: RUNTIME_SESSION_ID, target_message_id: 14, derived_target: true, expected_revision: 4, expected_generation: 2 }
      ])
      expect(vi.mocked(getSessionMessages)).toHaveBeenCalledWith(
        'rt-abc123',
        undefined,
        expect.objectContaining({ includeCompacted: false, order: 'latest' })
      )
    })
  }

  it('reads REST rows that carry the durable id as `id` and skips compaction-archived rows', async () => {
    const requestGateway = gateway(method => {
      if (method === 'session.resume') {
        return { revision: 4, execution_generation: 2 }
      }

      if (method === 'session.rewind') {
        return { rewound_count: 1, target_message: { content: 'live question' } }
      }
    })

    rest.rows = [
      { role: 'user', content: 'old question', id: 5, compacted: 1, active: 0 },
      { role: 'user', content: 'live question', id: 9, compacted: 0, active: 1 }
    ]

    const handle = await mount(requestGateway)
    await handle.submitText('/undo')

    expect(callsOf(requestGateway, 'session.rewind')).toEqual([
      { session_id: RUNTIME_SESSION_ID, target_message_id: 9, derived_target: true, expected_revision: 4, expected_generation: 2 }
    ])
  })

  it('pages back through older REST pages until the Nth selectable user turn is found', async () => {
    const requestGateway = gateway(method => {
      if (method === 'session.resume') {
        return { revision: 4, execution_generation: 2 }
      }

      if (method === 'session.rewind') {
        return { rewound_count: 3, target_message: { content: 'first question' } }
      }
    })

    // The newest page: a user turn plus a hidden role=user notice (not a turn).
    vi.mocked(getSessionMessages).mockResolvedValueOnce({
      capabilities: READS,
      messages: [
        { role: 'user', content: 'second question', id: 14, session_id: 's' },
        { role: 'user', content: '[System: notice]', id: 15, display_kind: 'hidden', session_id: 's' }
      ],
      pagination: { has_more: true, limit: 2, next_cursor: 'older', offset: 0, order: 'latest', returned: 2 },
      session_id: 'session'
    } as never)
    vi.mocked(getSessionMessages).mockResolvedValueOnce({
      capabilities: READS,
      messages: [{ role: 'user', content: 'first question', id: 11, session_id: 's' }],
      pagination: { has_more: false, limit: 2, offset: 2, order: 'latest', returned: 1 },
      session_id: 'session'
    } as never)

    const handle = await mount(requestGateway)
    await handle.submitText('/undo 2')

    expect(vi.mocked(getSessionMessages).mock.calls.at(-1)?.[2]).toMatchObject({ beforeCursor: 'older', includeCompacted: false })
    expect(callsOf(requestGateway, 'session.rewind')).toEqual([
      { session_id: RUNTIME_SESSION_ID, target_message_id: 11, derived_target: true, expected_revision: 4, expected_generation: 2 }
    ])
  })

  it('treats rows of a rotated ancestor segment as archived, and says so when the page budget runs out', async () => {
    const requestGateway = gateway(method => (method === 'session.resume' ? { revision: 4, execution_generation: 2 } : undefined))

    rest.rows = [
      { role: 'user', content: 'OLD_Q', id: 1, session_id: 'parent', active: 1, compacted: 0 },
      { role: 'user', content: 'TAIL_Q', id: 6, session_id: 'child', active: 1, compacted: 0 }
    ]

    const handle = await mount(requestGateway)
    await handle.submitText('/undo 2')

    expect(callsOf(requestGateway, 'session.rewind')).toEqual([])
    expect(renderedText(handle)).toContain(copy.undoNothing)

    vi.mocked(getSessionMessages).mockImplementation(
      async () =>
        ({
          capabilities: READS,
          messages: [{ role: 'tool', content: 'x', id: 1, session_id: 's' }],
          pagination: { has_more: true, limit: 1, next_cursor: 'c', offset: 0, order: 'latest', returned: 1 },
          session_id: 'session'
        }) as never
    )

    await handle.submitText('/undo')
    expect(renderedText(handle)).toContain('Searched the most recent stored history')
    vi.mocked(getSessionMessages).mockImplementation(
      (async () => ({ capabilities: rest.capabilities, messages: rest.rows, session_id: 'session' })) as never
    )
  })

  it('/undo derives a live model_only merged row the display view would hide', async () => {
    const requestGateway = gateway(method => {
      if (method === 'session.resume') {
        return { revision: 4, execution_generation: 2 }
      }

      if (method === 'session.rewind') {
        return { rewound_count: 3, target_message: { content: 'Q1\n\nQ2' } }
      }
    })

    rest.rows = [
      { role: 'user', content: 'Q1\n\nQ2', id: 14, session_id: 'micro', active: 1, compacted: 0, display_metadata: { model_only: true } },
      { role: 'assistant', content: '[CONTEXT COMPACTION]\nsummary', id: 15, session_id: 'micro', active: 1, compacted: 0 },
      { role: 'user', content: 'Q3', id: 16, session_id: 'micro', active: 1, compacted: 0 }
    ]

    const handle = await mount(requestGateway)
    await handle.submitText('/undo 2')

    expect(callsOf(requestGateway, 'session.rewind')).toMatchObject([{ target_message_id: 14 }])
  })

  it('on an older backend, /undo and /retry target the prompt the owner still holds, not the one before it', async () => {
    // An older backend's REST view leaves out the live merged prompt (row 24) of a rotated chat.
    const OLD_REST = [
      { role: 'user', content: 'prompt 4', id: 20, session_id: 'child', active: 1, compacted: 0 },
      { role: 'assistant', content: 'merged reply', id: 25, session_id: 'child', active: 1, compacted: 0 }
    ]

    const owned = [
      { role: 'user', content: 'prompt 4', row_id: 20 },
      { role: 'assistant', content: 'answer 4', row_id: 23 },
      { role: 'user', content: 'Q1\n\nQ2', row_id: 24 },
      { role: 'assistant', content: 'merged reply', row_id: 25 }
    ]

    const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
      if (method === 'session.resume') {
        return { execution_generation: 2, messages: params?.omit_messages ? [] : owned, revision: 4 } as never
      }

      if (method === 'session.rewind') {
        return (params?.replay_only
          ? { status: 'nothing', rewound_count: 0 }
          : { rewound_count: 2, target_message: { content: 'Q1\n\nQ2' } }) as never
      }

      return {} as never
    })

    rest.capabilities = undefined
    rest.rows = OLD_REST
    const handle = await mount(requestGateway)
    await handle.submitText('/undo')
    await handle.submitText('/retry')

    expect(callsOf(requestGateway, 'session.rewind')).toMatchObject([
      { target_message_id: 24 },
      { target_message_id: 24 }
    ])
    expect(callsOf(requestGateway, 'prompt.submit')).toMatchObject([{ text: 'Q1\n\nQ2' }])
  })

  it('keeps the CAS revision/generation from the omit_messages resume for the rewind mutation', async () => {
    const protocol = new CanonicalDesktopProtocol()
    const seen: Record<string, unknown>[] = []

    const requestGateway = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
      if (method !== 'session.resume' && method !== 'session.rewind') {
        return {} as never
      }

      const local = protocol.localAnswer(method, params)

      if (local) {
        return local as never
      }

      const prepared = protocol.prepare(method, params)
      seen.push(prepared)
      const wire = protocol.wire(method, prepared)

      const value =
        wire === 'session.resume'
          ? { session_id: RUNTIME_SESSION_ID, revision: 7, execution_generation: 3 }
          : { session_id: RUNTIME_SESSION_ID, revision: 8, rewound_count: 1, target_message: { id: 14, content: 'q' } }

      return protocol.result(method, prepared, value) as never
    })

    rest.rows = SNAPSHOT.messages
    const handle = await mount(requestGateway as never)
    await handle.submitText('/undo')

    expect(seen[0]).toMatchObject({ omit_messages: true })
    expect(seen.find(call => call.operation === 'rewind')).toMatchObject({
      expected_revision: 7,
      expected_generation: 3,
      payload: { target_message_id: 14 }
    })
  })

  it('a WS session.info landing during the REST read does not advance the derived rewind fence', async () => {
    const protocol = new CanonicalDesktopProtocol()
    const seen: Record<string, unknown>[] = []

    const requestGateway = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
      if (method !== 'session.resume' && method !== 'session.rewind') {
        return {} as never
      }

      const local = protocol.localAnswer(method, params)

      if (local) {
        return local as never
      }

      const prepared = protocol.prepare(method, params)
      seen.push(prepared)
      const wire = protocol.wire(method, prepared)

      const value =
        wire === 'session.resume'
          ? { session_id: RUNTIME_SESSION_ID, revision: 7, execution_generation: 3 }
          : { session_id: RUNTIME_SESSION_ID, revision: 9, rewound_count: 1, target_message: { id: 14, content: 'q' } }

      return protocol.result(method, prepared, value) as never
    })

    vi.mocked(getSessionMessages).mockImplementationOnce((async () => {
      protocol.event({ type: 'session.info', session_id: RUNTIME_SESSION_ID, payload: { revision: 8, execution_generation: 4 } } as never)

      return { capabilities: READS, messages: SNAPSHOT.messages, session_id: 'session' }
    }) as never)

    const handle = await mount(requestGateway as never)
    await handle.submitText('/undo')

    expect(seen.find(call => call.operation === 'rewind')).toMatchObject({ expected_revision: 7, expected_generation: 3 })
  })
})

// The real CanonicalDesktopProtocol in front of a revision-fenced owner that answers an exact retry with
// its original receipt (the authority's durable receipt by request_id). The first rewind commits and its
// reply is lost; the user repeats the command.
const THREE_EXCHANGES: { content: unknown; role: string }[] = [
  { role: 'user', content: 'first question' },
  { role: 'assistant', content: 'first answer' },
  { role: 'user', content: 'second question' },
  { role: 'assistant', content: 'second answer' },
  { role: 'user', content: 'third question' },
  { role: 'assistant', content: 'third answer' }
]

function lostRewindReply(transcript = THREE_EXCHANGES) {
  const protocol = new CanonicalDesktopProtocol()
  const rows = transcript.map((row, index) => ({ ...row, row_id: 11 + index, active: true }))

  const receipts = new Map<unknown, Record<string, unknown>>()
  let revision = 4
  let loseReply = true

  const owner = (wire: string, params: Record<string, unknown>) => {
    if (wire === 'session.resume') {
      rest.rows = rows.filter(row => row.active).map(({ active: _active, ...row }) => row)

      return { session_id: RUNTIME_SESSION_ID, revision, execution_generation: 2 }
    }

    const replay = receipts.get(params.request_id)

    if (replay) {
      return replay
    }

    if (params.expected_revision !== revision) {
      throw Object.assign(new Error('revision_conflict'), { data: { reason: 'revision_conflict', revision } })
    }

    const target = (params.payload as { target_message_id: number }).target_message_id
    const rewound = rows.filter(row => row.active && row.row_id >= target)
    rewound.forEach(row => (row.active = false))
    revision += 1

    const receipt = {
      session_id: RUNTIME_SESSION_ID,
      revision,
      rewound_count: rewound.length,
      target_message: { id: target, content: rewound[0].content }
    }

    receipts.set(params.request_id, receipt)

    if (loseReply) {
      loseReply = false

      throw new Error('Hermes gateway connection lost')
    }

    return receipt
  }

  const requestGateway = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
    if (method !== 'session.resume' && method !== 'session.rewind') {
      return {} as never
    }

    const local = protocol.localAnswer(method, params)

    if (local) {
      return local as never
    }

    const prepared = protocol.prepare(method, params)

    try {
      return protocol.result(method, prepared, owner(protocol.wire(method, prepared), prepared)) as never
    } catch (error) {
      protocol.failure(prepared, error)

      throw error
    }
  })

  return { requestGateway, active: () => rows.filter(row => row.active).map(row => row.content) }
}

/** Rendered bubbles bound to the owner's durable rows (a hydrated or refreshed transcript). */
const boundMessages = (texts: string[]) =>
  texts.map((text, index) => ({
    id: `m${index}`,
    parts: [textPart(text)],
    role: index % 2 ? ('assistant' as const) : ('user' as const),
    rowId: 11 + index,
    timestamp: index
  }))

async function mountWith(requestGateway: ReturnType<typeof gateway>, seedMessages: unknown[]) {
  let handle: HarnessHandle | null = null
  await actRender(
    <Harness
      onReady={h => (handle = h)}
      refreshSessions={async () => undefined}
      requestGateway={requestGateway}
      seedMessages={seedMessages}
    />
  )

  return handle!
}

describe('a repeat after a lost rewind reply on a canonical session', () => {
  beforeEach(canonical)

  it('/undo removes only the newest exchange and restores its text', async () => {
    const owner = lostRewindReply()
    let handle: HarnessHandle | null = null

    const seedMessages = [
      'first question',
      'first answer',
      'second question',
      'second answer',
      'third question',
      'third answer'
    ].map((text, index) => ({
      id: `m${index}`,
      parts: [textPart(text)],
      role: index % 2 ? ('assistant' as const) : ('user' as const),
      rowId: 11 + index,
      timestamp: index
    }))

    await actRender(
      <Harness
        onReady={h => (handle = h)}
        refreshSessions={async () => undefined}
        requestGateway={owner.requestGateway}
        seedMessages={seedMessages}
      />
    )

    const composer = composerWith()
    await handle!.submitText('/undo', composer.options)
    expect(renderedText(handle!)).toContain('Hermes gateway connection lost')
    expect(composer.text()).toBe('')

    await handle!.submitText('/undo', composer.options)

    expect(owner.active()).toEqual(['first question', 'first answer', 'second question', 'second answer'])
    expect(composer.text()).toBe('third question')
    expect(renderedText(handle!)).toContain(copy.undidOther('2'))
    // The view drops the rewound rows the owner named, not the turn this repeat's snapshot pointed at.
    expect(renderedText(handle!)).toContain('second answer')
    expect(renderedText(handle!)).not.toContain('third question')
  })

  it('/retry resends the newest question, not the one before it', async () => {
    const owner = lostRewindReply()
    const handle = await mount(owner.requestGateway)

    await handle.submitText('/retry')
    await handle.submitText('/retry')

    expect(owner.active()).toEqual(['first question', 'first answer', 'second question', 'second answer'])
    expect(callsOf(owner.requestGateway, 'prompt.submit')).toEqual([
      expect.objectContaining({ session_id: RUNTIME_SESSION_ID, text: 'third question' })
    ])
  })

  // The repeat re-presents the retained rewind before deriving (or checking) a target of its own:
  // the rewound transcript may hold no turn the command would accept.
  it('/retry that removed the only user turn resends it', async () => {
    const owner = lostRewindReply(THREE_EXCHANGES.slice(0, 2))
    const handle = await mount(owner.requestGateway)

    await handle.submitText('/retry')
    await handle.submitText('/retry')

    expect(renderedText(handle)).not.toContain(copy.retryNothing)
    expect(callsOf(owner.requestGateway, 'prompt.submit')).toEqual([
      expect.objectContaining({ session_id: RUNTIME_SESSION_ID, text: 'first question' })
    ])
  })

  it('/undo N restores the removed question when fewer than N turns remain', async () => {
    const owner = lostRewindReply()
    const handle = await mount(owner.requestGateway)

    const composer = composerWith()
    await handle.submitText('/undo 2', composer.options)
    await handle.submitText('/undo 2', composer.options)

    expect(owner.active()).toEqual(['first question', 'first answer'])
    expect(composer.text()).toBe('second question')
    expect(renderedText(handle)).toContain(copy.undidOther('4'))
  })

  it('a text-only /retry is not blocked by an older media turn', async () => {
    const media = [{ type: 'image_url', image_url: 'x' }]
    const owner = lostRewindReply([{ role: 'user', content: media }, ...THREE_EXCHANGES.slice(1, 4)])
    const handle = await mount(owner.requestGateway)

    await handle.submitText('/retry')
    await handle.submitText('/retry')

    expect(renderedText(handle)).not.toContain(copy.retryUnsupported)
    expect(callsOf(owner.requestGateway, 'prompt.submit')).toEqual([
      expect.objectContaining({ session_id: RUNTIME_SESSION_ID, text: 'second question' })
    ])
  })

  it('a replayed /undo 2 cuts both turns from a view without row ids', async () => {
    const owner = lostRewindReply()

    const unbound = THREE_EXCHANGES.map((row, index) => ({
      id: `u${index}`,
      parts: [textPart(String(row.content))],
      role: row.role as 'assistant' | 'user',
      timestamp: index
    }))

    const handle = await mountWith(owner.requestGateway, unbound)

    await handle.submitText('/undo 2')
    await handle.submitText('/undo')

    expect(owner.active()).toEqual(['first question', 'first answer'])
    expect(renderedText(handle)).toContain('first answer')
    expect(renderedText(handle)).not.toContain('second question')
    expect(renderedText(handle)).not.toContain('third question')
  })

  it('a view refreshed after the reconnect keeps every exchange the owner still holds', async () => {
    const owner = lostRewindReply()

    // The reconnect refresh already shows the owner's rewound transcript (the third exchange gone).
    const handle = await mountWith(
      owner.requestGateway,
      boundMessages(['first question', 'first answer', 'second question', 'second answer'])
    )

    await handle.submitText('/undo')
    await handle.submitText('/undo')

    expect(owner.active()).toEqual(['first question', 'first answer', 'second question', 'second answer'])
    expect(renderedText(handle)).toContain('second question')
    expect(renderedText(handle)).toContain('second answer')
  })
})

describe('truncateRewoundMessages', () => {
  const live = (text: string, role: 'assistant' | 'user') => ({ id: text, parts: [textPart(text)], role, timestamp: 9 })

  it('cuts unbound live bubbles after the bound history by position', () => {
    const messages = [
      ...boundMessages(['first question', 'first answer']),
      live('new question', 'user'),
      live('new answer', 'assistant')
    ]

    expect(truncateRewoundMessages(messages as never, 13, 1).map(message => message.id)).toEqual(['m0', 'm1'])
  })
})

describe('/steer', () => {
  it('steers the running turn through session.steer', async () => {
    publishSessionState(RUNTIME_SESSION_ID, { ...createClientSessionState(RUNTIME_SESSION_ID), busy: true })
    const requestGateway = gateway(method => (method === 'session.steer' ? { status: 'queued' } : undefined))

    const handle = await mount(requestGateway)
    await handle.submitText('/s check the tests too')

    expect(callsOf(requestGateway, 'session.steer')).toEqual([
      { session_id: RUNTIME_SESSION_ID, text: 'check the tests too' }
    ])
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
    expect(queuedTexts()).toEqual([])
    expect(renderedText(handle)).toContain(copy.steerQueued('check the tests too'))
  })

  it('seals the live reply at the steer notice, keeping its running tool live', async () => {
    const requestGateway = gateway(method => (method === 'session.steer' ? { status: 'queued' } : undefined))
    const tool = { type: 'tool-call', toolCallId: 't1', toolName: 'terminal', args: {}, argsText: '{}', timestamp: 2 }
    const live = { id: 'stream-1', role: 'assistant', pending: true, parts: [{ type: 'text', text: 'before', timestamp: 1 }, tool] }
    let handle: HarnessHandle | null = null
    await actRender(
      <Harness
        onReady={h => (handle = h)}
        refreshSessions={async () => undefined}
        requestGateway={requestGateway}
        seedMessages={[live]}
        seedStreamId="stream-1"
      />
    )
    publishSessionState(RUNTIME_SESSION_ID, { ...handle!.state(), busy: true })

    await handle!.submitText('/steer use the other file')

    // The next delta (the model's answer to the steer) seeds a bubble BELOW the notice.
    const { messages, streamId } = handle!.state()
    expect(streamId).toBeNull()
    expect(messages.map(message => message.id).indexOf('stream-1')).toBe(0)
    expect(renderedText(handle!)).toContain(copy.steerQueued('use the other file'))
    expect(messages[0]).toMatchObject({ pending: true, parts: [expect.anything(), tool] })
  })

  it('queues the text as the next turn when the steer is not accepted', async () => {
    publishSessionState(RUNTIME_SESSION_ID, { ...createClientSessionState(RUNTIME_SESSION_ID), busy: true })
    const requestGateway = gateway(method => (method === 'session.steer' ? { status: 'rejected' } : undefined))

    const handle = await mount(requestGateway)
    await handle.submitText('/steer late words')

    expect(queuedTexts()).toEqual(['late words'])
    expect(renderedText(handle)).toContain(copy.steerRejected)
  })

  it('queues the text without a steer when no turn is running', async () => {
    const requestGateway = gateway(() => undefined)

    const handle = await mount(requestGateway)
    await handle.submitText('/steer next thing')

    expect(callsOf(requestGateway, 'session.steer')).toEqual([])
    expect(queuedTexts()).toEqual(['next thing'])
    expect(renderedText(handle)).toContain(copy.steerNoActiveTurn('next thing'))
  })
})

describe('/queue', () => {
  it('enqueues the text on the composer queue and counts it with a bare /queue', async () => {
    const requestGateway = gateway(() => undefined)

    const handle = await mount(requestGateway)
    await handle.submitText('/q do this after')

    expect(queuedTexts()).toEqual(['do this after'])
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])

    await handle.submitText('/queue')

    expect(renderedText(handle)).toContain(copy.queued('do this after'))
    expect(renderedText(handle)).toContain(copy.countOne('1'))
  })

  it('admits the text into the owner FIFO on a canonical session', async () => {
    canonical()
    const requestGateway = gateway(() => undefined)

    const handle = await mount(requestGateway)
    await handle.submitText('/queue owner fifo')

    expect(callsOf(requestGateway, 'prompt.submit')).toEqual([
      expect.objectContaining({ queued: true, session_id: RUNTIME_SESSION_ID, text: 'owner fifo' })
    ])
    expect(callsOf(requestGateway, 'slash.exec')).toEqual([])
  })
})
