// @vitest-environment jsdom
import { JsonRpcGatewayError } from '@hermes/shared'
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { rememberDesktopCommandsCatalog } from '@/lib/desktop-slash-commands'
import type { ComposerAttachment } from '@/store/composer'
import * as notifications from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $sessions } from '@/store/session'
import { $sessionStates } from '@/store/session-states'

import * as queueIfBusy from './queue-if-busy'
import { type SlashCommandOptions, useSlashCommand } from './slash'
import type { GatewayRequest } from './utils'

const prepareCalls = vi.hoisted(() => [] as unknown[][])

// /undo and /retry read the owner's rows over the paginated REST transcript, not a bare session.resume.
const rest = vi.hoisted(() => ({ rows: [] as unknown[] }))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn(async () => ({ messages: rest.rows, session_id: 'session' })),
  getSessionMessages: vi.fn(async () => ({
    capabilities: ['session-history-reads-v1'],
    messages: rest.rows,
    session_id: 'session'
  }))
}))

vi.mock('./slash-message', () => ({
  createSlashMessage:
    (attachments: { path?: string }[] | undefined, sync: unknown) =>
    async (text: string, sessionId: string, storedSessionId: null | string) => {
      prepareCalls.push([text, sessionId, storedSessionId, attachments, sync])

      return {
        session_id: sessionId,
        text,
        ...(attachments?.length ? { attachments: attachments.map(a => ({ mime: 'image/png', path: a.path! })) } : {})
      }
    }
}))

const IMAGE = { id: 'img-1', kind: 'image', label: 'shot.png', path: '/tmp/shot.png' } as ComposerAttachment

type Responder = (method: string, params: Record<string, unknown>) => unknown

function harness(
  respond: Responder,
  deps: {
    create?: (...args: never[]) => Promise<null | string>
    runtimeId?: null | string
    submit?: (text: string, options?: unknown) => Promise<boolean>
  } = {}
) {
  const calls: [string, Record<string, unknown>][] = []

  const requestGateway = vi.fn(async (method: string, params: Record<string, unknown> = {}) => {
    calls.push([method, params])

    if (method === 'shared_metrics.slash_command') {
      return {}
    }

    const value = respond(method, params)

    if (value instanceof Error) {
      throw value
    }

    return value
  }) as unknown as GatewayRequest

  const submitPromptText = vi.fn(deps.submit ?? (async () => true))
  const syncAttachmentsForSubmit = vi.fn()

  const { result } = renderHook(() =>
    useSlashCommand({
      activeSessionIdRef: { current: deps.runtimeId === undefined ? 'runtime-a' : deps.runtimeId },
      selectedStoredSessionIdRef: { current: deps.runtimeId === null ? null : 'stored-a' },
      busyRef: { current: false },
      copy: en.desktop,
      createBackendSessionForSend: (deps.create ?? (async () => null)) as never,
      getRoutedStoredSessionId: () => (deps.runtimeId === null ? null : 'stored-a'),
      getRuntimeIdForStoredSession: () => (deps.runtimeId === null ? null : 'runtime-a'),
      requestGateway,
      updateSessionState: vi.fn((_sid, updater) => updater(createClientSessionState())),
      submitPromptText,
      syncAttachmentsForSubmit: syncAttachmentsForSubmit as never,
      appendSessionTextMessage: vi.fn(),
      branchCurrentSession: async () => true,
      handleSkinCommand: () => '',
      handoffSession: async () => ({ ok: true }),
      openMemoryGraph: vi.fn(),
      openPickedSession: vi.fn(),
      refreshSessions: async () => undefined,
      startFreshSessionDraft: vi.fn()
    })
  )

  const run = async (command: string, options: SlashCommandOptions = {}) => {
    let value = false

    await act(async () => {
      value = await result.current(command, options)
    })

    return value
  }

  return { calls, run, submitPromptText, syncAttachmentsForSubmit }
}

const missingMethod = (method: string) => Object.assign(new Error(`method not found: ${method}`), { code: -32601 })

beforeEach(() => {
  prepareCalls.length = 0
  $sessions.set([])
  $connection.set(null)
  $activeGatewayProfile.set('default')
  $sessionStates.set({ 'runtime-a': { ...createClientSessionState(), storedSessionId: 'stored-a' } })
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $sessionStates.set({})
})

it.each([
  ['/moa compare these', { type: 'send', message: 'compare these' }],
  ['/goal ship it', { type: 'send', message: 'ship it', notice: '⊙ Goal set: ship it' }],
  ['/work fix the leak', { type: 'skill', message: 'SKILL BODY', name: 'work', display: '/work fix the leak' }],
  ['/my-plugin go', { type: 'plugin', message: 'plugin kickoff' }]
])('%s rides its attachments into the kickoff submit', async (command, dispatch) => {
  const unconsumed = vi.fn()
  const h = harness(method => (method === 'slash.exec' ? dispatch : undefined))

  expect(await h.run(command, { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })).toBe(true)

  if (dispatch.type === 'plugin') {
    // A plugin's exec-style output is not a kickoff: nothing sent, the attachment comes back.
    expect(h.submitPromptText).not.toHaveBeenCalled()
    expect(unconsumed).toHaveBeenCalledWith([IMAGE], { prefill: false })

    return
  }

  expect(h.submitPromptText).toHaveBeenCalledTimes(1)
  expect(h.submitPromptText.mock.calls[0][1]).toMatchObject({ attachments: [IMAGE], sessionId: 'runtime-a' })
  expect(unconsumed).not.toHaveBeenCalled()
})

it('reaches the kickoff through the command.dispatch fallback with attachments', async () => {
  const unconsumed = vi.fn()

  const h = harness(method => {
    if (method === 'slash.exec') {
      return new Error('worker crashed')
    }

    return { type: 'skill', message: 'BODY', name: 'work' }
  })

  expect(await h.run('/work go', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })).toBe(true)
  expect(h.submitPromptText.mock.calls[0][1]).toMatchObject({ attachments: [IMAGE] })
  expect(unconsumed).not.toHaveBeenCalled()
})

it('never lets an attachment-free kickoff read the composer chips', async () => {
  const h = harness(() => ({ type: 'send', message: 'go' }))

  await h.run('/goal go')

  expect(h.submitPromptText.mock.calls[0][1]).toMatchObject({ attachments: [] })
})

it('returns only the attachments (not the command) after an output-only exec', async () => {
  const unconsumed = vi.fn()
  const h = harness(method => (method === 'slash.exec' ? { output: '⊙ Loop running' } : undefined))

  expect(await h.run('/loop status', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })).toBe(true)
  expect(h.submitPromptText).not.toHaveBeenCalled()
  expect(unconsumed).toHaveBeenCalledTimes(1)
  expect(unconsumed).toHaveBeenCalledWith([IMAGE], { prefill: false })
  expect(h.calls.filter(([method]) => method === 'slash.exec')).toHaveLength(1)
})

it('hands a prefill directive its message and the attachments back silently', async () => {
  const unconsumed = vi.fn()
  const notify = vi.spyOn(notifications, 'notify')
  const h = harness(() => ({ type: 'prefill', message: 'the backed-up message' }))

  expect(await h.run('/undo', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })).toBe(true)
  expect(unconsumed).toHaveBeenCalledWith([IMAGE], { prefill: true, text: 'the backed-up message' })
  expect(notify).not.toHaveBeenCalledWith(expect.objectContaining({ kind: 'warning' }))
})

// `/ text` parses to an empty command name on every surface (CLI parity). The composer was already
// cleared on submit and slash input never enters the Up-arrow history, so the payload must come back.
it('hands a degenerate slash payload back instead of losing it', async () => {
  const unconsumed = vi.fn()
  const h = harness(() => undefined)

  await h.run('/ pasted context that must not vanish', { onAttachmentsUnconsumed: unconsumed })

  expect(unconsumed).toHaveBeenCalledWith([], { prefill: true, text: '/ pasted context that must not vanish' })
  expect(h.calls.filter(([method]) => method === 'slash.exec')).toEqual([])
})

it('follows an alias with the same attachments', async () => {
  const h = harness((method, params) => {
    if (method !== 'slash.exec') {
      return undefined
    }

    return String(params.command).startsWith('mo ') ? { type: 'alias', target: 'moa' } : { type: 'send', message: 'x' }
  })

  const unconsumed = vi.fn()
  await h.run('/mo x', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })

  expect(h.submitPromptText.mock.calls[0][1]).toMatchObject({ attachments: [IMAGE] })
  expect(unconsumed).not.toHaveBeenCalled()
})

it('leaves a rejected kickoff to the caller restore: false, no callback', async () => {
  const unconsumed = vi.fn()
  const h = harness(() => ({ type: 'send', message: 'go' }), { submit: async () => false })

  expect(await h.run('/moa go', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })).toBe(false)
  expect(unconsumed).not.toHaveBeenCalled()
})

it('parks a busy kickoff with its attachments and counts them consumed', async () => {
  const unconsumed = vi.fn()
  const queue = vi.spyOn(queueIfBusy, 'queueKickoffIfSessionBusy').mockReturnValue('queued')
  const h = harness(() => ({ type: 'send', message: 'go' }))

  expect(await h.run('/goal go', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })).toBe(true)
  expect(queue.mock.calls[0][0]).toMatchObject({ attachments: [IMAGE], text: 'go' })
  expect(h.submitPromptText).not.toHaveBeenCalled()
  expect(unconsumed).not.toHaveBeenCalled()
})

it('returns the attachments when a busy session could not queue the kickoff', async () => {
  const unconsumed = vi.fn()
  vi.spyOn(queueIfBusy, 'queueKickoffIfSessionBusy').mockReturnValue('busy')
  const h = harness(() => ({ type: 'send', message: 'go' }))

  await h.run('/goal go', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })

  expect(unconsumed).toHaveBeenCalledWith([IMAGE], { prefill: false })
})

it('submits a tile kickoff through submitSlashPrompt without leaking slash-only seams', async () => {
  const tileSubmit = vi.fn(async () => true)
  const tileSync = vi.fn()
  const h = harness(() => ({ type: 'send', message: 'go' }))

  await h.run('/moa go', {
    attachments: [IMAGE],
    onAttachmentsUnconsumed: vi.fn(),
    submitSlashPrompt: tileSubmit,
    syncSlashAttachments: tileSync as never
  })

  expect(h.submitPromptText).not.toHaveBeenCalled()
  expect(tileSubmit).toHaveBeenCalledTimes(1)

  const forwarded = (tileSubmit.mock.calls[0] as unknown[])[1] as Record<string, unknown>

  expect(forwarded.attachments).toEqual([IMAGE])
  expect(forwarded).not.toHaveProperty('submitSlashPrompt')
  expect(forwarded).not.toHaveProperty('syncSlashAttachments')
  expect(forwarded).not.toHaveProperty('onAttachmentsUnconsumed')
})

it.each([
  ['/btw what is this?', 'prompt.btw', 'what is this?'],
  ['/background summarize this', 'prompt.background', 'summarize this']
])('%s stages its attachments into the side RPC and consumes them on success', async (command, rpc, text) => {
  const unconsumed = vi.fn()
  const tileSync = vi.fn()
  const h = harness(method => (method === rpc ? { task_id: 't1' } : undefined))

  await h.run(command, {
    attachments: [IMAGE],
    onAttachmentsUnconsumed: unconsumed,
    syncSlashAttachments: tileSync as never
  })

  expect(prepareCalls[0]).toEqual([text, 'runtime-a', 'stored-a', [IMAGE], tileSync])
  expect(h.calls.find(([method]) => method === rpc)?.[1]).toEqual({
    attachments: [{ mime: 'image/png', path: '/tmp/shot.png' }],
    session_id: 'runtime-a',
    text
  })
  expect(unconsumed).not.toHaveBeenCalled()
})

it.each(['/btw q', '/background q'])('%s with attachments never falls back to the text-only worker', async command => {
  const unconsumed = vi.fn()
  const h = harness(method => (method.startsWith('prompt.') ? missingMethod(method) : { output: 'ran' }))

  await h.run(command, { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })

  expect(h.calls.some(([method]) => method === 'slash.exec')).toBe(false)
  expect(unconsumed).toHaveBeenCalledWith([IMAGE], { prefill: false })
})

it('keeps the worker fallback for an attachment-free /btw on an older gateway', async () => {
  const h = harness(method => (method === 'prompt.btw' ? missingMethod(method) : { output: 'answer' }))

  await h.run('/btw q')

  expect(h.calls.some(([method]) => method === 'slash.exec')).toBe(true)
})

it('returns attachments when a side RPC fails', async () => {
  const unconsumed = vi.fn()
  const h = harness(() => new Error('boom'))

  await h.run('/btw q', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })

  expect(unconsumed).toHaveBeenCalledWith([IMAGE], { prefill: false })
})

it('warns instead of touching any composer when no restore callback was given', async () => {
  const notify = vi.spyOn(notifications, 'notify')
  const h = harness(() => ({ output: 'status' }))

  await h.run('/loop status', { attachments: [IMAGE] })

  expect(notify).toHaveBeenCalledWith(
    expect.objectContaining({ kind: 'warning', title: en.desktop.slashCommandIgnoredTitle })
  )
})

it('hands a fresh draft its new scope before restoring when the command mints the chat', async () => {
  const assigned = vi.fn()
  const unconsumed = vi.fn()

  const create = vi.fn(async (_preview: unknown, overrides?: { onComposerScopeAssigned?: (scope: string) => void }) => {
    overrides?.onComposerScopeAssigned?.('stored-new')
    $sessionStates.set({ 'runtime-new': { ...createClientSessionState(), storedSessionId: 'stored-new' } })

    return 'runtime-new'
  })

  const h = harness(() => ({ output: 'loop status' }), { create, runtimeId: null })

  await h.run('/loop status', {
    attachments: [IMAGE],
    onAttachmentsUnconsumed: unconsumed,
    onComposerScopeAssigned: assigned
  })

  expect(create).toHaveBeenCalledTimes(1)
  expect(assigned).toHaveBeenCalledWith('stored-new')
  expect(assigned.mock.invocationCallOrder[0]).toBeLessThan(unconsumed.mock.invocationCallOrder[0])
})

describe('attached session commands on a canonical session', () => {
  const SNAPSHOT = {
    messages: [
      { role: 'user', content: 'first question', row_id: 11 },
      { role: 'assistant', content: 'first answer', row_id: 12 },
      { role: 'user', content: 'second question', row_id: 14 },
      { role: 'assistant', content: 'second answer', row_id: 15 }
    ]
  }

  const owner =
    (extra: Responder = () => undefined): Responder =>
    (method, params) => {
      if (method === 'session.rewind' && params.replay_only) {
        return { status: 'nothing', rewound_count: 0 }
      }

      if (method === 'session.resume') {
        rest.rows = SNAPSHOT.messages

        return {}
      }

      return extra(method, params)
    }

  const rewinds = (h: ReturnType<typeof harness>) =>
    h.calls.filter(([method, params]) => method === 'session.rewind' && !params.replay_only)

  beforeEach(() => {
    $connection.set({ mode: 'local', wsUrl: 'ws://localhost/api/ws?native_dial=unminted' } as never)
  })

  // The canonical owner has no atomic rewind+admit: a truncating submit is split into a rewind
  // mutation THEN the submit (client.ts canonicalRedirect), so the attached resend is a plain new turn.
  it('/retry with files resends as a non-destructive new turn: no rewind, no truncation', async () => {
    const h = harness(owner())

    await h.run('/retry', { attachments: [IMAGE], onAttachmentsUnconsumed: vi.fn() })

    expect(rewinds(h)).toEqual([])
    expect(h.submitPromptText).toHaveBeenCalledTimes(1)
    expect(h.submitPromptText.mock.calls[0][0]).toBe('second question')
    expect(h.submitPromptText.mock.calls[0][1]).toEqual(expect.objectContaining({ attachments: [IMAGE] }))
    expect(h.submitPromptText.mock.calls[0][1]).not.toHaveProperty('truncateBeforeRowId')
    expect(h.submitPromptText.mock.calls[0][1]).not.toHaveProperty('onAccepted')
  })

  it('/retry with files whose send is refused rewinds nothing and returns the files', async () => {
    const unconsumed = vi.fn()
    const h = harness(owner(), { submit: async () => false })

    await h.run('/retry', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })

    expect(rewinds(h)).toEqual([])
    expect(unconsumed).toHaveBeenCalledWith([IMAGE], { prefill: false })
  })

  it('/retry without files keeps the rewind-then-submit protocol', async () => {
    const h = harness(
      owner(method =>
        method === 'session.rewind'
          ? { rewound_count: 2, target_message: { content: 'second question', id: 14 } }
          : undefined
      )
    )

    await h.run('/retry')

    expect(rewinds(h).map(([, params]) => params.target_message_id)).toEqual([14])
    expect(h.submitPromptText.mock.calls[0][1]).not.toHaveProperty('truncateBeforeRowId')
  })

  const busy = () =>
    $sessionStates.set({ 'runtime-a': { ...createClientSessionState(), busy: true, storedSessionId: 'stored-a' } })

  it('/steer whose receipt is lost returns its words and files to the draft and queues nothing', async () => {
    busy()
    const unconsumed = vi.fn()
    const h = harness(owner(method => (method === 'session.steer' ? new Error('request timed out') : undefined)))

    await h.run('/steer use the other file', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })

    expect(h.submitPromptText).not.toHaveBeenCalled()
    expect(unconsumed).toHaveBeenCalledWith([IMAGE], { prefill: true, text: '/steer use the other file' })
  })

  it('/steer without files whose receipt is lost is not queued as a second copy', async () => {
    busy()
    const unconsumed = vi.fn()
    const h = harness(owner(method => (method === 'session.steer' ? new Error('request timed out') : undefined)))

    await h.run('/steer late words', { onAttachmentsUnconsumed: unconsumed })

    expect(h.submitPromptText).not.toHaveBeenCalled()
    expect(unconsumed).toHaveBeenCalledWith([], { prefill: true, text: '/steer late words' })
  })

  it('/steer the owner definitively refused becomes the next turn with its files', async () => {
    busy()
    const unconsumed = vi.fn()
    const h = harness(owner(method => (method === 'session.steer' ? { status: 'rejected' } : undefined)))

    await h.run('/steer late words', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })

    expect(h.submitPromptText).toHaveBeenCalledWith(
      'late words',
      expect.objectContaining({ attachments: [IMAGE], fromQueue: true })
    )
    expect(unconsumed).not.toHaveBeenCalled()
  })

  it('/steer whose queue admission is refused hands the words and files back', async () => {
    const unconsumed = vi.fn()
    const h = harness(owner(), { submit: async () => false })

    await h.run('/steer next thing', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })

    expect(unconsumed).toHaveBeenCalledWith([IMAGE], { prefill: true, text: '/steer next thing' })
  })
})

describe('a user quick command the gateway may resolve to /review or /refine', () => {
  beforeEach(() => {
    rememberDesktopCommandsCatalog(
      {
        canon: { '/deploy': '/deploy', '/review': '/review', '/rv': '/rv' },
        commands: { '/review': {} as never }
      },
      'runtime-a'
    )
  })

  afterEach(() => rememberDesktopCommandsCatalog(undefined))

  it('carries its files to the alias target and counts them used', async () => {
    const unconsumed = vi.fn()
    const h = harness(method =>
      method === 'slash.exec' ? { output: 'review started', attachments_used: true } : undefined
    )

    await h.run('/rv look here', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })

    const execs = h.calls.filter(([method]) => method === 'slash.exec')
    expect(execs).toHaveLength(1)
    expect(execs[0][1]).toMatchObject({ command: 'rv look here', attachments: [{ path: '/tmp/shot.png' }] })
    expect(unconsumed).not.toHaveBeenCalled()
  })

  it('runs any other user command once, without files, and keeps them', async () => {
    const unconsumed = vi.fn()

    const h = harness((method, params) => {
      if (method !== 'slash.exec') {
        return undefined
      }

      return 'attachments' in params
        ? new Error('invalid_params: /deploy does not take attachments')
        : { output: 'deployed' }
    })

    await h.run('/deploy now', { attachments: [IMAGE], onAttachmentsUnconsumed: unconsumed })

    const execs = h.calls.filter(([method]) => method === 'slash.exec')
    expect(execs).toHaveLength(2)
    expect(execs[1][1]).not.toHaveProperty('attachments')
    expect(unconsumed).toHaveBeenCalledWith([IMAGE], { prefill: false })
  })

  it('hands /loop its files, and starts it without them on an older gateway', async () => {
    const used = vi.fn()
    const h = harness(method =>
      method === 'slash.exec' ? { output: '↻ Loop set', attachments_used: true } : undefined
    )
    await h.run('/loop 5m compare with this', { attachments: [IMAGE], onAttachmentsUnconsumed: used })

    const [[, params], ...rest] = h.calls.filter(([method]) => method === 'slash.exec')
    expect(params).toMatchObject({ attachments: [{ path: '/tmp/shot.png' }], command: 'loop 5m compare with this' })
    expect(rest).toEqual([])
    expect(used).not.toHaveBeenCalled()

    const kept = vi.fn()

    const old = harness((method, sent) => {
      if (method !== 'slash.exec') {
        return undefined
      }

      return 'attachments' in sent
        ? new JsonRpcGatewayError('invalid_params', { data: { detail: '/loop does not take attachments' } })
        : { output: '↻ Loop set' }
    })

    await old.run('/loop 5m compare with this', { attachments: [IMAGE], onAttachmentsUnconsumed: kept })
    expect(old.calls.filter(([method]) => method === 'slash.exec')).toHaveLength(2)
    expect(kept).toHaveBeenCalledWith([IMAGE], { prefill: false })
  })

  it('never probes a registry command', async () => {
    const h = harness(method => (method === 'slash.exec' ? { output: '⊙ Loop running' } : undefined))

    await h.run('/loop status', { attachments: [IMAGE], onAttachmentsUnconsumed: vi.fn() })

    expect(h.calls.filter(([method]) => method === 'slash.exec')[0][1]).not.toHaveProperty('attachments')
  })
})
