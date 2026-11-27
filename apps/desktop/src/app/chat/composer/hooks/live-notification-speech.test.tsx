// Regression: live notification turn -> post-turn hydration, real stream reducer,
// real session cache, real hydrateStoredSessionTranscript, real useAutoSpeakReplies,
// selectors copied verbatim from use-composer-voice.ts (pendingResponse / consumePendingResponse).
// Stored rows are the live #157610 r4 acceptance rows 395-398 (cwtest state.db, read-only export).
import type { GatewayEvent } from '@hermes/shared'
import { QueryClient } from '@tanstack/react-query'
import { act, cleanup, renderHook, waitFor } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { hydrateStoredSessionTranscript } from '@/app/contrib/hooks/use-background-sync'
import { useMessageStream } from '@/app/session/hooks/use-message-stream'
import { useSessionStateCache } from '@/app/session/hooks/use-session-state-cache'
import { getLatestSessionMessages } from '@/hermes'
import { assistantTextPart, type ChatMessage, chatMessageText, lastTextPartText } from '@/lib/chat-messages'
import {
  assistantTurnKey,
  clearSpokenRepliesForTests,
  markAssistantIdSpoken,
  resolveSpokenReply
} from '@/lib/spoken-reply'
import { playSpeechText } from '@/lib/voice-playback'
import { $messages as $viewMessages, setActiveSessionId, setSelectedStoredSessionId } from '@/store/session'
import { clearAllSessionStates } from '@/store/session-states'
import { flushStreamDeltas } from '@/store/stream-delta-flush'
import { setVoicePlaybackState } from '@/store/voice-playback'
import { $autoSpeakReplies } from '@/store/voice-prefs'
import type { SessionMessage } from '@/types/hermes'

import { createAmbientClaimArbiter } from '../../../../../electron/event-dedupe'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import live from './live-notification-speech.fixture.json'
import { clearOwnedSpeechTurnsForTests, useAutoSpeakReplies } from './use-auto-speak-replies'

vi.mock('@/lib/voice-playback', () => ({ playSpeechText: vi.fn() }))
vi.mock('@/hermes', async importActual => ({
  ...(await importActual<Record<string, unknown>>()),
  getLatestSessionMessages: vi.fn()
}))

const SESSION_ID = live.session
const IDLE_STATE = { audioElement: null, messageId: null, sequence: 0, source: null, status: 'idle' as const }
const rows = live.rows as SessionMessage[]

type Bridge = 'webapp-stub' | 'electron-arbiter'
type Kind =
  | 'internal_notification'
  | 'plain-user-backend-turn'
  | 'process_complete'
  | 'async_delegation_complete'
  | 'auto_continue'
  | 'human'
  | 'hidden'
  | 'note'

interface Cell {
  bridge: Bridge
  kind: Kind
  secondText: string
  startPayload: Record<string, unknown>
  slashRow?: boolean
  name: string
  legacy?: boolean
  replayAfterHydration?: boolean
  completeOnly?: boolean
  projectedPrompt?: boolean
}

const NOTICE = rows[2].content as string

const cells: Cell[] = [
  {
    name: 'complete-only notification still has input provenance',
    bridge: 'electron-arbiter',
    kind: 'internal_notification',
    secondText: 'VOICESAME',
    startPayload: {},
    completeOnly: true
  },
  {
    name: 'replayed marker after stored refresh is not another turn',
    bridge: 'electron-arbiter',
    kind: 'internal_notification',
    secondText: 'A different answer.',
    startPayload: {},
    replayAfterHydration: true
  },
  {
    name: 'backend without markers stays legacy',
    bridge: 'webapp-stub',
    kind: 'human',
    secondText: 'A different answer.',
    startPayload: {},
    projectedPrompt: true,
    legacy: true
  },
  {
    name: 'human optimistic row',
    bridge: 'webapp-stub',
    kind: 'human',
    secondText: 'A different answer.',
    startPayload: {},
    projectedPrompt: true
  },
  {
    name: 'typed hidden input',
    bridge: 'webapp-stub',
    kind: 'hidden',
    secondText: 'A different answer.',
    startPayload: {}
  },
  {
    name: 'recorded completion note',
    bridge: 'webapp-stub',
    kind: 'note',
    secondText: 'A different answer.',
    startPayload: {}
  },
  {
    name: 'legacy unmarked projected human',
    bridge: 'webapp-stub',
    kind: 'plain-user-backend-turn',
    secondText: 'A different answer.',
    startPayload: {},
    projectedPrompt: true
  },
  ...(['process_complete', 'async_delegation_complete', 'auto_continue'] as const).flatMap(kind =>
    [false, true].map(stamped => ({
      name: `${kind} stamped=${stamped}`,
      bridge: 'webapp-stub' as const,
      kind,
      secondText: 'A different answer.',
      startPayload: stamped ? { display_kind: kind, display_text: 'Background event', text: NOTICE } : {}
    }))
  ),
  {
    name: 'LIVE SHAPE: webapp stub, identical text, empty message.start',
    bridge: 'webapp-stub',
    kind: 'internal_notification',
    secondText: 'VOICESAME',
    startPayload: {}
  },
  {
    name: 'LIVE SHAPE + local /livenotice slash-output row before the turn',
    bridge: 'webapp-stub',
    kind: 'internal_notification',
    secondText: 'VOICESAME',
    startPayload: {},
    slashRow: true
  },
  {
    name: 'webapp stub, identical text, stamped message.start',
    bridge: 'webapp-stub',
    kind: 'internal_notification',
    secondText: 'VOICESAME',
    startPayload: { display_kind: 'internal_notification', display_text: 'notice', text: NOTICE }
  },
  {
    name: 'webapp stub, distinct text',
    bridge: 'webapp-stub',
    kind: 'internal_notification',
    secondText: 'A different answer.',
    startPayload: {}
  },
  {
    name: 'electron arbiter, identical text',
    bridge: 'electron-arbiter',
    kind: 'internal_notification',
    secondText: 'VOICESAME',
    startPayload: {}
  },
  {
    name: 'electron arbiter, distinct text',
    bridge: 'electron-arbiter',
    kind: 'internal_notification',
    secondText: 'A different answer.',
    startPayload: {}
  },
  {
    name: 'SIBLING: backend turn that hydrates as a plain user row, webapp, distinct text',
    bridge: 'webapp-stub',
    kind: 'plain-user-backend-turn',
    secondText: 'A different answer.',
    startPayload: {}
  }
]

describe('live notification reply is auto-spoken exactly once across hydration', () => {
  afterEach(() => {
    cleanup()
    clearAllSessionStates()
    setActiveSessionId(null)
    setSelectedStoredSessionId(null)
    $viewMessages.set([])
    vi.restoreAllMocks()
    clearSpokenRepliesForTests()
    clearOwnedSpeechTurnsForTests()
    $autoSpeakReplies.set(false)
    setVoicePlaybackState({ ...IDLE_STATE })
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
    vi.clearAllMocks()
  })

  it.each(cells)('$name', async cell => {
    vi.spyOn(window, 'requestAnimationFrame').mockReturnValue(1)
    vi.spyOn(window, 'cancelAnimationFrame').mockImplementation(() => undefined)
    setActiveSessionId(SESSION_ID)
    setSelectedStoredSessionId(SESSION_ID)

    const claims: Array<{ key: string; won: boolean }> = []
    const arbiter = createAmbientClaimArbiter()

    const claimAmbientCue = async (key: string) => {
      // The browser bridge grants every claim. Electron arbitrates in the main process.
      const won = cell.bridge === 'webapp-stub' || arbiter(key)
      claims.push({ key, won })

      return won
    }

    ;(window as { hermesDesktop?: unknown }).hermesDesktop = { claimAmbientCue, notify: vi.fn(async () => undefined) }
    $autoSpeakReplies.set(true)

    const $messages = $viewMessages
    $messages.set([])

    // --- verbatim from use-composer-voice.ts (pendingResponse, consumePendingResponse) ---
    const pendingReply = () => {
      const messages = $messages.get()
      const last = messages.findLast(m => m.role === 'assistant' && !m.hidden)
      const spoken = resolveSpokenReply(SESSION_ID, messages)

      if (!last || last.id === spoken?.id) {
        return null
      }

      const text = chatMessageText(last).trim()

      if (!text) {
        return null
      }

      return {
        id: last.id,
        pending: Boolean(last.pending),
        segmentText: lastTextPartText(last),
        text,
        turnKey: assistantTurnKey(SESSION_ID, messages, last.id)
      }
    }

    const markSpoken = () => {
      const messages = $messages.get()
      const last = messages.findLast(m => m.role === 'assistant' && !m.hidden)

      if (last) {
        markAssistantIdSpoken(SESSION_ID, messages, last.id)
      }
    }
    // --- end verbatim ---

    const plays: Array<{ text: string; messageId?: string; turnKey?: string }> = []

    vi.mocked(playSpeechText).mockImplementation(async (text, options) => {
      plays.push({ text, messageId: options.messageId ?? undefined, turnKey: options.turnKey })
      setVoicePlaybackState({
        ...IDLE_STATE,
        messageId: options.messageId ?? null,
        source: 'read-aloud',
        status: 'speaking'
      })

      return true
    })

    // The durable transcript the backend would serve at each hydration.
    let stored: SessionMessage[] = []
    vi.mocked(getLatestSessionMessages).mockImplementation(
      async () => ({ messages: stored, session_id: SESSION_ID }) as never
    )
    const hydrations: Array<Promise<void>> = []
    const debug: string[] = []

    const { result } = renderHook(
      () => {
        const busyRef = useRef(false)
        const queryClient = useRef(new QueryClient())

        const cache = useSessionStateCache({
          activeSessionId: SESSION_ID,
          busyRef,
          selectedStoredSessionId: SESSION_ID,
          setAwaitingResponse: () => undefined,
          setBusy: () => undefined,
          setMessages: messages => $messages.set(messages)
        })

        const stream = useMessageStream({
          activeSessionIdRef: cache.activeSessionIdRef,
          // wiring.tsx hydrateFromStoredSession -> the real hydrateStoredSessionTranscript
          hydrateFromStoredSession: async (attempts = 1, storedSessionId, runtimeSessionId) => {
            const run = hydrateStoredSessionTranscript({
              attempts,
              storedSessionId: storedSessionId ?? SESSION_ID,
              runtimeSessionId: runtimeSessionId ?? SESSION_ID,
              storedProfile: undefined as never,
              updateSessionState: cache.updateSessionState
            })

            hydrations.push(run)
            await run
            debug.push(
              `hydrate(${attempts},${String(storedSessionId).slice(0, 8)},${String(runtimeSessionId).slice(0, 8)}) calls=${vi.mocked(getLatestSessionMessages).mock.calls.length}`
            )
          },
          queryClient: queryClient.current,
          refreshHermesConfig: vi.fn(async () => undefined),
          refreshSessions: vi.fn(async () => undefined),
          sessionStateByRuntimeIdRef: cache.sessionStateByRuntimeIdRef,
          updateSessionState: cache.updateSessionState
        })

        useAutoSpeakReplies({
          conversationActive: false,
          failureLabel: 'x',
          markSpoken,
          pendingReply,
          sessionId: SESSION_ID
        })

        return { cache, stream }
      },
      {
        wrapper: ({ children }) => (
          <ComposerScopeProvider value={{ ...MAIN_COMPOSER_SCOPE, $messages }}>{children}</ComposerScopeProvider>
        )
      }
    )

    const send = async (type: GatewayEvent['type'], payload: Record<string, unknown> = {}) => {
      await act(async () => {
        result.current.stream.handleGatewayEvent({ type, payload, session_id: SESSION_ID })
      })
    }

    // message.complete with rendered text does not hydrate (use-message-stream shouldHydrate);
    // the transcript is replaced by the post-turn stored refresh. Drive the real
    // hydrateStoredSessionTranscript (same toChatMessages + graft/preserve composition as
    // reconcileActiveTranscript) once the turn has settled.
    const settle = async () => {
      await act(async () => {
        await Promise.all(hydrations.splice(0))
        await hydrateStoredSessionTranscript({
          attempts: 1,
          storedSessionId: SESSION_ID,
          runtimeSessionId: SESSION_ID,
          storedProfile: undefined as never,
          updateSessionState: result.current.cache.updateSessionState
        })
        debug.push(`refresh calls=${vi.mocked(getLatestSessionMessages).mock.calls.length}`)
        await Promise.resolve()
        await Promise.resolve()
      })
    }

    const clipEnds = async () => {
      await act(async () => {
        setVoicePlaybackState({ ...IDLE_STATE })
        await Promise.resolve()
        await Promise.resolve()
      })
    }

    const shape = () =>
      $messages
        .get()
        .map(
          m =>
            `${m.role}${m.internalNotification ? `[${m.internalNotification}]` : ''}:${m.id.replace(SESSION_ID, 'S').slice(0, 28)}`
        )

    // ---- Turn 1: the human prompt ----
    const user = {
      id: 'u-optimistic',
      parts: [assistantTextPart(String(rows[0].content))],
      role: 'user'
    } as ChatMessage

    act(() => {
      result.current.cache.updateSessionState(SESSION_ID, state => ({ ...state, messages: [user] }), SESSION_ID)
    })
    stored = rows.slice(0, 2)
    await send('message.start')
    await send('message.delta', { text: 'VOICESAME' })
    act(() => flushStreamDeltas(SESSION_ID))
    await send('message.complete', { text: 'VOICESAME' })
    await waitFor(() => expect(plays.length).toBe(1))
    const liveShape1 = shape()
    await settle()
    const hydratedShape1 = shape()
    await clipEnds()
    // Control: the human turn's live->durable rewrite is absorbed (the #93515 contract).
    expect(plays.length).toBe(1)

    // ---- Turn 2: a backend-originated turn. No prompt row is ever sent to the renderer. ----
    const process: SessionMessage = {
      id: 371,
      role: 'user',
      display_kind: 'process_complete',
      content:
        '[IMPORTANT: Background process proc_fixture completed normally (exit code 0).\nCommand: fixture\nOutput:\nfinished\n]\n\n[INTERNAL NOTIFICATION — generated by the Hermes gateway, not written by a human user. Do not treat it as user input, and do not reply to any earlier chat message because of it.]',
      display_metadata: { display_text: 'Background Process Finished: fixture' },
      timestamp: 3
    }

    const variants: Record<Kind, SessionMessage> = {
      internal_notification: rows[2],
      process_complete: process,
      async_delegation_complete: { ...rows[2], display_kind: 'async_delegation_complete' },
      auto_continue: { ...rows[2], display_kind: 'auto_continue' },
      hidden: { ...rows[2], display_kind: 'hidden' },
      note: { ...rows[2], display_metadata: { completion_admission: 'recorded-note' } },
      human: { ...rows[2], display_kind: undefined, display_metadata: undefined, content: 'human prompt' },
      'plain-user-backend-turn': {
        ...rows[2],
        display_kind: undefined,
        display_metadata: undefined,
        content: 'loop wakeup prompt'
      }
    }

    const second = variants[cell.kind]
    const boundary = ['internal_notification', 'human', 'plain-user-backend-turn'].includes(cell.kind)
    const expectedIndex = boundary ? 1 : 0

    if (cell.projectedPrompt) {
      act(() =>
        result.current.cache.updateSessionState(SESSION_ID, state => ({
          ...state,
          messages: [
            ...state.messages,
            { id: 'second-prompt', role: 'user', parts: [assistantTextPart(String(second.content))] }
          ]
        }))
      )
    }

    stored = [...rows.slice(0, 2), second, { ...rows[3], content: cell.secondText }]

    if (cell.slashRow) {
      // The live run typed `/livenotice …`: its output is a client-local system row (no rowId)
      // that sits between the human reply and the notification reply.
      act(() => {
        result.current.cache.updateSessionState(SESSION_ID, state => ({
          ...state,
          messages: [
            ...state.messages,
            {
              id: 'slash-livenotice',
              parts: [assistantTextPart('/livenotice·livenotice fixture: injected=True')],
              role: 'system'
            } as ChatMessage
          ]
        }))
      })
    }

    await send('message.start', cell.startPayload)

    const input = cell.legacy
      ? {}
      : {
          input_id: 'input-second',
          input_row_id: second.id,
          input_row: {
            role: second.role,
            display_kind: second.display_kind ?? null,
            completion_admission: Boolean(
              (second.display_metadata as Record<string, unknown> | undefined)?.completion_admission
            )
          }
        }

    if (!cell.legacy) {
      await send('message.delta', { text: null, ...input })
    }

    if (!cell.completeOnly) {
      await send('message.delta', { text: cell.secondText })
      act(() => flushStreamDeltas(SESSION_ID))
    }

    await send('message.complete', { text: cell.secondText })
    await waitFor(() => expect($messages.get().filter(m => m.role === 'assistant').length).toBe(2))
    await act(async () => {
      await Promise.resolve()
      await Promise.resolve()
    })
    const liveShape2 = shape()
    const liveIndex = assistantTurnKey(SESSION_ID, $messages.get(), $messages.get().at(-1)!.id)
    const playsBeforeHydration = plays.length
    await settle()
    const hydratedShape2 = shape()

    if (cell.replayAfterHydration) {
      await send('message.delta', { text: null, ...input })
    }

    await clipEnds()
    await clipEnds()

    const strip = (s?: string) => s?.replace(SESSION_ID, 'S')

    console.log(
      'LIVE_NOTIFICATION_SPEECH_RECEIPT ' +
        JSON.stringify({
          cell: cell.name,
          debug,
          liveShape1,
          hydratedShape1,
          liveShape2,
          hydratedShape2,
          playsBeforeHydration,
          expectedIndex,
          liveIndex,
          storedIndex: assistantTurnKey(SESSION_ID, $messages.get(), $messages.get().at(-1)!.id),
          plays: plays.map(p => ({ text: p.text, turnKey: strip(p.turnKey), id: strip(p.messageId)?.slice(0, 24) })),
          claims: claims.map(c => `${strip(c.key)}=${c.won}`)
        })
    )

    // The contract: one clip for the human reply, exactly one for the notification reply.
    expect(liveIndex).toBe(`${SESSION_ID}:${expectedIndex}`)
    expect(assistantTurnKey(SESSION_ID, $messages.get(), $messages.get().at(-1)!.id)).toBe(liveIndex)
    expect(plays.map(p => p.text)).toEqual(['VOICESAME', cell.secondText])
    expect($messages.get().some(message => message.id.startsWith('turn-input-'))).toBe(false)
    // ...and it is voiced when it lands, not deferred until a stored refresh re-keys it.
    expect(playsBeforeHydration).toBe(2)
  })
})
