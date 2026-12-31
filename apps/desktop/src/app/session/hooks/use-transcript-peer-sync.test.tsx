import { act, cleanup, render } from '@testing-library/react'
import { useRef } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type * as HermesModule from '@/hermes'
import { textPart } from '@/lib/chat-messages'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $sessionTiles, publishSessionState } from '@/store/session-states'

vi.mock('@/hermes', async importOriginal => {
  const actual = await importOriginal<typeof HermesModule>()

  return {
    ...actual,
    getLatestSessionMessages: vi.fn(async () => ({ messages: [], session_id: 'stored-1' }))
  }
})

type ChannelListener = (event: MessageEvent) => void

class FakeBroadcastChannel {
  static instances = new Map<string, Set<FakeBroadcastChannel>>()

  name: string
  private listeners = new Set<ChannelListener>()

  constructor(name: string) {
    this.name = name
    const group = FakeBroadcastChannel.instances.get(name) ?? new Set()
    group.add(this)
    FakeBroadcastChannel.instances.set(name, group)
  }

  postMessage(data: unknown) {
    const group = FakeBroadcastChannel.instances.get(this.name)

    if (!group) {
      return
    }

    for (const channel of group) {
      if (channel === this) {
        continue
      }

      for (const listener of channel.listeners) {
        listener({ data } as MessageEvent)
      }
    }
  }

  addEventListener(_type: string, listener: ChannelListener) {
    this.listeners.add(listener)
  }

  removeEventListener(_type: string, listener: ChannelListener) {
    this.listeners.delete(listener)
  }
}

const STORED = 'stored-peer-sync'
const RUNTIME = 'rt-peer-sync'

describe('useTranscriptPeerSync (#65047)', () => {
  beforeEach(() => {
    FakeBroadcastChannel.instances.clear()
    vi.stubGlobal('BroadcastChannel', FakeBroadcastChannel)
    vi.resetModules()
    $sessionTiles.set([])
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    vi.resetModules()
    $sessionTiles.set([])
  })

  it('re-pulls the transcript when a peer finishes a turn on the viewed session', async () => {
    const local = createClientSessionState(STORED, [
      { id: 'u1', role: 'user', parts: [textPart('a')] },
      { id: 'a1', role: 'assistant', parts: [textPart('b')] }
    ])

    publishSessionState(RUNTIME, local)

    const { getLatestSessionMessages } = await import('@/hermes')
    vi.mocked(getLatestSessionMessages).mockClear()
    vi.mocked(getLatestSessionMessages).mockResolvedValue({
      session_id: STORED,
      messages: [
        { content: 'a', role: 'user', timestamp: 1 },
        { content: 'b', role: 'assistant', timestamp: 2 },
        { content: 'c', role: 'user', timestamp: 3 },
        { content: 'd', role: 'assistant', timestamp: 4 }
      ]
    })

    const { useTranscriptPeerSync } = await import('./use-transcript-peer-sync')
    const seeds: unknown[] = []

    function Harness() {
      const activeSessionIdRef = useRef<string | null>(RUNTIME)
      const busyRef = useRef(false)
      const selectedStoredSessionIdRef = useRef<string | null>(STORED)

      useTranscriptPeerSync({
        activeSessionIdRef,
        busyRef,
        selectedStoredSessionIdRef,
        updateSessionState: (sessionId, updater, storedSessionId) => {
          const next = updater(local)
          seeds.push({ sessionId, storedSessionId, messages: next.messages })

          return next
        }
      })

      return null
    }

    await act(async () => {
      render(<Harness />)
    })

    const peer = new FakeBroadcastChannel('hermes:transcript')

    await act(async () => {
      peer.postMessage({ messageCount: 4, sessionId: STORED })
    })

    expect(getLatestSessionMessages).toHaveBeenCalledWith(
      STORED,
      undefined,
      expect.objectContaining({ tailCapture: expect.objectContaining({ capture: expect.any(Function) }) })
    )
    expect(seeds.at(-1)).toEqual(
      expect.objectContaining({
        sessionId: RUNTIME,
        storedSessionId: STORED
      })
    )
    expect((seeds.at(-1) as { messages: unknown[] }).messages).toHaveLength(4)
  })

  it('ignores a peer ping for a session this window is not viewing', async () => {
    const { getLatestSessionMessages } = await import('@/hermes')
    vi.mocked(getLatestSessionMessages).mockClear()
    const { useTranscriptPeerSync } = await import('./use-transcript-peer-sync')

    function Harness() {
      const activeSessionIdRef = useRef<string | null>(RUNTIME)
      const busyRef = useRef(false)
      const selectedStoredSessionIdRef = useRef<string | null>(STORED)

      useTranscriptPeerSync({
        activeSessionIdRef,
        busyRef,
        selectedStoredSessionIdRef,
        updateSessionState: (sessionId, updater) => updater(createClientSessionState(STORED))
      })

      return null
    }

    await act(async () => {
      render(<Harness />)
    })

    const peer = new FakeBroadcastChannel('hermes:transcript')

    await act(async () => {
      peer.postMessage({ sessionId: 'some-other-chat', messageCount: 9 })
    })

    expect(getLatestSessionMessages).not.toHaveBeenCalled()
  })

  it('ignores a peer transcript ping for the same sessionId when connectionId or profile differs', async () => {
    const local = createClientSessionState(STORED, [{ id: 'u1', role: 'user', parts: [textPart('local')] }])
    publishSessionState(RUNTIME, local)

    const { getLatestSessionMessages } = await import('@/hermes')
    vi.mocked(getLatestSessionMessages).mockClear()
    const { setConnection } = await import('@/store/session')
    setConnection({ connectionId: 'local', mode: 'remote', profile: 'default' } as never)

    const { useTranscriptPeerSync } = await import('./use-transcript-peer-sync')

    function Harness() {
      const activeSessionIdRef = useRef<string | null>(RUNTIME)
      const busyRef = useRef(false)
      const selectedStoredSessionIdRef = useRef<string | null>(STORED)

      useTranscriptPeerSync({
        activeSessionIdRef,
        busyRef,
        selectedStoredSessionIdRef,
        updateSessionState: (_sessionId, updater) => updater(local)
      })

      return null
    }

    await act(async () => {
      render(<Harness />)
    })

    const peer = new FakeBroadcastChannel('hermes:transcript')

    await act(async () => {
      peer.postMessage({ connectionId: 'mini', messageCount: 4, profile: 'research', sessionId: STORED })
    })

    expect(getLatestSessionMessages).not.toHaveBeenCalled()

    await act(async () => {
      peer.postMessage({ connectionId: 'local', messageCount: 4, profile: 'default', sessionId: STORED })
    })

    expect(getLatestSessionMessages).toHaveBeenCalledTimes(1)
    setConnection(null)
  })

  it('refreshes a main-pane listed remote chat even when $connection stays on the local hub', async () => {
    const local = createClientSessionState(STORED, [{ id: 'u1', role: 'user', parts: [textPart('mini-q')] }])
    publishSessionState(RUNTIME, local)

    const { getLatestSessionMessages } = await import('@/hermes')
    vi.mocked(getLatestSessionMessages).mockClear()
    const { setConnection, setSessions } = await import('@/store/session')
    setConnection({ connectionId: 'local', mode: 'remote', profile: 'default' } as never)
    setSessions([{ connection_id: 'mini', id: STORED, profile: 'default', source: 'desktop' } as never])

    const { useTranscriptPeerSync } = await import('./use-transcript-peer-sync')

    function Harness() {
      const activeSessionIdRef = useRef<string | null>(RUNTIME)
      const busyRef = useRef(false)
      const selectedStoredSessionIdRef = useRef<string | null>(STORED)

      useTranscriptPeerSync({
        activeSessionIdRef,
        busyRef,
        selectedStoredSessionIdRef,
        updateSessionState: (_sessionId, updater) => updater(local)
      })

      return null
    }

    try {
      await act(async () => {
        render(<Harness />)
      })

      const peer = new FakeBroadcastChannel('hermes:transcript')

      await act(async () => {
        peer.postMessage({ connectionId: 'mini', messageCount: 4, profile: 'default', sessionId: STORED })
      })

      expect(getLatestSessionMessages).toHaveBeenCalledWith(
        STORED,
        { connectionId: 'mini', profile: 'default' },
        expect.objectContaining({ tailCapture: expect.objectContaining({ capture: expect.any(Function) }) })
      )
    } finally {
      setSessions([])
      setConnection(null)
    }
  })

  it('prefers the runtime-proven remote owner when local and remote rows share a sessionId', async () => {
    const local = createClientSessionState(STORED, [{ id: 'u1', role: 'user', parts: [textPart('mini-q')] }])
    publishSessionState(RUNTIME, local)

    const { getLatestSessionMessages } = await import('@/hermes')
    vi.mocked(getLatestSessionMessages).mockClear()
    const { setConnection, setSessions } = await import('@/store/session')
    const { clearAllSessionStates, recordSessionEventScope } = await import('@/store/session-states')
    setConnection({ connectionId: 'local', mode: 'remote', profile: 'default' } as never)
    setSessions([
      { connection_id: 'local', id: STORED, profile: 'default', source: 'desktop' } as never,
      { connection_id: 'mini', id: STORED, profile: 'default', source: 'desktop' } as never
    ])
    recordSessionEventScope({ connectionId: 'mini', profile: 'default', session_id: RUNTIME })

    const { useTranscriptPeerSync } = await import('./use-transcript-peer-sync')

    function Harness() {
      const activeSessionIdRef = useRef<string | null>(RUNTIME)
      const busyRef = useRef(false)
      const selectedStoredSessionIdRef = useRef<string | null>(STORED)

      useTranscriptPeerSync({
        activeSessionIdRef,
        busyRef,
        selectedStoredSessionIdRef,
        updateSessionState: (_sessionId, updater) => updater(local)
      })

      return null
    }

    try {
      await act(async () => {
        render(<Harness />)
      })

      const peer = new FakeBroadcastChannel('hermes:transcript')

      await act(async () => {
        peer.postMessage({ connectionId: 'local', messageCount: 4, profile: 'default', sessionId: STORED })
      })

      expect(getLatestSessionMessages).not.toHaveBeenCalled()

      await act(async () => {
        peer.postMessage({ connectionId: 'mini', messageCount: 4, profile: 'default', sessionId: STORED })
      })

      expect(getLatestSessionMessages).toHaveBeenCalledWith(
        STORED,
        { connectionId: 'mini', profile: 'default' },
        expect.objectContaining({ tailCapture: expect.objectContaining({ capture: expect.any(Function) }) })
      )
    } finally {
      clearAllSessionStates()
      setSessions([])
      setConnection(null)
    }
  })

  it('prefers the runtime-proven owner over a conflicting remembered hint when no row or tile exists', async () => {
    const local = createClientSessionState(STORED, [{ id: 'u1', role: 'user', parts: [textPart('mini-unlisted')] }])
    publishSessionState(RUNTIME, local)

    const { getLatestSessionMessages } = await import('@/hermes')
    vi.mocked(getLatestSessionMessages).mockClear()
    const { _resetSessionOwnerHintsForTests, setConnection, setSessionOwnerHint, setSessions } = await import(
      '@/store/session'
    )
    const { clearAllSessionStates, recordSessionEventScope } = await import('@/store/session-states')
    setConnection({ connectionId: 'local', mode: 'remote', profile: 'default' } as never)
    setSessions([])
    setSessionOwnerHint(STORED, { connectionId: 'local', mode: 'local', profile: 'default' })
    recordSessionEventScope({ connectionId: 'mini', profile: 'default', session_id: RUNTIME })

    const { useTranscriptPeerSync } = await import('./use-transcript-peer-sync')

    function Harness() {
      const activeSessionIdRef = useRef<string | null>(RUNTIME)
      const busyRef = useRef(false)
      const selectedStoredSessionIdRef = useRef<string | null>(STORED)

      useTranscriptPeerSync({
        activeSessionIdRef,
        busyRef,
        selectedStoredSessionIdRef,
        updateSessionState: (_sessionId, updater) => updater(local)
      })

      return null
    }

    try {
      await act(async () => {
        render(<Harness />)
      })

      const peer = new FakeBroadcastChannel('hermes:transcript')

      await act(async () => {
        peer.postMessage({ connectionId: 'local', messageCount: 4, profile: 'default', sessionId: STORED })
      })

      expect(getLatestSessionMessages).not.toHaveBeenCalled()

      await act(async () => {
        peer.postMessage({ connectionId: 'mini', messageCount: 4, profile: 'default', sessionId: STORED })
      })

      expect(getLatestSessionMessages).toHaveBeenCalledWith(
        STORED,
        { connectionId: 'mini', profile: 'default' },
        expect.objectContaining({ tailCapture: expect.objectContaining({ capture: expect.any(Function) }) })
      )
    } finally {
      clearAllSessionStates()
      _resetSessionOwnerHintsForTests({ storage: true })
      setSessions([])
      setConnection(null)
    }
  })
})
