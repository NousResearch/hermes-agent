// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesGateway } from '@/hermes'
import {
  activeGateway,
  closeSecondaryGateways,
  configureGatewayRegistry,
  ensureGatewayForAgent,
  ensureGatewayForProfile,
  setPrimaryGateway,
  setPrimaryGatewayConnectionId
} from '@/store/gateway'
import { FakeWebSocket } from '@/test/fake-gateway-socket'

import { loadPromptHistory, promptHistoryEntries, rememberPrompt, resetPromptHistoryCache } from './prompt-history'

beforeEach(() => {
  // The owners here are current ones: they answer `client.capabilities` and filter prompt history.
  FakeWebSocket.capabilities = { canonical_prompt_history_filter: true }
})

afterEach(() => {
  FakeWebSocket.capabilities = null
  closeSecondaryGateways()
  setPrimaryGateway(null)
  resetPromptHistoryCache()
  FakeWebSocket.openDelayMs = 0
  FakeWebSocket.instances = []
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

it.each([
  { exact: false, send: false },
  { exact: true, send: false },
  { exact: false, send: true },
  { exact: true, send: true }
])('picking a connecting pool keeps the first history read (exact=$exact, send=$send)', async ({ exact, send }) => {
  vi.useFakeTimers()
  vi.stubGlobal('WebSocket', FakeWebSocket)
  const remote = {
    authMode: 'token',
    baseUrl: 'https://work.example.com',
    connectionId: 'other',
    mode: 'remote',
    profile: 'work',
    registryScoped: true,
    token: 't',
    wsUrl: 'wss://work.example.com/api/ws?token=t'
  }
  vi.stubGlobal('hermesDesktop', {
    getConnection: async () => remote,
    getConnectionFor: async () => remote,
    getGatewayWsUrl: async () => remote.wsUrl,
    getGatewayWsUrlFor: async () => remote.wsUrl
  })
  configureGatewayRegistry({ onEvent: vi.fn() })
  const primary = { connectionState: 'open', socketIdentity: {} } as HermesGateway
  setPrimaryGateway(primary)
  setPrimaryGatewayConnectionId('local', 'local')
  const owner = exact ? { connectionId: remote.connectionId, profile: 'work' } : 'work'
  const entries = () => promptHistoryEntries(owner, 'work', activeGateway())
  const reads: FakeWebSocket[] = []
  const replies: (() => void)[] = []
  const original = FakeWebSocket.prototype.send
  vi.spyOn(FakeWebSocket.prototype, 'send').mockImplementation(function (this: FakeWebSocket, raw: string) {
    const { method, id } = JSON.parse(raw)
    const result = { entries: ['first'] }
    const reply = () => this['emit']('message', { data: JSON.stringify({ jsonrpc: '2.0', id, result }) })
    if (method === 'prompt.history.list') {
      reads.push(this)
      replies.push(reply)
    } else if (method === 'prompt.history.add') {
      queueMicrotask(reply)
    } else {
      original.call(this, raw)
    }
  })

  FakeWebSocket.openDelayMs = 150
  loadPromptHistory(primary, owner, 'work')
  await vi.advanceTimersByTimeAsync(25)
  const opening = FakeWebSocket.instances.at(-1)!
  expect(opening.readyState).toBe(0)
  expect(reads).toHaveLength(0)
  const pick = exact ? ensureGatewayForAgent(remote.connectionId, 'work') : ensureGatewayForProfile('work')
  await vi.advanceTimersByTimeAsync(200)
  await pick
  expect(reads).toEqual([opening])
  loadPromptHistory(activeGateway()!, owner, 'work')
  await vi.advanceTimersByTimeAsync(0)
  expect(reads.every(socket => socket === opening)).toBe(true)
  replies[0]!()
  await vi.advanceTimersByTimeAsync(0)
  expect(entries()).toEqual(['first'])
  if (send) {
    rememberPrompt(activeGateway(), owner, 'work', 'just sent')
    expect(entries()).toEqual(['just sent', 'first'])
    replies[1]?.()
    await vi.advanceTimersByTimeAsync(0)
    expect(entries()).toEqual(['just sent', 'first'])
  }
  expect(reads).toHaveLength(1)
})
