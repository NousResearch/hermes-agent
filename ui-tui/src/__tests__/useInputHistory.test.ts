import { PassThrough } from 'node:stream'

import { renderSync } from '@hermes/ink'
import React from 'react'
import { describe, expect, it, vi } from 'vitest'

import { createGatewayEventHandler } from '../app/createGatewayEventHandler.js'
import { useInputHistory } from '../hooks/useInputHistory.js'
import { ownerPromptHistory } from '../lib/ownerPromptHistory.js'

const ref = <T>(current: T) => ({ current })
const flush = () => new Promise(resolve => setTimeout(resolve, 0))

const ctxFor = (gw: unknown) =>
  ({
    composer: { dequeue: () => undefined, queueEditRef: ref(null), sendQueued: vi.fn(), setInput: vi.fn() },
    gateway: { gw, rpc: vi.fn(async () => null) },
    session: {
      STARTUP_RESUME_ID: '',
      colsRef: ref(80),
      newSession: vi.fn(),
      resetSession: vi.fn(),
      resumeById: vi.fn(),
      setCatalog: vi.fn()
    },
    submission: { submitRef: { current: vi.fn() } },
    system: { bellOnComplete: false, sys: vi.fn() },
    transcript: { appendMessage: vi.fn(), panel: vi.fn(), setHistoryItems: vi.fn() },
    voice: { setProcessing: vi.fn(), setRecording: vi.fn(), setVoiceEnabled: vi.fn() }
  }) as any

function mount(gw: unknown) {
  let hook!: ReturnType<typeof useInputHistory>

  function Probe() {
    hook = useInputHistory(gw as never)

    return null
  }

  const stdout = Object.assign(new PassThrough(), { columns: 80, isTTY: false, rows: 24 })

  renderSync(React.createElement(Probe), { patchConsole: false, stdout: stdout as never }).unmount()

  return hook
}

const gateway = (promptHistoryFilter: boolean) => ({
  promptHistoryFilter,
  request: vi.fn(async (_method?: string) => ({ entries: ['newer', 'older'] }))
})

const listCalls = (gw: ReturnType<typeof gateway>) =>
  gw.request.mock.calls.filter(([method]) => method === 'prompt.history.list').length

describe('the Up arrow history of the composer', () => {
  it("is the gateway client's own history: asked for at mount and on every gateway.ready, and not at all without a filtering owner", async () => {
    const detached = gateway(false)

    mount(detached)
    createGatewayEventHandler(ctxFor(detached))({ payload: {}, type: 'gateway.ready' } as any)
    await flush()
    expect(listCalls(detached)).toBe(0) // no owner that filters: nothing to ask

    const attached = gateway(true)
    const hook = mount(attached)

    await flush()
    expect(listCalls(attached)).toBe(1) // at mount
    expect(hook.historyRef.current).toBe(ownerPromptHistory(attached as never).ring)
    expect(hook.historyRef.current).toEqual(['older', 'newer'])

    // A reconnect reports ready again: the ring the Up arrow reads is the one that the handler loads.
    createGatewayEventHandler(ctxFor(attached))({ payload: {}, type: 'gateway.ready' } as any)
    await flush()
    expect(listCalls(attached)).toBe(2)
  })
})
