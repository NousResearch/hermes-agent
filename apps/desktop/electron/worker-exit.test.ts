import type { EventEmitter } from 'node:events'
import type * as WorkerThreads from 'node:worker_threads'

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { GitWorker } from './git-worker-client'
import {
  closeGatewayTicketBridges,
  holdGatewayTicketBridges,
  mintGatewayTicketWithPython,
  releaseGatewayTicketBridges
} from './local-gateway-python'

const workers = vi.hoisted(() => [] as Array<EventEmitter & { postMessage: ReturnType<typeof vi.fn> }>)

vi.mock('node:worker_threads', async importOriginal => {
  const original = await importOriginal<typeof WorkerThreads>()
  const { EventEmitter } = await import('node:events')

  return {
    ...original,
    Worker: class extends EventEmitter {
      postMessage = vi.fn()
      unref = vi.fn()
      ref = vi.fn()

      constructor() {
        super()
        workers.push(this)
      }
    }
  }
})

function mint() {
  const endpoint = { instance_id: 'owner', profile_id: 'profile', runtime_protocol: 1 }

  return mintGatewayTicketWithPython({ command: 'python' }, 'workspace', endpoint, 'interactive')
}

describe.runIf(process.platform === 'win32')('a native process launch outlasting a request deadline', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.stubGlobal('__HERMES_TICKET_WORKER__', 'fixture')
  })

  afterEach(() => {
    closeGatewayTicketBridges()
    for (const worker of workers.splice(0)) {
      worker.emit('exit', 0)
    }
    releaseGatewayTicketBridges()
    vi.unstubAllGlobals()
    vi.useRealTimers()
  })

  it('keeps the full ticket budget after a slow launch and reuses the same helper', async () => {
    const first = mint()

    await vi.advanceTimersByTimeAsync(12_000)
    expect(workers[0].postMessage).not.toHaveBeenCalled()
    workers[0].emit('message', null)
    await vi.advanceTimersByTimeAsync(9000)
    workers[0].emit('message', '{"id":1,"ticket":"first"}\n')
    await expect(first).resolves.toBe('first')

    const timeout = expect(mint()).rejects.toThrow('Gateway ticket request timed out')
    await vi.advanceTimersByTimeAsync(10_000)
    await timeout
    const last = mint()
    await vi.advanceTimersByTimeAsync(0)
    workers[0].emit('message', '{"id":2,"ticket":"late"}\n{"id":3,"ticket":"last"}\n')
    await expect(last).resolves.toBe('last')
    expect(workers).toHaveLength(1)
  })

  it('holds an update until a retired launch really exits and refuses new mints', async () => {
    const request = expect(mint()).rejects.toThrow('bootstrap failed')
    const done = vi.fn()
    const waiting = holdGatewayTicketBridges().then(done)
    await request
    await vi.advanceTimersByTimeAsync(12_000)
    await expect(mint()).rejects.toThrow('stopped for an update')
    expect(done).not.toHaveBeenCalled()
    expect(workers).toHaveLength(1)
    workers[0].emit('exit', 0)
    await waiting
    expect(done).toHaveBeenCalledOnce()
  })

  it('does not let an update proceed if the retired worker never exits', async () => {
    const request = expect(mint()).rejects.toThrow('bootstrap failed')
    const failure = expect(holdGatewayTicketBridges()).rejects.toThrow('failed to stop')
    await request
    await vi.advanceTimersByTimeAsync(65_000)
    await failure
  })

  it('joins Git cleanup without blocking the event loop or accepting later reads', async () => {
    const worker = new GitWorker('fixture', [[], null], vi.fn())
    const pending = expect(worker.run('binaryRuns', 'git')).rejects.toThrow('exited')
    const finished = vi.fn()
    const draining = worker.stop().then(finished)
    await vi.advanceTimersByTimeAsync(12_000)
    expect(finished).not.toHaveBeenCalled()
    await expect(worker.run('binaryRuns', 'git')).rejects.toThrow('shutting down')
    workers[0].emit('exit', 0)
    await Promise.all([draining, pending])
    expect(finished).toHaveBeenCalledOnce()
  })
})
