import type * as ChildProcessAPI from 'node:child_process'
import { EventEmitter } from 'node:events'
import { PassThrough } from 'node:stream'

import { afterEach, expect, test, vi } from 'vitest'

import {
  closeGatewayTicketBridges,
  createGatewayTicketResolver,
  hasTicketWorkers,
  holdGatewayTicketBridges,
  releaseGatewayTicketBridges,
  ticketRuntimeFor
} from './local-gateway-python'
import { WORKER_EXIT_MS } from './worker-exit'

const spawn = vi.hoisted(() => vi.fn())
vi.mock('node:child_process', async importOriginal => ({
  ...(await importOriginal<typeof ChildProcessAPI>()),
  spawn
}))

const command = { command: 'fixture-launcher', kind: 'command', root: process.cwd() }
const endpoint = { profile_id: 'profile', instance_id: 'owner', runtime_protocol: 1 }

afterEach(() => {
  closeGatewayTicketBridges()
  releaseGatewayTicketBridges()
  spawn.mockReset()
  vi.useRealTimers()
})

test.each(['held', 'released', 'replaced'])('a late backend cannot launch after it is %s', async phase => {
  const delayed = Promise.withResolvers<typeof command>()
  const resolveBackend = vi.fn(() => delayed.promise)
  const mint = createGatewayTicketResolver(resolveBackend, () => command.root)
  const pending = mint(endpoint, 'interactive')

  if (phase === 'replaced') {
    closeGatewayTicketBridges()
  } else {
    await holdGatewayTicketBridges()
    if (phase === 'released') {
      releaseGatewayTicketBridges()
    }
  }

  // Distinguish the new handoff from falling back to the old launcher.
  mint.reuse({ command: null, kind: 'unavailable' })
  delayed.resolve(command)
  await expect(pending).rejects.toThrow('runtime changed')
  releaseGatewayTicketBridges()
  await expect(mint(endpoint, 'interactive')).rejects.toThrow('requires the installed Hermes Python runtime')
  expect(resolveBackend).toHaveBeenCalledOnce()
  expect(spawn).not.toHaveBeenCalled()
})

test('retirement joins launcher close even when the request failed before the process exited', async () => {
  vi.useFakeTimers()
  const child = Object.assign(new EventEmitter(), { stdout: new PassThrough(), kill: vi.fn() })
  spawn.mockReturnValue(child)
  const pending = ticketRuntimeFor(command)
  expect(spawn).toHaveBeenCalledOnce()
  expect(hasTicketWorkers()).toBe(true)
  const finished = vi.fn()
  const retiring = holdGatewayTicketBridges().then(finished)
  try {
    child.emit('error', new Error('launcher failed'))
    await expect(pending).rejects.toThrow('launcher failed')
    await expect(ticketRuntimeFor(command)).rejects.toThrow('stopped for an update')
    expect(spawn).toHaveBeenCalledOnce()
    await vi.advanceTimersByTimeAsync(12_000)
    expect(finished).not.toHaveBeenCalled()
    expect(hasTicketWorkers()).toBe(true)
  } finally {
    child.emit('close', 1)
    await retiring
  }
  expect(finished).toHaveBeenCalledOnce()
  expect(hasTicketWorkers()).toBe(false)
})

test('an unresponsive launcher blocks the update only until the shutdown deadline', async () => {
  vi.useFakeTimers()
  const child = Object.assign(new EventEmitter(), { stdout: new PassThrough(), kill: vi.fn() })
  spawn.mockReturnValue(child)
  const pending = expect(ticketRuntimeFor(command)).rejects.toThrow('launcher exited')
  try {
    const finished = expect(holdGatewayTicketBridges()).rejects.toThrow('launcher failed to stop')
    await vi.advanceTimersByTimeAsync(WORKER_EXIT_MS)
    await finished
    expect(child.kill).toHaveBeenCalledWith('SIGKILL')
    expect(hasTicketWorkers()).toBe(true)
  } finally {
    child.emit('close', 1)
    await pending
  }
})

test('a timed out launcher cannot return an earlier valid command on a late clean exit', async () => {
  vi.useFakeTimers()
  const child = Object.assign(new EventEmitter(), { stdout: new PassThrough(), kill: vi.fn() })
  spawn.mockReturnValue(child)
  const pending = expect(ticketRuntimeFor(command)).rejects.toThrow('launcher')
  child.stdout.write(JSON.stringify([process.execPath]))
  await vi.advanceTimersByTimeAsync(30_000)
  expect(child.stdout.destroyed).toBe(true)
  child.emit('close', 0)
  await pending
  await holdGatewayTicketBridges()
  expect(hasTicketWorkers()).toBe(false)
})
