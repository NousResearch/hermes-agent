// Opening a ControlMaster is check-then-dial: two connections that hash to the
// same ControlPath and open together each find no live master and each run
// `ssh -M -N -f`. OpenSSH gives the socket to one; the other prints
// "ControlSocket already exists, disabling multiplexing" and stays connected as
// a plain `-N` session — no socket to attach to, no ControlPersist timer to
// expire it — so it holds an sshd session on the remote until this machine
// reboots. Enough of them exhaust the remote's connection limit (#181416).
// These pin the per-ControlPath queue that makes the second opener wait for the
// first one's master instead of racing it.

import assert from 'node:assert/strict'
import { EventEmitter } from 'node:events'
import { setTimeout as waitTick } from 'node:timers/promises'

import { test } from 'vitest'

import { SshConnection } from './ssh-connection'
import { createControlMasterHolders } from './ssh-control-master-holders'

interface FakeChild extends EventEmitter {
  stdout: EventEmitter
  stderr: EventEmitter
  kill: () => void
  finish: (exitCode?: number, noise?: string) => void
}

function fakeChild({ hang = false, code = 0, stderr = '' }: { hang?: boolean; code?: number; stderr?: string } = {}): FakeChild {
  const child = new EventEmitter() as FakeChild
  child.stdout = new EventEmitter()
  child.stderr = new EventEmitter()
  child.kill = () => {
    // runSsh SIGKILLs on timeout/abort; the scripted child just stops caring.
  }
  child.finish = (exitCode = code, noise = stderr) => {
    if (noise) {
      child.stderr.emit('data', Buffer.from(noise))
    }

    child.emit('close', exitCode, null)
  }

  if (!hang) {
    process.nextTick(() => child.finish())
  }

  return child
}

// Answers every ssh invocation from `script`; `hang` leaves the child open for
// the test to settle by hand.
function scriptedSpawn(script: (args: string[]) => { code?: number; stderr?: string; hang?: boolean }) {
  return (_cmd: string, args: string[]) => fakeChild(script(args))
}

// Let spawned work run: several macrotask turns drain the spawn → close → await
// chain of an opener that is not serialised behind another one.
async function drainTurns(count = 10) {
  for (let i = 0; i < count; i += 1) {
    await waitTick(0)
  }
}

function muxOptions(spawnFn: unknown) {
  return { spawnFn, mux: true, controlDir: '/tmp/d', controlMasterHolders: createControlMasterHolders() }
}

test('concurrent open() on one ControlPath dials a single master', async () => {
  let masterUp = false
  let masters = 0

  const spawnFn = scriptedSpawn(args => {
    if (args.includes('check')) {
      return masterUp ? { code: 0 } : { code: 255, stderr: 'no control path' }
    }

    if (args.includes('-M')) {
      masters += 1
      masterUp = true
    }

    return { code: 0 }
  })

  const opts = muxOptions(spawnFn)
  const first = new SshConnection({ host: 'box', user: 'me' }, opts)
  const second = new SshConnection({ host: 'box', user: 'me' }, opts)
  assert.equal(first.controlPath, second.controlPath)

  await Promise.all([first.open(), second.open()])
  assert.equal(masters, 1, 'the second opener attaches to the master the first one dialed')
})

test('a failed open() does not block the next opener of the same ControlPath', async () => {
  let attempt = 0

  const spawnFn = scriptedSpawn(args => {
    if (args.includes('check')) {
      return { code: 255, stderr: 'no control path' }
    }

    attempt += 1

    return attempt === 1 ? { code: 255, stderr: 'Connection refused' } : { code: 0 }
  })

  const opts = muxOptions(spawnFn)
  const first = new SshConnection({ host: 'box', user: 'me' }, opts)
  const second = new SshConnection({ host: 'box', user: 'me' }, opts)
  const results = await Promise.allSettled([first.open(), second.open()])

  assert.deepEqual(
    results.map((result) => result.status),
    ['rejected', 'fulfilled'],
    'the failed turn releases the path, so the next opener dials cleanly'
  )
})

test('a waiter cancelled in the queue never dials and leaves the path free', async () => {
  // A superseded bootstrap attempt cancels its open: it must not dial behind the
  // opener it waits for, and must not leave the ControlPath locked afterwards.
  let masterUp = false
  let masters = 0
  const held: FakeChild[] = []

  const spawnFn = scriptedSpawn(args => {
    if (!args.includes('-M')) {
      return args.includes('check') && !masterUp ? { code: 255, stderr: 'no control path' } : { code: 0 }
    }

    masters += 1

    return { hang: true }
  })
  const spawn = (cmd: string, args: string[]) => {
    const child = spawnFn(cmd, args)

    if (args.includes('-M')) {
      held.push(child)
    }

    return child
  }

  const opts = muxOptions(spawn)
  const first = new SshConnection({ host: 'box', user: 'me' }, opts)
  const second = new SshConnection({ host: 'box', user: 'me' }, opts)

  const opening = first.open()
  await drainTurns()
  assert.equal(masters, 1, 'the first opener dialed')

  const controller = new AbortController()
  const queued = second.open({ signal: controller.signal })
  await drainTurns()
  controller.abort()
  assert.equal(held.length, 1, 'the cancelled waiter never dials a master of its own')

  held[0].finish(0)
  masterUp = true

  const results = await Promise.allSettled([opening, queued])
  assert.deepEqual(
    results.map((result) => result.status),
    ['fulfilled', 'rejected']
  )
  assert.equal((results[1] as PromiseRejectedResult).reason.kind, 'superseded')

  const third = new SshConnection({ host: 'box', user: 'me' }, opts)
  await third.open()
  assert.equal(masters, 1, 'the cancelled turn releases the path; the next opener attaches')
})
