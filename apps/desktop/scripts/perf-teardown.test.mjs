import { spawn } from 'node:child_process'

import { describe, expect, it } from 'vitest'

import { killSurvivors } from './perf/lib/launch.mjs'

const exited = child => new Promise(resolve => child.on('exit', (code, signal) => resolve(signal ?? code)))
const started = child => new Promise(resolve => child.stdout.once('data', resolve))

describe.skipIf(process.platform === 'win32')('perf teardown', () => {
  // Electron's quit guard holds a SIGTERM while a chat is mid-turn; a child that traps SIGTERM stands in.
  it('kills a child still running after the grace, and leaves one that obeyed SIGTERM to that signal', async () => {
    const held = spawn('sh', ['-c', 'trap "" TERM; echo up; while :; do sleep 0.05; done'])
    const polite = spawn('sh', ['-c', 'echo up; exec sleep 30'])

    try {
      await Promise.all([started(held), started(polite)])
      const exits = Promise.all([exited(held), exited(polite)])
      held.kill('SIGTERM')
      polite.kill('SIGTERM')
      killSurvivors([held, polite], 600)

      expect(await exits).toEqual(['SIGKILL', 'SIGTERM'])
    } finally {
      held.kill('SIGKILL')
      polite.kill('SIGKILL')
    }
  }, 10000)
})
