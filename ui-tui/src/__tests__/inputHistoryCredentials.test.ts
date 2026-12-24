import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { expect, it, onTestFinished, vi } from 'vitest'

it('saves only the prompts the gateway keeps, and still recalls the others in this session', async () => {
  const home = mkdtempSync(join(tmpdir(), 'hermes-history-'))
  const file = join(home, '.hermes_history')
  vi.stubEnv('HERMES_HOME', home)
  vi.resetModules() // the home is read at import
  onTestFinished(() => {
    vi.unstubAllEnvs()
    rmSync(home, { force: true, recursive: true })
  })

  const { append, load } = await import('@hermes/shared/prompt-history')
  const { deferExitForClose } = await import('../app/useMainApp.js')
  const secret = 'use sk-proj-' + 'A1b2C3d4'.repeat(5)
  const asked: string[] = []

  // The gateway's verdict for each prompt: kept, refused, or no answer (an older or unreachable gateway).
  const owner = async (text: string) => {
    asked.push(text)

    if (text === 'unjudged prompt') {
      throw new Error('unknown method: prompt.history.add')
    }

    return text !== secret
  }

  void append('fix the tests', owner)
  void append(secret, owner)
  void append('unjudged prompt', owner)
  void append('ship it', owner)
  // Quitting right after a submit still saves it: exit waits for the queue.
  await new Promise<void>(exit =>
    deferExitForClose({ isCanonical: true }, { close: async () => undefined, flight: false }, exit)
  )

  expect(asked).toEqual(['fix the tests', secret, 'unjudged prompt', 'ship it'])
  expect(existsSync(file) && readFileSync(file, 'utf8').match(/^\+.*$/gm)).toEqual(['+fix the tests', '+ship it'])
  expect(load()).toEqual(asked) // a cleared draft that only looks like a credential must come back with Up
})
