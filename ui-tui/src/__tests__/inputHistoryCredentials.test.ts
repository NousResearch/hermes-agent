import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { renderSync } from '@hermes/ink'
import { createElement } from 'react'
import { expect, it, onTestFinished, vi } from 'vitest'

const secret = 'use sk-proj-' + 'A1b2C3d4'.repeat(5)

// The hook over a fresh home, with a gateway that saves like the real one, refuses `secret`, or is down.
async function compose(attached: string) {
  const home = mkdtempSync(join(tmpdir(), 'hermes-history-'))
  vi.stubEnv('HERMES_HOME', home)
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', attached)
  vi.resetModules() // the home is read at import
  onTestFinished(() => {
    vi.unstubAllEnvs()
    rmSync(home, { force: true, recursive: true })
  })

  const { load } = await import('@hermes/shared/prompt-history')
  const { useInputHistory } = await import('../hooks/useInputHistory.js')
  const { deferExitForClose } = await import('../app/useMainApp.js')
  const asked: string[] = []

  const request = async (_method: string, { text }: { text: string }) => {
    asked.push(text)

    if (text === 'sent while the gateway was down') {
      throw new Error('gateway disconnected')
    }

    return { ok: true, remembered: text !== secret }
  }

  let push!: (line: string) => void

  const Composer = () => {
    push = useInputHistory({ isCanonical: true, request } as never).pushHistory

    return null
  }

  renderSync(createElement(Composer), { patchConsole: false }).unmount()

  // Quitting right after a submit still saves it: exit waits for the queue.
  const quit = () =>
    new Promise<void>(exit =>
      deferExitForClose({ isCanonical: true }, { close: async () => undefined, flight: false }, exit)
    )

  const file = join(home, '.hermes_history')

  return { asked, load, push, quit, written: () => (existsSync(file) ? readFileSync(file, 'utf8').match(/^\+.*$/gm) : null) }
}

it('leaves saving to the gateway on this machine, and writes only what it could not take', async () => {
  const { asked, load, push, quit, written } = await compose('')

  for (const prompt of ['fix the tests', secret, 'sent while the gateway was down']) {
    push(prompt)
  }

  await quit()
  expect(asked).toEqual(['fix the tests', secret, 'sent while the gateway was down'])
  expect(written()).toEqual(['+sent while the gateway was down'])
  expect(load()).toEqual(asked) // a cleared draft that only looks like a credential must come back with Up
})

it('sends no draft to a gateway that may be another machine', async () => {
  const { asked, push, written } = await compose('wss://box.example/api/ws')

  push('an unsent draft')
  expect(asked).toEqual([])
  expect(written()).toEqual(['+an unsent draft'])
})
