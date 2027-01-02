import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'

import { renderSync } from '@hermes/ink'
import { createElement } from 'react'
import { expect, it, onTestFinished, vi } from 'vitest'

const secret = 'use sk-proj-' + 'A1b2C3d4'.repeat(5)

// Stands in for the Python helper (its real check: tests/tui_gateway/test_ink_helper_dependencies.py).
const helper = `
const { appendFileSync, readFileSync } = require('node:fs')
if (process.argv[2] !== '--save-prompts') process.exit(2)
for (const prompt of JSON.parse(readFileSync(0, 'utf8')))
  if (!prompt.includes('sk-proj-')) appendFileSync(process.env.HERMES_HOME + '/.hermes_history', '\\n+' + prompt + '\\n')
`

interface Setup {
  attached?: string
  canonical?: boolean
  dashboard?: boolean
  hangs?: boolean
}

// The hook over a fresh home, with a gateway that saves like the real one, refuses `secret`, is down, or hangs.
async function compose({ attached = '', canonical = true, dashboard = false, hangs = false }: Setup = {}) {
  const home = mkdtempSync(join(tmpdir(), 'hermes-history-'))
  const scripts = join(home, 'ui-tui', 'scripts')
  mkdirSync(scripts, { recursive: true })
  writeFileSync(join(scripts, 'gateway_bootstrap.py'), helper)
  vi.stubEnv('HERMES_HOME', home)
  vi.stubEnv('HERMES_PYTHON', process.execPath)
  vi.stubEnv('HERMES_PYTHON_SRC_ROOT', home)
  vi.stubEnv('HERMES_TUI_DASHBOARD', dashboard ? '1' : '')
  vi.stubEnv('HERMES_TUI_GATEWAY_URL', attached)
  vi.resetModules() // the home is read at import
  onTestFinished(() => {
    vi.unstubAllEnvs()
    rmSync(home, { force: true, maxRetries: 5, recursive: true })
  })

  const { load } = await import('@hermes/shared/prompt-history')
  const { useInputHistory } = await import('../hooks/useInputHistory.js')
  const { deferExitForClose } = await import('../app/useMainApp.js')
  const asked: string[] = []

  const request = async (_method: string, { text }: { text: string }) => {
    asked.push(text)

    if (hangs) {
      return new Promise(() => undefined)
    }

    if (text.endsWith('while the gateway was down')) {
      throw new Error('gateway disconnected')
    }

    return { ok: true, remembered: text !== secret }
  }

  let push!: (line: string) => void

  const Composer = () => {
    push = useInputHistory({ request } as never).pushHistory

    return null
  }

  renderSync(createElement(Composer), { patchConsole: false }).unmount()

  // Quitting right after a submit still saves it. False when nothing held the exit back.
  const quit = () =>
    new Promise<boolean>(exit => {
      const state = { close: async () => undefined, flight: false }

      if (!deferExitForClose({ isCanonical: canonical }, state, () => exit(true))) {
        exit(false)
      }
    })

  const file = join(home, '.hermes_history')

  return {
    asked,
    load,
    push,
    quit,
    written: () => (existsSync(file) ? readFileSync(file, 'utf8').match(/^\+.*$/gm) : null)
  }
}

it('leaves saving to the gateway on this machine, and saves with the same check what it could not take', async () => {
  const { asked, load, push, quit, written } = await compose()
  const prompts = ['fix the tests', secret, 'sent while the gateway was down', `${secret} while the gateway was down`]

  prompts.forEach(push)
  await quit()
  await vi.waitFor(() => expect(written()).toEqual(['+sent while the gateway was down']), 5000)
  expect(asked).toEqual(prompts)
  expect(load()).toEqual(asked) // a cleared draft that only looks like a credential must come back with Up
})

// Canonical: a gateway that hangs. Not yet: one that never finished starting.
it.each([true, false])(
  'quitting on a gateway that hangs saves every ordinary prompt (attached: %s)',
  async canonical => {
    const { push, quit, written } = await compose({ canonical, hangs: true })

    for (const prompt of ['a cleared draft', secret, 'the last prompt']) {
      push(prompt)
    }

    const started = performance.now()

    expect(await quit()).toBe(true)
    expect(performance.now() - started).toBeLessThan(2000) // the exit limit is 1500 ms
    await vi.waitFor(() => expect(written()).toEqual(['+a cleared draft', '+the last prompt']), 5000)
  }
)

it('quits at once when nothing is left to save', async () => {
  const { quit } = await compose({ canonical: false })

  expect(await quit()).toBe(false)
})

it('has the dashboard check the prompts of its own chat', async () => {
  const { asked, push, quit, written } = await compose({ attached: 'ws://127.0.0.1:9123/api/ws', dashboard: true })

  push(secret)
  await quit()
  expect(asked).toEqual([secret])
  expect(written()).toBeNull()
})

it('sends no draft to a gateway that may be another machine', async () => {
  const { asked, push, written } = await compose({ attached: 'wss://box.example/api/ws' })

  push('an unsent draft')
  expect(asked).toEqual([])
  expect(written()).toEqual(['+an unsent draft'])
})
