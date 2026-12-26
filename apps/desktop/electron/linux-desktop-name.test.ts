import { expect, it } from 'vitest'

import { withoutOwnDesktopName } from './linux-desktop-name'
import { runGatewayEnsure } from './local-gateway'

const NAME = 'com.nousresearch.hermes.desktop'

it('starts a browser without our desktop name and puts it back, nested or throwing', () => {
  const env: NodeJS.ProcessEnv = { CHROME_DESKTOP: NAME }
  const seen: (string | undefined)[] = []

  const open = () => {
    seen.push(env.CHROME_DESKTOP)
  }

  const fail = () => {
    open()
    throw new Error('no handler')
  }

  withoutOwnDesktopName(() => {
    withoutOwnDesktopName(open, env)
    open()
  }, env)
  expect(() => withoutOwnDesktopName(fail, env)).toThrow('no handler')

  expect(seen).toEqual([undefined, undefined, undefined])
  expect(env.CHROME_DESKTOP).toBe(NAME)
})

it('starts the gateway without our desktop name, so a browser the agent opens does not inherit it', async () => {
  const backend = { args: ['-p', 'String(process.env.CHROME_DESKTOP)'], command: process.execPath, env: {} }
  const { stdout } = await runGatewayEnsure(backend, process.cwd(), process.cwd(), {
    ...process.env,
    CHROME_DESKTOP: NAME
  })

  expect(stdout.trim()).toBe('undefined')
})
