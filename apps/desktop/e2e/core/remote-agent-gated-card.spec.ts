/**
 * Another machine's agent waits behind an "Open agent" card that names it and its machine. An
 * unbroken 64-character display name was that card's min-content width: the title grew past the
 * card and pushed "Open agent" out of it on a narrow window.
 *
 * Real app, real local backend, real second `hermes serve` registered as a remote connection
 * whose agent carries the long display name; measured at a narrow and a wide window.
 */

import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import { coreAppEnv, createCoreSandbox, launchCoreApp, waitForInteractive, writeProviderHome } from './harness'
import { startScriptedProvider } from './provider'
import { startRemoteBackend } from './remote-helpers'

const REMOTE_ID = 'linuxhost'
const LONG_NAME = 'A'.repeat(64)

function writeConnectionsRegistry(userDataDir: string, url: string, token: string): void {
  fs.writeFileSync(
    path.join(userDataDir, 'connections.json'),
    JSON.stringify({
      version: 2,
      primary: 'local',
      launchMode: 'primary',
      lastUsed: 'local',
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        {
          id: REMOTE_ID,
          kind: 'remote',
          label: 'Linux host',
          url,
          authMode: 'token',
          token: { encoding: 'plain', value: token }
        }
      ]
    }),
    { encoding: 'utf8', mode: 0o600 }
  )
}

/** The card, its content column and its button, as painted. */
function cardGeometry(page: Page) {
  return page.evaluate(() => {
    const rect = (el: Element | null | undefined) => {
      const box = el?.getBoundingClientRect()

      return box ? { left: box.left, right: box.right } : null
    }

    const card = document.querySelector('[data-slot="empty-state"]')

    return {
      button: rect(card?.querySelector('[data-slot="empty-state-action"] button')),
      card: rect(card),
      title: rect(card?.querySelector('[data-slot="empty-state-title"]'))
    }
  })
}

test("a long display name keeps another machine's agent card and its Open agent button in place", async () => {
  test.setTimeout(240_000)
  const provider = await startScriptedProvider()
  const clientBox = createCoreSandbox('gated-card-client')
  const remoteBox = createCoreSandbox('gated-card-remote')
  writeProviderHome(clientBox.hermesHome, provider.url)
  writeProviderHome(remoteBox.hermesHome, provider.url)
  const research = path.join(remoteBox.hermesHome, 'profiles', 'research')
  fs.mkdirSync(research, { recursive: true })
  fs.writeFileSync(path.join(research, 'config.yaml'), '')
  fs.writeFileSync(path.join(research, 'profile.yaml'), `display_name: ${LONG_NAME}\n`)
  const remote = await startRemoteBackend(remoteBox)
  writeConnectionsRegistry(clientBox.userDataDir, remote.url, remote.token)

  const { app, page } = await launchCoreApp(coreAppEnv(clientBox))

  try {
    await waitForInteractive(app, page)
    await page.evaluate(id => (location.hash = `#/settings?agentProfile=research&connection=${id}`), REMOTE_ID)
    const title = page.locator('[data-slot="empty-state-title"]')
    await expect(title, 'the roster names the remote agent').toContainText(LONG_NAME, { timeout: 120_000 })
    await expect(page.getByRole('button', { name: 'Open agent', exact: true })).toBeVisible()

    for (const width of [640, 1400]) {
      await test.step(`${width}px window`, async () => {
        await app.evaluate(
          ({ BrowserWindow }, w) => BrowserWindow.getAllWindows()[0]?.setBounds({ x: 0, y: 0, width: w, height: 900 }),
          width
        )
        await expect
          .poll(() => page.evaluate(() => window.innerWidth), { message: 'the window resized' })
          .toBe(width)
        const { button, card, title: heading } = await cardGeometry(page)
        expect(card && heading && button, 'card, title and button are painted').toBeTruthy()
        expect(heading!.right, 'the title stays inside the card').toBeLessThanOrEqual(card!.right + 1)
        expect(heading!.left).toBeGreaterThanOrEqual(card!.left - 1)
        expect(button!.right, 'Open agent stays inside the card').toBeLessThanOrEqual(card!.right + 1)
        expect(button!.left).toBeGreaterThanOrEqual(card!.left - 1)
      })
    }
  } finally {
    await app.close().catch(() => undefined)
    await remote.kill()
    await provider.close()
    clientBox.cleanup()
    remoteBox.cleanup()
  }
})
