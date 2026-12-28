/**
 * A second machine's update, followed on its row in Settings ▸ Machines: its steps, the restart that
 * cuts the connection, a window reload in the middle, and how it ended. The app and both backends are
 * real; only the remote's update routes are scripted (./scripted-update-proxy.ts), so nothing updates.
 */

import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import {
  appLogTail,
  coreAppEnv,
  createCoreSandbox,
  launchCoreApp,
  waitForInteractive,
  writeProviderHome
} from './harness'
import { startScriptedProvider } from './provider'
import { startRemoteBackend } from './remote-helpers'
import { startUpdateProxy } from './scripted-update-proxy'

const MACHINE = 'Homelab'

// Two real backends, a reload, and a watch that has to outlast a failed poll.
test.setTimeout(300_000)

function writeConnections(userDataDir: string, url: string, token: string): void {
  fs.writeFileSync(
    path.join(userDataDir, 'connections.json'),
    JSON.stringify({
      connections: [
        { id: 'local', kind: 'local', label: 'This device' },
        {
          authMode: 'token',
          id: 'homelab',
          kind: 'remote',
          label: MACHINE,
          token: { encoding: 'plain', value: token },
          url
        }
      ],
      lastUsed: 'local',
      launchMode: 'primary',
      primary: 'local',
      version: 2
    }),
    { encoding: 'utf8', mode: 0o600 }
  )
}

async function openSettings(page: Page, tab: string): Promise<void> {
  await page.evaluate(to => {
    window.location.hash = `#/settings?tab=${to}`
  }, tab)
}

test('a machine’s update is followed on its row through a restart, a reload and a failure', async () => {
  const provider = await startScriptedProvider()
  const remoteBox = createCoreSandbox('machine-update-remote')
  const clientBox = createCoreSandbox('machine-update-client')
  writeProviderHome(clientBox.hermesHome, provider.url)
  writeProviderHome(remoteBox.hermesHome, provider.url)
  const remote = await startRemoteBackend(remoteBox)
  const machine = await startUpdateProxy(remote.url)
  writeConnections(clientBox.userDataDir, machine.url, remote.token)
  const { app, page } = await launchCoreApp(coreAppEnv(clientBox))

  const row = page.locator('[data-slot="settings-row"]').filter({ hasText: MACHINE })
  const button = (name: string) => row.getByRole('button', { exact: true, name: `${name}: ${MACHINE}` })

  const start = async (name: string) => {
    await button(name).click()
    await page.getByRole('dialog').getByRole('button', { exact: true, name: 'Update' }).click()
  }

  try {
    await waitForInteractive(app, page)
    // A machine is asked for its version without being opened only when the user says so.
    await openSettings(page, 'about')
    await page.getByRole('button', { exact: true, name: 'Check for updates' }).click()
    await expect(row).toContainText('v1.0.4 → v1.1.1')
    await openSettings(page, 'gateway')

    await test.step('starts once and shows its steps', async () => {
      await start('Update')
      await expect(row).toContainText('Getting ready… step 1 of 5')
      await expect(button('Updating')).toHaveAttribute('aria-disabled', 'true')

      machine.script.ended = ['snapshot', 'apply', 'deps']
      await expect(row).toContainText('Building… step 4 of 5')
      expect(machine.starts()).toBe(1)
    })

    await test.step('losing contact is not a failure', async () => {
      machine.drop()
      const until = Date.now() + 25_000

      // A bounded watch, longer than the 20 s the app gives a machine to answer: a poll fails in it.
      while (Date.now() < until) {
        expect(await row.textContent()).toContain('Building… step 4 of 5')
        await page.waitForTimeout(250)
      }

      await expect(page.getByText('Update failed')).toHaveCount(0)
    })

    await test.step('a reload picks it up again without starting another', async () => {
      await page.reload()
      await openSettings(page, 'gateway')
      await expect(row).toContainText('step 4 of 5', { timeout: 120_000 })
    })

    await test.step('ends on the new version', async () => {
      Object.assign(machine.script, {
        current: '1.1.1',
        ended: ['snapshot', 'apply', 'deps', 'build', 'restart'],
        outcome: 'success',
        target: null
      })
      machine.restore()
      await expect(row).toContainText('Updated to v1.1.1')
      await expect(button('Update')).toHaveCount(0)
      expect(machine.starts()).toBe(1)
    })

    await test.step('a failure says why and offers Retry', async () => {
      Object.assign(machine.script, { ended: [], outcome: 'running', target: '1.1.2' })
      await openSettings(page, 'about')
      await page.getByRole('button', { exact: true, name: 'Check for updates' }).click()
      await expect(row).toContainText('v1.1.1 → v1.1.2')
      await openSettings(page, 'gateway')
      await start('Update')
      await expect(row).toContainText('Getting ready…')

      Object.assign(machine.script, { outcome: 'failed', stopReason: 'not enough disk space' })
      await expect(row).toContainText('Update failed: not enough disk space')
      await expect(button('Retry')).toBeVisible()
      expect(machine.starts()).toBe(2)
    })

    expect(machine.refused, 'update routes the script does not know').toEqual([])
  } catch (error) {
    throw new Error(`${(error as Error).message}\n--- app ---\n${appLogTail(app)}`, { cause: error })
  } finally {
    await app.close()
    await machine.close()
    await remote.kill()
    await provider.close()
    clientBox.cleanup()
    remoteBox.cleanup()
  }
})
