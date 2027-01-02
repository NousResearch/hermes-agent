import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, type Page, test } from '@playwright/test'

import {
  composer,
  coreAppEnv,
  type CoreSandbox,
  createCoreSandbox,
  freePort,
  hermesCli,
  REPO_ROOT,
  sandboxProcesses,
  webappLaunchLink,
  withWebapp,
  writeProviderHome
} from './harness'
import { uniquePng } from './remote-helpers'

function seedPhoto(home: string, tag: string): string {
  const png = uniquePng(tag)
  fs.mkdirSync(path.join(home, 'assets'), { recursive: true })
  fs.writeFileSync(path.join(home, 'assets', 'avatar.png'), png)
  fs.writeFileSync(path.join(home, 'profile.yaml'), 'ui_meta:\n  hermes-bots:\n    imageKind: photo\n')

  return `data:image/png;base64,${png.toString('base64')}`
}

async function connectRemote(hub: CoreSandbox, remote: CoreSandbox): Promise<string> {
  const port = await freePort()
  fs.appendFileSync(path.join(remote.hermesHome, 'config.yaml'), `\nwebapp:\n  enabled: true\n  port: ${port}\n`)
  const started = hermesCli(remote, ['webapp', '--no-open', '--skip-build'])
  expect(started.code, started.output).toBe(0)

  return execFileSync(
    process.env.HERMES_E2E_PYTHON || 'python3',
    [
      '-c',
      'import sys, json\nfrom hermes_cli.gateway_connections import save_connection\n' +
        "print(save_connection(json.load(sys.stdin))[0]['id'])"
    ],
    {
      cwd: REPO_ROOT,
      env: coreAppEnv(hub),
      encoding: 'utf8',
      input: JSON.stringify({
        authMode: 'token',
        kind: 'remote',
        label: 'Studio',
        url: `http://127.0.0.1:${port}`,
        token: fs.readFileSync(path.join(remote.hermesHome, 'webapp', 'session-token'), 'utf8').trim()
      })
    }
  ).trim()
}

const agent = (page: Page, name: string) => page.getByRole('group', { name, exact: true })

test('a fresh browser shows the photos of agents on machines it has not opened', async () => {
  await withWebapp('remote-avatars', async (hub, provider, browser) => {
    const remote = createCoreSandbox('remote-avatars-studio')

    try {
      const hubResearch = path.join(hub.hermesHome, 'profiles', 'research')
      const remoteResearch = path.join(remote.hermesHome, 'profiles', 'research')
      writeProviderHome(hubResearch, provider.url)
      writeProviderHome(remote.hermesHome, provider.url)
      writeProviderHome(remoteResearch, provider.url)

      const photos = {
        'Hermes · This device': seedPhoto(hub.hermesHome, 'hub'),
        'research · This device': seedPhoto(hubResearch, 'hub-research'),
        'research · Studio': seedPhoto(remoteResearch, 'studio-research')
      }
      const id = await connectRemote(hub, remote)

      const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })
      const page = await context.newPage()
      const expectPhotos = async () => {
        for (const [name, photo] of Object.entries(photos)) {
          await expect(agent(page, name).locator('[data-slot="agent-heading"] img')).toHaveAttribute('src', photo, {
            timeout: 45_000
          })
        }
      }

      await page.goto(webappLaunchLink(hub))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(agent(page, 'Hermes · This device').locator('[data-active-agent]')).toBeVisible({
        timeout: 45_000
      })
      await expectPhotos()

      await page.evaluate(connection => {
        location.hash = `#/?connection=${connection}&profile=research`
      }, id)
      await expect(agent(page, 'research · Studio').locator('[data-active-agent]')).toBeVisible({ timeout: 45_000 })
      await page.reload()
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })
      await expect(agent(page, 'research · Studio').locator('[data-active-agent]')).toBeVisible({ timeout: 45_000 })
      await expectPhotos()
    } finally {
      for (const proc of sandboxProcesses(remote)) {
        try {
          process.kill(proc.pid, 'SIGKILL')
        } catch {
          /* already gone */
        }
      }
      remote.cleanup()
    }
  })
})
