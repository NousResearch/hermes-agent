import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { composer, coreAppEnv, recordWebSockets, REPO_ROOT, send, webappLaunchLink, withWebapp } from './harness'

const DEFAULT_MODEL_ID = 'atlas-default-model'
const DEFAULT_MODEL_LABEL = 'Atlas Default Model'
const RESEARCH_MODEL_ID = 'beacon-research-model'
const RESEARCH_MODEL_LABEL = 'Beacon Research Model'

function profileConfigYaml(providerUrl: string, modelId: string): string {
  return `model:
  default: ${modelId}
  provider: mock
providers:
  mock:
    api: ${providerUrl}/v1
    name: Mock
    api_mode: chat_completions
    key_env: MOCK_API_KEY
    models:
      ${modelId}: {}
    context_length: 64000
auxiliary:
  title_generation:
    enabled: false
approvals:
  mode: "off"
telemetry:
  shared_metrics:
    enabled: false
    offer_version: 2
`
}

function setDefaultProfileModel(homeDir: string, modelId: string): void {
  const configPath = path.join(homeDir, 'config.yaml')
  const updated = fs.readFileSync(configPath, 'utf8').replaceAll('mock-model', modelId)
  fs.writeFileSync(configPath, `${updated}\ntelemetry:\n  shared_metrics:\n    enabled: false\n    offer_version: 2\n`)
}

function writeProfileWithModel(homeDir: string, providerUrl: string, modelId: string): void {
  fs.mkdirSync(homeDir, { recursive: true })
  fs.writeFileSync(path.join(homeDir, 'config.yaml'), profileConfigYaml(providerUrl, modelId))
  fs.writeFileSync(path.join(homeDir, '.env'), 'MOCK_API_KEY=core-e2e-key\n')
}

function seedProfileProject(
  sandbox: Parameters<typeof coreAppEnv>[0],
  profileHome: string,
  name: string,
  folder: string
): void {
  fs.mkdirSync(folder, { recursive: true })
  const script = `
import os
from pathlib import Path
from hermes_constants import set_hermes_home_override, reset_hermes_home_override
from hermes_cli import projects_db as pdb

token = set_hermes_home_override(Path(os.environ["SEED_PROFILE_HOME"]))
try:
    with pdb.connect_closing() as conn:
        pdb.create_project(conn, name=os.environ["SEED_NAME"], folders=[os.environ["SEED_FOLDER"]])
finally:
    reset_hermes_home_override(token)
`
  execFileSync(process.env.HERMES_E2E_PYTHON || 'python3', ['-c', script], {
    cwd: REPO_ROOT,
    encoding: 'utf8',
    env: {
      ...coreAppEnv(sandbox),
      SEED_FOLDER: folder,
      SEED_NAME: name,
      SEED_PROFILE_HOME: profileHome
    },
    timeout: 60_000
  })
}

test('New chat in another agent’s folder-backed project updates the composer model in both directions', async () => {
  await withWebapp('project-owner-model', async (sandbox, provider, browser) => {
    const researchHome = path.join(sandbox.hermesHome, 'profiles', 'research')
    setDefaultProfileModel(sandbox.hermesHome, DEFAULT_MODEL_ID)
    writeProfileWithModel(researchHome, provider.url, RESEARCH_MODEL_ID)

    seedUiPreferences(
      sandbox.hermesHome,
      {
        ...DISCOVERY_SPLASHES_SEEN,
        'hermes-desktop-mode-v1': 'dark',
        'hermes-desktop-tips-enabled-v1': 'false',
        'hermes.desktop.guidance.v1': JSON.stringify({
          firstTimeSplash: 'seen',
          renameSplash: 'not_applicable',
          usageStatsOffer: 'cleared'
        })
      },
      { overwrite: true }
    )

    const atlasDir = path.join(sandbox.root, 'atlas-repo')
    const beaconDir = path.join(sandbox.root, 'beacon-repo')
    seedProfileProject(sandbox, sandbox.hermesHome, 'Atlas App', atlasDir)
    seedProfileProject(sandbox, researchHome, 'Beacon Lab', beaconDir)

    const context = await browser.newContext({ viewport: { width: 1280, height: 860 } })

    try {
      const page = await context.newPage()
      const ws = recordWebSockets(page)
      await page.goto(webappLaunchLink(sandbox))
      await expect(composer(page)).toBeVisible({ timeout: 120_000 })

      const pill = page.getByTestId('model-pill')
      await expect(pill).toContainText(DEFAULT_MODEL_LABEL, { timeout: 60_000 })

      const beaconRow = page.locator('[data-slot="portal-project-row"]').filter({ hasText: 'Beacon Lab' }).first()
      const atlasRow = page.locator('[data-slot="portal-project-row"]').filter({ hasText: 'Atlas App' }).first()
      await expect(beaconRow).toBeVisible({ timeout: 60_000 })
      await expect(atlasRow).toBeVisible({ timeout: 60_000 })

      // Direction 1: default -> research folder-backed project without activating research first.
      await beaconRow.hover()
      await page.getByRole('button', { name: 'New chat in Beacon Lab', exact: true }).click()
      await expect(pill).toContainText(RESEARCH_MODEL_LABEL, { timeout: 30_000 })

      // Direction 2: research (riding sharedPrimary) -> default folder-backed project.
      await atlasRow.hover()
      await page.getByRole('button', { name: 'New chat in Atlas App', exact: true }).click()
      await expect(pill).toContainText(DEFAULT_MODEL_LABEL, { timeout: 30_000 })

      // Submit on Atlas App and confirm session.create + provider wire use default's model, not research's.
      const marker = 'U1-atlas404'
      provider.script(marker, [{ text: ['Atlas reply ok'] }])
      await send(page, `${marker} ping`, 'Enter', ws)
      await expect(page.getByText('Atlas reply ok').first()).toBeVisible({ timeout: 60_000 })

      const createFrames = ws.sent.filter(frame => frame.method === 'session.create')
      expect(createFrames.length).toBeGreaterThanOrEqual(1)
      const lastCreate = createFrames[createFrames.length - 1]
      expect(lastCreate.params?.profile).toBe('default')
      expect(lastCreate.params?.model).not.toBe(RESEARCH_MODEL_ID)

      const completion = provider.completions.find(entry => entry.marker === marker)
      expect(completion?.body?.model).toBe(DEFAULT_MODEL_ID)
    } finally {
      await context.close()
    }
  })
})
