import * as fs from 'node:fs'
import * as path from 'node:path'

import { expect, test } from '@playwright/test'

import { DISCOVERY_SPLASHES_SEEN, seedUiPreferences } from '../ui-preferences-seed'

import { coreAppEnv, createCoreSandbox, launchCoreApp, waitForInteractive } from './harness'

test('an upgrade without the local engine keeps the downloaded model beside Install runtime', async () => {
  const box = createCoreSandbox('local-recovery')
  const model = 'Local-Fixture-7B-Q4_K_M'
  const models = path.join(box.hermesHome, 'models')
  fs.mkdirSync(models, { recursive: true })
  fs.writeFileSync(path.join(models, `${model}.gguf`), 'GGUF')
  fs.writeFileSync(path.join(models, 'other.gguf'), 'GGUF')
  fs.writeFileSync(
    path.join(box.hermesHome, 'config.yaml'),
    `model:\n  provider: llamacpp\n  default: ${model}\nlocal_runtime:\n  enabled: true\n  backend: cpu\n`
  )
  seedUiPreferences(box.hermesHome, DISCOVERY_SPLASHES_SEEN)

  const { app, page } = await launchCoreApp(coreAppEnv(box))

  try {
    await waitForInteractive(app, page)
    await page.evaluate(() => {
      window.location.hash = '#/settings?tab=providers&pview=local'
    })
    await expect(page.getByRole('button', { name: 'Install runtime' })).toBeVisible()
    await expect(page.getByText(model, { exact: true })).toBeVisible()
    await expect(page.getByRole('button', { name: 'Use', exact: true })).toBeDisabled()
    await expect(page.getByRole('button', { name: 'Set up for me' })).toHaveCount(0)
  } finally {
    await app.close().catch(() => undefined)
    box.cleanup()
  }
})
