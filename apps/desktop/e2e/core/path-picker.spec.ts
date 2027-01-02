import { mkdir } from 'node:fs/promises'
import { join } from 'node:path'

import { type ElectronApplication, expect, test } from '@playwright/test'

import { coreAppEnv, createCoreSandbox, launchCoreApp } from './harness'

test('native picker validates defaults before applying the Downloads fallback', async () => {
  const sandbox = createCoreSandbox('path-picker')
  let app: ElectronApplication | undefined

  try {
    const launched = await launchCoreApp(coreAppEnv(sandbox))
    app = launched.app
    const { page } = launched
    const downloads = join(sandbox.root, 'Downloads')
    await mkdir(downloads)
    await app.evaluate(({ app, dialog }, downloadsPath) => {
      app.setPath('downloads', downloadsPath)
      dialog.showOpenDialog = async (...args: unknown[]) => ({
        canceled: false,
        filePaths: [JSON.stringify(args.at(-1))]
      })
    }, downloads)

    await page.waitForFunction(() => Boolean((window as any).hermesDesktop?.selectPaths))

    const dialogs = await page.evaluate(async explicitPath => {
      const options = [
        { fallbackToDownloads: true },
        { defaultPath: { invalid: true }, fallbackToDownloads: true },
        { defaultPath: 42, fallbackToDownloads: true },
        { defaultPath: '   ', fallbackToDownloads: true },
        { defaultPath: explicitPath, fallbackToDownloads: true },
        { defaultPath: { invalid: true } },
        {}
      ]

      const results = []

      for (const option of options) {
        const [serialized] = await (window as any).hermesDesktop.selectPaths(option)

        results.push(JSON.parse(serialized))
      }

      return results
    }, sandbox.root)

    expect(dialogs.map(options => options.defaultPath)).toEqual([
      downloads,
      downloads,
      downloads,
      downloads,
      sandbox.root,
      undefined,
      undefined
    ])
    expect(dialogs.every(options => options.properties.includes('openFile'))).toBe(true)
  } finally {
    await app?.close().catch(() => undefined)
    sandbox.cleanup()
  }
})
