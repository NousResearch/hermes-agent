import { expect, it, vi } from 'vitest'

import { createAppInstallerStrategy } from './app-installer-client'

vi.mock('../appinstaller-checker', async importOriginal => {
  const { runAppInstallerChecker } = await importOriginal<typeof import('../appinstaller-checker')>()

  return {
    runAppInstallerChecker: (python: string, module: string, options: Parameters<typeof runAppInstallerChecker>[2]) =>
      runAppInstallerChecker(python, module, {
        ...options,
        execFileImpl: (_file, _args, _options, callback) => {
          setTimeout(() => callback(null, '{"available":false}', ''), 30_000)

          return { kill: vi.fn() }
        }
      })
  }
})

it('accepts a slow Windows availability result after Delivery Optimization fallback', async () => {
  vi.useFakeTimers()
  try {
    const strategy = createAppInstallerStrategy({
      app: { getPath: () => '', quit: vi.fn() },
      openPath: async () => '',
      python: 'python.exe',
      module: 'hermes_cli.windows_appinstaller_update',
      pythonPath: 'payload',
      env: {},
      channel: 'stable',
      light: false,
      feedBaseUrl: 'https://example.com',
      identityName: 'Test',
      resourcesPath: '',
      appVersion: '1.0.3',
      log: vi.fn(),
      teardownBundledBackend: vi.fn(),
      restoreBundledBackend: vi.fn(),
      emitUpdateProgress: vi.fn()
    })
    const result = strategy.check()

    await vi.advanceTimersByTimeAsync(30_000)
    await expect(result).resolves.toMatchObject({ updateAvailable: false, error: undefined })
  } finally {
    vi.useRealTimers()
  }
})
