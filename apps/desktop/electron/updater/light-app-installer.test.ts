import { describe, expect, it, vi } from 'vitest'

import { AppInstallerStrategy } from './app-installer'
import { checkLightPackage, type LightPackageCheckDeps } from './light-app-installer'
import type { AppInstallerMainEntry } from './msix-stage'

const IDENTITY = 'NousResearch.HermesLightCanary'
const FEED = 'https://updates.example/releases/win32/light/canary/canary.appinstaller'

function entry(over: Partial<AppInstallerMainEntry> = {}): AppInstallerMainEntry {
  return {
    kind: 'MainBundle',
    name: IDENTITY,
    publisher: 'CN=Nous',
    version: '26.1225.6.4501',
    uri: 'https://updates.example/releases/win32/light/canary/HermesLight-26.1225.6.4501-win.msixbundle',
    ...over
  }
}

async function check(installed: object, feed = entry(), over: Partial<LightPackageCheckDeps> = {}) {
  const prepare = vi.fn(async () => 'update.appinstaller')

  const result = await checkLightPackage({
    identityName: IDENTITY,
    prepare,
    command: async () => ({ stdout: JSON.stringify(installed), stderr: '' }),
    readEntry: async () => feed,
    ...over
  })

  return { prepare, result }
}

describe('the App Installer check of a Light package', () => {
  it.each([
    ['an older install', '26.1224.6.4501', true],
    ['the published version', '26.1225.6.4501', false],
    ['a newer install', '26.1226.0.100', false]
  ])('compares %s with the feed Windows registered', async (_case, version, available) => {
    const { prepare, result } = await check({ version, source: FEED })
    expect(result).toMatchObject({ available, sourceUri: FEED })
    expect(prepare).toHaveBeenCalledWith(FEED)
  })

  it.each([
    [
      'installed without an .appinstaller',
      { version: '26.1224.6.4501', source: null },
      entry(),
      'No App Installer update source'
    ],
    ['Windows cannot find', { error: 'No installed package named X' }, entry(), 'No installed package'],
    [
      'bound to an insecure feed',
      { version: '26.1224.6.4501', source: FEED.replace('https', 'http') },
      entry(),
      'HTTPS'
    ],
    [
      'whose feed serves full Desktop',
      { version: '26.1224.6.4501', source: FEED },
      entry({ name: 'NousResearch.HermesBundledCanary' }),
      'identity mismatch'
    ]
  ])('reports an unknown, never "no update", for a package %s', async (_case, installed, feed, message) => {
    const { result } = await check(installed, feed)
    expect(result.available).toBeNull()
    expect(result.error).toContain(message)
  })

  it('reports an unknown when PowerShell fails', async () => {
    const { result } = await check({}, entry(), {
      command: async () => {
        throw new Error('timed out')
      }
    })

    expect(result).toEqual({ available: null, error: 'timed out' })
  })

  it('still installs an update it staged when the feed can no longer be reached', async () => {
    let offline = false
    let handoff: unknown

    const prepare = async (): Promise<string> => {
      if (offline) {
        throw new Error('offline')
      }

      return 'update.appinstaller'
    }

    const strategy = new AppInstallerStrategy({
      checkPackage: async () => (await check({ version: '26.1224.6.4501', source: FEED }, entry(), { prepare })).result,
      channel: 'canary',
      light: true,
      feedBaseUrl: '',
      appVersion: '26.1224.6.4501',
      installer: { prepare, open: async () => '' },
      readDescriptorVersion: async () => entry().version,
      stagePackage: async () => ({ stagedFullName: 'HermesLight_26.1225', version: entry().version }),
      teardownBundledBackend: () => {},
      restoreBundledBackend: async () => {},
      emitUpdateProgress: () => {},
      quit: () => {},
      registerPendingRelaunch: async (_version, staged) => {
        handoff = staged

        return { automatic: true, cancel: async () => {} }
      }
    })

    await strategy.prepare()
    offline = true

    expect(await strategy.apply()).toMatchObject({ manual: false, handedOff: true })
    expect(handoff).toMatchObject({ stagedPackageFullName: 'HermesLight_26.1225' })
  })
})
