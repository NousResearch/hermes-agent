import * as path from 'node:path'

import type { App } from 'electron'

import { stageAppInstallerFile } from '../app-installer-file'
import { checkAppInstallerUpdate } from '../app-updater'
import { runAppInstallerChecker } from '../appinstaller-checker'

import { AppInstallerStrategy, type AppInstallerStrategyDeps, createChannelAppInstallerStrategy } from './app-installer'
import type { ChannelTarget } from './channel'
import { resolveChannelReleaseTag } from './channel-release-tag'
import { verifyPreparedChannelInstaller } from './channel-windows-host'
import { checkLightPackage } from './light-app-installer'
import { readAppInstallerMainEntry, stageMsixPackage, stageMsixScript } from './msix-stage'
import { registerUpdateRelaunch, type RelaunchRegistration } from './relaunch'
import { startUpdateRelaunchWaiter } from './relaunch-waiter'

export interface AppInstallerClientDeps {
  app: Pick<App, 'getPath' | 'quit'>
  openPath: (file: string) => Promise<string>
  checkPackage: AppInstallerStrategyDeps['checkPackage']
  channel: string
  light: boolean
  feedBaseUrl: string
  identityName: string
  resourcesPath: string
  appVersion: string
  log: (message: string) => void
  activeWork?: AppInstallerStrategyDeps['activeWork']
  /** Given the address of the package about to be installed. */
  prepareCompanion?: (url: string, onProgress: (percent: number) => void) => Promise<void>
  teardownBundledBackend: () => void | Promise<void>
  restoreBundledBackend: () => Promise<void>
  emitUpdateProgress: AppInstallerStrategyDeps['emitUpdateProgress']
  resolveReleaseTag?: AppInstallerStrategyDeps['resolveReleaseTag']
}

/** Full Desktop asks winrt through its bundled Python. */
export function payloadPackageCheck(
  python: string,
  pythonPath: string,
  env: NodeJS.ProcessEnv
): AppInstallerStrategyDeps['checkPackage'] {
  return () =>
    checkAppInstallerUpdate({
      python,
      module: 'hermes_cli.windows_appinstaller_update',
      run: (executable, module) =>
        runAppInstallerChecker(executable, module, {
          env: { ...env, PYTHONPATH: pythonPath },
          onStderr: stderr => console.error(`[app-installer] checker stderr: ${stderr.slice(0, 400)}`)
        })
    })
}

/** Light ships no Python: it reads the feed Windows registered for the package. */
export function lightPackageCheck(app: Pick<App, 'getPath'>, identityName: string): AppInstallerStrategyDeps['checkPackage'] {
  return () =>
    checkLightPackage({
      identityName,
      prepare: url => stageAppInstallerFile(url, path.join(app.getPath('userData'), 'updates', 'check'))
    })
}

export function createAppInstallerStrategy(deps: AppInstallerClientDeps, target?: ChannelTarget): AppInstallerStrategy {
  const strategyDeps: AppInstallerStrategyDeps = {
    checkPackage: deps.checkPackage,
    channel: deps.channel,
    light: deps.light,
    feedBaseUrl: deps.feedBaseUrl,
    installer: {
      prepare: url => stageAppInstallerFile(url, path.join(deps.app.getPath('userData'), 'updates')),
      open: file => deps.openPath(file)
    },
    readDescriptorVersion: target
      ? undefined
      : async descriptorFile => {
          const entry = await readAppInstallerMainEntry(descriptorFile)

          return entry.version || null
        },
    resolveReleaseTag: target
      ? undefined
      : (deps.resolveReleaseTag ??
        (windowsVersion =>
          resolveChannelReleaseTag({
            channel: deps.channel,
            windowsVersion,
            publicBase: deps.feedBaseUrl || undefined
          }))),
    stagePackage: target
      ? undefined
      : (descriptorFile, descriptorUrl, onProgress) =>
          stageMsixPackage({
            descriptorFile,
            descriptorUrl,
            identityName: deps.identityName,
            scriptPath: stageMsixScript(deps.resourcesPath),
            onProgress,
            log: deps.log
          }),
    prepareCompanion: async (descriptorFile, onProgress) => {
      await deps.prepareCompanion?.((await readAppInstallerMainEntry(descriptorFile)).uri, onProgress)
    },
    activeWork: deps.activeWork,
    teardownBundledBackend: deps.teardownBundledBackend,
    restoreBundledBackend: deps.restoreBundledBackend,
    emitUpdateProgress: deps.emitUpdateProgress,
    appVersion: deps.appVersion,
    quit: () => deps.app.quit(),
    registerPendingRelaunch: (fromVersion: string, handoff): Promise<RelaunchRegistration> =>
      registerUpdateRelaunch(deps.app, fromVersion, {
        relaunch: () => startUpdateRelaunchWaiter(deps.identityName, deps.resourcesPath, deps.log, undefined, handoff)
      })
  }

  return target
    ? createChannelAppInstallerStrategy(strategyDeps, target, verifyPreparedChannelInstaller)
    : new AppInstallerStrategy(strategyDeps)
}
