import * as path from 'node:path'

import type { App } from 'electron'

import { stageAppInstallerFile } from '../app-installer-file'
import { runAppInstallerChecker } from '../appinstaller-checker'

import { AppInstallerStrategy, type AppInstallerStrategyDeps, createChannelAppInstallerStrategy } from './app-installer'
import type { ChannelTarget } from './channel'
import { verifyPreparedChannelInstaller } from './channel-windows-host'
import { checkLightPackage } from './light-app-installer'
import { readAppInstallerMainEntry, stageMsixPackage, stageMsixScript } from './msix-stage'
import { registerUpdateRelaunch, type RelaunchRegistration } from './relaunch'
import { startUpdateRelaunchWaiter } from './relaunch-waiter'

export interface AppInstallerClientDeps {
  app: Pick<App, 'getPath' | 'quit'>
  openPath: (file: string) => Promise<string>
  /** Null for Light, which ships no Python: Windows and the feed answer its update check. */
  python: string | null
  module: string
  pythonPath: string
  env: NodeJS.ProcessEnv
  channel: string
  light: boolean
  feedBaseUrl: string
  identityName: string
  resourcesPath: string
  appVersion: string
  log: (message: string) => void
  teardownBundledBackend: () => void | Promise<void>
  restoreBundledBackend: () => Promise<void>
  emitUpdateProgress: AppInstallerStrategyDeps['emitUpdateProgress']
}

export function createAppInstallerStrategy(deps: AppInstallerClientDeps, target?: ChannelTarget): AppInstallerStrategy {
  const strategyDeps: AppInstallerStrategyDeps = {
    python: deps.python ?? '',
    module: deps.module,
    run: (python, module) =>
      deps.python === null
        ? checkLightPackage({
            identityName: deps.identityName,
            prepare: url => stageAppInstallerFile(url, path.join(deps.app.getPath('userData'), 'updates', 'check'))
          })
        : runAppInstallerChecker(python, module, {
            env: { ...deps.env, PYTHONPATH: deps.pythonPath },
            onStderr: stderr => console.error(`[app-installer] checker stderr: ${stderr.slice(0, 400)}`)
          }),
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
