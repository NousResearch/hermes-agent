// The App Installer update check for Light, which ships no Python to ask winrt with.
//
// Windows still names the feed the package was installed from; Light reads that feed's version and
// compares it with the installed one.

import type { AppInstallerCheck } from '../app-updater'

import { newerWindowsVersion } from './app-installer'
import { type NativeCommandResult, runChannelCommand } from './channel-native'
import { channelPublicBase } from './channel-protocol'
import { type AppInstallerMainEntry, checkAppInstallerMainEntry, readAppInstallerMainEntry } from './msix-stage'
import { POWERSHELL_PATH } from './relaunch-waiter'

const INSTALLED_PACKAGE_TIMEOUT_MS = 20_000

/** The installed package's version and the .appinstaller it is bound to (null when it has none). */
export const INSTALLED_PACKAGE_PS = String.raw`
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
try {
  $p=[Console]::In.ReadToEnd() | ConvertFrom-Json
  $installed=Get-AppxPackage -Name $p.identity | Select-Object -First 1
  if (-not $installed) { throw "No installed package named $($p.identity)" }
  $null=[Windows.Management.Deployment.PackageManager,Windows.Management.Deployment,ContentType=WindowsRuntime]
  $package=(New-Object Windows.Management.Deployment.PackageManager).FindPackageForUser('', $installed.PackageFullName)
  $info=$package.GetAppInstallerInfo()
  $result=[ordered]@{ version=[string]$installed.Version; source=$(if ($info) { $info.Uri.AbsoluteUri } else { $null }) }
} catch { $result=@{ error=$_.Exception.Message } }
[Console]::Out.Write(($result | ConvertTo-Json -Compress))
`

export interface LightPackageCheckDeps {
  identityName: string
  /** Downloads the descriptor at a feed URL and returns the file. */
  prepare: (url: string) => Promise<string>
  command?: (script: string, input: string) => Promise<NativeCommandResult>
  readEntry?: (file: string) => Promise<AppInstallerMainEntry>
}

function runPowerShell(script: string, input: string): Promise<NativeCommandResult> {
  return runChannelCommand(
    POWERSHELL_PATH,
    ['-NoProfile', '-NonInteractive', '-EncodedCommand', Buffer.from(script, 'utf16le').toString('base64')],
    INSTALLED_PACKAGE_TIMEOUT_MS,
    input
  )
}

async function installedPackage(deps: LightPackageCheckDeps): Promise<{ version: string; source: string }> {
  const command = deps.command ?? runPowerShell
  const { stdout } = await command(INSTALLED_PACKAGE_PS, JSON.stringify({ identity: deps.identityName }))
  const found = JSON.parse(stdout.trim()) as { version?: string; source?: string | null; error?: string }

  if (found.error || !found.version) {
    throw new Error(found.error || 'Windows did not report the installed version')
  }

  if (!found.source) {
    throw new Error(
      'No App Installer update source is registered. Install Hermes Light through its .appinstaller file to enable updates.'
    )
  }

  return { version: found.version, source: found.source }
}

function errorMessage(error: unknown): string {
  return error instanceof Error ? error.message : String(error)
}

/** Resolves in every case: a check that could not run is an unknown, never "no update". */
export async function checkLightPackage(deps: LightPackageCheckDeps): Promise<AppInstallerCheck> {
  try {
    const { version, source } = await installedPackage(deps)
    channelPublicBase(source)
    let file: string

    try {
      file = await deps.prepare(source)
    } catch (error) {
      // Offline, an update that is already staged still installs, and applying it needs the source.
      return { available: null, error: errorMessage(error), sourceUri: source }
    }

    const entry = await (deps.readEntry ?? readAppInstallerMainEntry)(file)
    const available = newerWindowsVersion(
      checkAppInstallerMainEntry(entry, source, deps.identityName).version,
      version
    )

    return { available, sourceUri: source }
  } catch (error) {
    return { available: null, error: errorMessage(error) }
  }
}
