/** Full Desktop's agent inside its Windows package, as other programs reach it. Windows lets them read its files
 *  but not start them: only the package's app execution alias (`hermes.exe` in the user's WindowsApps folder) runs. */
import fs from 'node:fs'
import path from 'node:path'

import type { PayloadInfo } from './payload-backend'

/** What the alias must be able to run for Light. Older releases cannot, so Light does not use them. */
const RUN_CODE = path.join('hermes_cli', 'run_code.py')

export const isPackagedApp = (dir: string, platform: NodeJS.Platform = process.platform): boolean =>
  platform === 'win32' && /[\\/]WindowsApps[\\/]/i.test(dir)

export interface PackageAlias {
  alias: string
  /** The program inside the package. */
  program: string
}

export function packageAliases(env: NodeJS.ProcessEnv = process.env): PackageAlias[] {
  const dir = path.join(env.LOCALAPPDATA || '', 'Microsoft', 'WindowsApps')
  let names: string[] = []

  try {
    names = fs.readdirSync(dir).filter(name => /^hermes.*\.exe$/i.test(name))
  } catch {
    return []
  }

  return names.flatMap(name => {
    const alias = path.join(dir, name)

    try {
      const program = fs.readlinkSync(alias)

      // One extension gives every alias the same program, so only the one named like it runs as intended.
      return path.basename(program).toLowerCase() === name.toLowerCase() ? [{ alias, program }] : []
    } catch {
      return []
    }
  })
}

/** `payload` with the alias in place of the launcher it cannot start; null when there is none that serves. */
export function aliasedPayload(payload: PayloadInfo, aliases: PackageAlias[] = packageAliases()): null | PayloadInfo {
  const shim = path.normalize(payload.shim).toLowerCase()
  const found = aliases.find(({ program }) => path.normalize(program).toLowerCase() === shim)

  return found && fs.existsSync(path.join(payload.repoDir, RUN_CODE))
    ? { ...payload, shim: found.alias, commands: { hermes: found.alias }, viaAlias: true }
    : null
}

/** The folders holding an installed package's payload. */
export const packagedPayloads = (aliases: PackageAlias[] = packageAliases()): string[] =>
  aliases.flatMap(({ program }) => {
    const payload = path.dirname(path.dirname(program))

    return path.basename(payload) === 'agent-payload' ? [path.dirname(payload)] : []
  })
