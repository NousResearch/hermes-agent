import { type ChildProcess, spawn as nodeSpawn } from 'node:child_process'
import * as fs from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'

import { channelPublicBase } from './channel-protocol'
import { POWERSHELL_PATH } from './relaunch-waiter'

export const STAGE_MSIX_SCRIPT = 'stage-msix-update.ps1'

/** PowerShell helper shipped in win.extraResources for non-elevated MSIX background staging. */
export function stageMsixScript(resourcesPath: string): string {
  return path.join(resourcesPath, STAGE_MSIX_SCRIPT)
}

export const DEFAULT_STAGE_MSIX_TIMEOUT_MS = 20 * 60 * 1000

export interface ParsedAppInstallerDescriptor {
  kind: 'MainBundle' | 'MainPackage'
  name: string
  publisher: string
  version: string
  uri: string
}

export interface StagedMsixResult {
  stagedFullName?: string
  version?: string
  alreadyCurrent?: boolean
}

export interface StageMsixProgress {
  stage: string
  message: string
  percent: number | null
}

export interface StageMsixOptions {
  descriptorFile: string
  descriptorUrl: string
  identityName: string
  scriptPath: string
  timeoutMs?: number
  onProgress?: (progress: StageMsixProgress) => void
  log?: (message: string) => void
}

export type SpawnStager = (
  command: string,
  args: string[],
  opts: { windowsHide: boolean; cwd: string; stdio: ['ignore', 'pipe', 'pipe'] }
) => ChildProcess

export interface StageMsixDeps {
  spawn?: SpawnStager
  readFile?: (file: string) => Promise<string>
}

const WINDOWS_QUAD_RE = /^\d+\.\d+\.\d+\.\d+$/
const MSIX_FULL_NAME_RE = /^[A-Za-z0-9._-]+_\d+\.\d+\.\d+\.\d+_[A-Za-z0-9]+_[A-Za-z0-9._-]*_[a-z0-9]{13}$/

function assertStagedPackageFullName(fullName: string, expectedIdentity: string): string {
  const trimmed = fullName.trim()

  if (!MSIX_FULL_NAME_RE.test(trimmed) || !trimmed.toLowerCase().startsWith(`${expectedIdentity.toLowerCase()}_`)) {
    throw new Error(`Invalid staged MSIX package full name: ${trimmed}`)
  }

  return trimmed
}

const ENTITY_MAP: Readonly<Record<string, string>> = {
  amp: '&',
  lt: '<',
  gt: '>',
  quot: '"',
  apos: "'"
}

function decodeXmlEntities(raw: string): string {
  return raw.replace(/&(?:(amp|lt|gt|quot|apos)|#(\d+)|#x([0-9a-fA-F]+));/g, (match, named, dec, hex): string => {
    if (named) {
      return ENTITY_MAP[named] ?? match
    }

    const codePoint = dec ? Number.parseInt(dec, 10) : Number.parseInt(hex, 16)

    return Number.isFinite(codePoint) && codePoint > 0 && codePoint <= 0x10ffff
      ? String.fromCodePoint(codePoint)
      : match
  })
}

function parseAttributes(tagBody: string): Record<string, string> {
  const attrs: Record<string, string> = {}
  const re = /([A-Za-z_][A-Za-z0-9_.:-]*)\s*=\s*(?:"([^"]*)"|'([^']*)')/g

  for (let m = re.exec(tagBody); m !== null; m = re.exec(tagBody)) {
    attrs[m[1]] = decodeXmlEntities(m[2] ?? m[3] ?? '')
  }

  return attrs
}

function assertWindowsQuad(version: string): void {
  if (!WINDOWS_QUAD_RE.test(version)) {
    throw new Error(`Invalid Windows package version in App Installer descriptor: ${version}`)
  }

  if (version.split('.').some(part => Number(part) > 65535)) {
    throw new Error(`Out-of-range Windows package version in App Installer descriptor: ${version}`)
  }
}

/**
 * Parse and authority-check the `<MainBundle>` or `<MainPackage>` entry from a
 * downloaded `.appinstaller` XML file. Rejects DTDs, cross-origin artifact URIs,
 * malformed versions, and package-identity mismatches before WinRT touches the URI.
 */
export function parseAppInstallerDescriptor(
  xml: string,
  descriptorUrl: string,
  expectedIdentity?: string
): ParsedAppInstallerDescriptor {
  const cleaned = xml.replace(/^\uFEFF/, '')

  if (/<!(?:DOCTYPE|ENTITY)\b/i.test(cleaned)) {
    throw new Error('App Installer descriptor must not contain DTD declarations')
  }

  const stripped = cleaned.replace(/<!--[\s\S]*?-->/g, '')
  const matches = [...stripped.matchAll(/<(?:[A-Za-z0-9_-]+:)?(MainBundle|MainPackage)\b([^>]*?)\/?\s*>/g)]

  if (matches.length !== 1) {
    throw new Error('App Installer descriptor must declare exactly one MainBundle or MainPackage')
  }

  const kind = matches[0][1] as 'MainBundle' | 'MainPackage'
  const attrs = parseAttributes(matches[0][2])
  const name = attrs.Name?.trim() || ''
  const publisher = attrs.Publisher?.trim() || ''
  const version = attrs.Version?.trim() || ''
  const uri = attrs.Uri?.trim() || ''

  if (!name || !publisher || !version || !uri) {
    throw new Error(`App Installer ${kind} is missing required attributes`)
  }

  assertWindowsQuad(version)

  const feedOrigin = new URL(channelPublicBase(descriptorUrl)).origin
  const packageUrl = new URL(channelPublicBase(uri))

  if (packageUrl.origin !== feedOrigin) {
    throw new Error(`App Installer ${kind} URI origin mismatch (${packageUrl.origin} !== ${feedOrigin})`)
  }

  if (expectedIdentity && name !== expectedIdentity) {
    throw new Error(`App Installer ${kind} identity mismatch (${name} !== ${expectedIdentity})`)
  }

  return { kind, name, publisher, version, uri }
}

export function buildStageMsixArgs(scriptPath: string, descriptor: ParsedAppInstallerDescriptor): string[] {
  return [
    '-NoProfile',
    '-NonInteractive',
    '-ExecutionPolicy',
    'Bypass',
    '-File',
    scriptPath,
    '-PackageUri',
    descriptor.uri,
    '-IdentityName',
    descriptor.name,
    '-TargetVersion',
    descriptor.version
  ]
}

interface StageLinePayload {
  event?: string
  ok?: boolean
  stage?: string
  message?: string
  percent?: number | null
  stagedFullName?: string
  version?: string
  alreadyCurrent?: boolean
  hresult?: string
  error?: string
}

function parseStageLine(line: string): StageLinePayload | null {
  const trimmed = line.trim()

  if (!trimmed.startsWith('{')) {
    return null
  }

  try {
    const parsed: unknown = JSON.parse(trimmed)

    return parsed && typeof parsed === 'object' ? (parsed as StageLinePayload) : null
  } catch {
    return null
  }
}

/**
 * Download and stage the target MSIX/MSIXBundle via WinRT
 * `PackageManager.AddPackageByUriAsync(..., DeferRegistrationWhenPackagesAreInUse = true)`
 * while Hermes and its bundled backend continue running. Returns `null` only if the
 * staging script is unavailable so callers can fall back to App Installer UI.
 */
export async function stageMsixPackage(
  options: StageMsixOptions,
  deps: StageMsixDeps = {}
): Promise<StagedMsixResult | null> {
  const readFile = deps.readFile ?? ((file: string): Promise<string> => fs.promises.readFile(file, 'utf8'))
  const spawn = deps.spawn ?? (nodeSpawn as unknown as SpawnStager)
  const log = options.log ?? ((): void => {})
  const timeoutMs = options.timeoutMs ?? DEFAULT_STAGE_MSIX_TIMEOUT_MS

  if (!fs.existsSync(options.scriptPath)) {
    log(`[updates] msix stager unavailable: ${options.scriptPath} not found; falling back to App Installer`)

    return null
  }

  const xml = await readFile(options.descriptorFile)
  const descriptor = parseAppInstallerDescriptor(xml, options.descriptorUrl, options.identityName)
  const stageDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'hermes-msix-stage-'))
  const copiedScript = path.join(stageDir, STAGE_MSIX_SCRIPT)

  try {
    await fs.promises.copyFile(options.scriptPath, copiedScript)

    const args = buildStageMsixArgs(copiedScript, descriptor)

    return await new Promise<StagedMsixResult | null>((resolve, reject): void => {
      const child = spawn(POWERSHELL_PATH, args, {
        windowsHide: true,
        cwd: os.tmpdir(),
        stdio: ['ignore', 'pipe', 'pipe']
      })

      let stdoutBuffer = ''
      let stderrText = ''
      let doneResult: StagedMsixResult | undefined
      let unsupportedDetail: string | undefined
      let errorDetail: string | undefined
      let settled = false

      const finish = (outcome: { ok: true; value: StagedMsixResult | null } | { ok: false; error: Error }): void => {
        if (settled) {
          return
        }

        settled = true
        clearTimeout(timer)

        if ('error' in outcome) {
          reject(outcome.error)
        } else {
          resolve(outcome.value)
        }
      }

      const timer = setTimeout((): void => {
        try {
          child.kill()
        } catch {
          // Best-effort cleanup on timeout.
        }

        finish({ ok: false, error: new Error(`MSIX update staging timed out after ${Math.round(timeoutMs / 1000)}s`) })
      }, timeoutMs)

      const handleLine = (line: string): void => {
        const parsed = parseStageLine(line)

        if (!parsed) {
          return
        }

        if (parsed.event === 'progress') {
          options.onProgress?.({
            stage: parsed.stage || 'fetch',
            message: parsed.message || 'Downloading and staging the Hermes update.',
            percent: typeof parsed.percent === 'number' ? parsed.percent : null
          })

          return
        }

        if (parsed.event === 'done' && parsed.ok === true) {
          doneResult = {
            stagedFullName: parsed.stagedFullName,
            version: parsed.version,
            alreadyCurrent: parsed.alreadyCurrent === true
          }

          return
        }

        if (parsed.event === 'unsupported') {
          unsupportedDetail = parsed.error || 'Deferred MSIX staging is unsupported on this Windows build'

          return
        }

        if (parsed.event === 'error' || parsed.ok === false) {
          const code = parsed.hresult ? ` (${parsed.hresult})` : ''
          errorDetail = `${parsed.error || 'MSIX staging failed'}${code}`
        }
      }

      child.stdout?.on('data', (chunk: Buffer | string): void => {
        stdoutBuffer += typeof chunk === 'string' ? chunk : chunk.toString('utf8')
        const lines = stdoutBuffer.split(/\r?\n/)
        stdoutBuffer = lines.pop() ?? ''

        for (const line of lines) {
          handleLine(line)
        }
      })

      child.stderr?.on('data', (chunk: Buffer | string): void => {
        if (stderrText.length < 4096) {
          stderrText += typeof chunk === 'string' ? chunk : chunk.toString('utf8')
        }
      })

      child.once('error', (error: Error): void => {
        finish({ ok: false, error: new Error(`MSIX stager failed to launch: ${error.message}`) })
      })

      child.once('close', (code: number | null, signal: NodeJS.Signals | null): void => {
        if (stdoutBuffer.trim()) {
          handleLine(stdoutBuffer)
        }

        if (code === 3 && unsupportedDetail) {
          log(`[updates] msix stager unsupported (${unsupportedDetail}); falling back to App Installer`)
          finish({ ok: true, value: null })

          return
        }

        if (code === 0 && doneResult && (doneResult.alreadyCurrent || doneResult.stagedFullName)) {
          if (doneResult.stagedFullName) {
            try {
              doneResult = {
                ...doneResult,
                stagedFullName: assertStagedPackageFullName(doneResult.stagedFullName, options.identityName)
              }
            } catch (error) {
              const message = error instanceof Error ? error.message : String(error)

              log(`[updates] msix stager rejected invalid full name: ${message}`)
              finish({ ok: false, error: error instanceof Error ? error : new Error(message) })

              return
            }
          }

          log(
            `[updates] msix stager completed: ${doneResult.alreadyCurrent ? 'already-current' : doneResult.stagedFullName}`
          )
          finish({ ok: true, value: doneResult })

          return
        }

        const reason =
          errorDetail ||
          stderrText.trim().slice(0, 400) ||
          `MSIX stager exited with code ${code ?? 'none'} (signal ${signal ?? 'none'})`

        log(`[updates] msix stager failed: ${reason}`)
        finish({ ok: false, error: new Error(reason) })
      })
    })
  } finally {
    await fs.promises.rm(stageDir, { recursive: true, force: true }).catch((): void => {})
  }
}
