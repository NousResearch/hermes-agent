import { type ChildProcess, spawn as nodeSpawn } from 'node:child_process'
import * as fs from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'

import { type NativeCommandResult, READ_SAFE_XML_PS, runChannelPowerShell } from './channel-native'
import { channelPublicBase } from './channel-protocol'
import { POWERSHELL_PATH } from './relaunch-waiter'
import { copyScriptBytes } from './script-copy'

export const STAGE_MSIX_SCRIPT = 'stage-msix-update.ps1'

/** PowerShell helper shipped in win.extraResources for non-elevated MSIX background staging. */
export function stageMsixScript(resourcesPath: string): string {
  return path.join(resourcesPath, STAGE_MSIX_SCRIPT)
}

/**
 * How long the stager may go without a `phase: 'staging'` line. It writes one after its own bounded
 * wait for Windows' file check, and one for each further percent, so a slow download is not cut off.
 */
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
  /** Runs the descriptor reader script (`runChannelPowerShell` by default). */
  command?: (script: string, input: string) => Promise<NativeCommandResult>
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

/** One MainBundle/MainPackage as .NET's XML reader saw it, before any policy check. */
export interface AppInstallerMainEntry {
  kind: string
  name: string
  publisher: string
  version: string
  uri: string
}

/**
 * Reads the descriptor with `Read-SafeXml` and keeps only a MainBundle/MainPackage that is a direct
 * child of the `AppInstaller` root and in its namespace, the element App Installer itself installs.
 */
export const APPINSTALLER_MAIN_ENTRY_PS = String.raw`
$ErrorActionPreference='Stop'
[Console]::OutputEncoding=[Text.UTF8Encoding]::new($false)
${READ_SAFE_XML_PS}
try {
  $p=[Console]::In.ReadToEnd() | ConvertFrom-Json
  $stream=[IO.File]::OpenRead($p.file)
  try { $xml=Read-SafeXml $stream } finally { $stream.Dispose() }
  $root=$xml.DocumentElement
  if ($root.LocalName -cne 'AppInstaller') { throw 'root must be AppInstaller' }
  $main=@($root.ChildNodes | Where-Object { $_.NamespaceURI -ceq $root.NamespaceURI -and $_.LocalName -cin @('MainBundle','MainPackage') })
  if ($main.Count -ne 1) { throw 'it must declare exactly one MainBundle or MainPackage' }
  $entry=[ordered]@{ kind=$main[0].LocalName; name=$main[0].GetAttribute('Name'); publisher=$main[0].GetAttribute('Publisher'); version=$main[0].GetAttribute('Version'); uri=$main[0].GetAttribute('Uri') }
} catch { $entry=@{ error=$_.Exception.Message } }
[Console]::Out.Write(($entry | ConvertTo-Json -Compress))
`

// Windows PowerShell 5.1 reads piped stdin in the console code page: a raw UTF-8 non-ASCII
// profile path no longer opens, so the path travels as JSON \u escapes.
export function asciiJson(value: unknown): string {
  return JSON.stringify(value).replace(
    /[\u007f-\uffff]/g,
    (char: string): string => `\\u${char.charCodeAt(0).toString(16).padStart(4, '0')}`
  )
}

/** Read the downloaded descriptor's one MainBundle/MainPackage with a real XML parser. */
export async function readAppInstallerMainEntry(
  file: string,
  command: (script: string, input: string) => Promise<NativeCommandResult> = runChannelPowerShell
): Promise<AppInstallerMainEntry> {
  const { stdout } = await command(APPINSTALLER_MAIN_ENTRY_PS, asciiJson({ file }))
  const entry = JSON.parse(stdout.trim()) as Record<string, unknown> | null
  const fields = ['kind', 'name', 'publisher', 'version', 'uri'] as const

  if (typeof entry?.error === 'string') {
    throw new Error(`App Installer descriptor rejected: ${entry.error}`)
  }

  if (!entry || typeof entry !== 'object' || fields.some((field): boolean => typeof entry[field] !== 'string')) {
    throw new Error('App Installer descriptor reader returned no MainBundle or MainPackage')
  }

  return entry as unknown as AppInstallerMainEntry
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
 * Authority-check the descriptor's MainBundle/MainPackage before WinRT touches its URI: required
 * attributes, a native quad version, a package URI on the feed's origin, and the installed identity.
 */
export function checkAppInstallerMainEntry(
  entry: AppInstallerMainEntry,
  descriptorUrl: string,
  expectedIdentity?: string
): ParsedAppInstallerDescriptor {
  if (entry.kind !== 'MainBundle' && entry.kind !== 'MainPackage') {
    throw new Error(`Unexpected App Installer main entry: ${entry.kind}`)
  }

  const kind = entry.kind
  const name = entry.name.trim()
  const publisher = entry.publisher.trim()
  const version = entry.version.trim()
  const uri = entry.uri.trim()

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
    '-Publisher',
    descriptor.publisher,
    '-TargetVersion',
    descriptor.version
  ]
}

interface StageLinePayload {
  event?: string
  ok?: boolean
  stage?: string
  phase?: string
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
 * Download and stage (never register) the target MSIX/MSIXBundle via WinRT
 * `PackageManager.StagePackageByUriAsync` while Hermes and its bundled backend continue running.
 * The result names the full name the relaunch waiter may register: the installed family at the
 * descriptor's version. Returns `null` only if the staging script is unavailable or staging is
 * unsupported, so callers can fall back to App Installer UI.
 */
export async function stageMsixPackage(
  options: StageMsixOptions,
  deps: StageMsixDeps = {}
): Promise<StagedMsixResult | null> {
  const spawn = deps.spawn ?? (nodeSpawn as unknown as SpawnStager)
  const log = options.log ?? ((): void => {})
  const timeoutMs = options.timeoutMs ?? DEFAULT_STAGE_MSIX_TIMEOUT_MS

  if (!fs.existsSync(options.scriptPath)) {
    log(`[updates] msix stager unavailable: ${options.scriptPath} not found; falling back to App Installer`)

    return null
  }

  const descriptor = checkAppInstallerMainEntry(
    await readAppInstallerMainEntry(options.descriptorFile, deps.command),
    options.descriptorUrl,
    options.identityName
  )

  const stageDir = await fs.promises.mkdtemp(path.join(os.tmpdir(), 'hermes-msix-stage-'))
  const copiedScript = path.join(stageDir, STAGE_MSIX_SCRIPT)

  try {
    await copyScriptBytes(options.scriptPath, copiedScript)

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

      const timedOut = (): void => {
        try {
          child.kill()
        } catch {
          // Best-effort cleanup on timeout.
        }

        finish({ ok: false, error: new Error(`MSIX update staging timed out after ${Math.round(timeoutMs / 1000)}s`) })
      }

      let timer = setTimeout(timedOut, timeoutMs)

      const handleLine = (line: string): void => {
        const parsed = parseStageLine(line)

        if (!parsed) {
          return
        }

        if (parsed.event === 'progress') {
          if (parsed.phase === 'staging') {
            clearTimeout(timer)
            timer = setTimeout(timedOut, timeoutMs)
          }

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
          unsupportedDetail = parsed.error || 'MSIX staging is unsupported on this Windows build'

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
