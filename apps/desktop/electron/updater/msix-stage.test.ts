import { type ChildProcess, spawn, spawnSync } from 'node:child_process'
import { EventEmitter } from 'node:events'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import { type NativeCommandResult, runChannelCommand } from './channel-native'
import {
  type AppInstallerMainEntry,
  buildStageMsixArgs,
  checkAppInstallerMainEntry,
  readAppInstallerMainEntry,
  STAGE_MSIX_SCRIPT,
  stageMsixPackage,
  type StageMsixProgress
} from './msix-stage'
import { POWERSHELL_PATH } from './relaunch-waiter'

const realScriptPath = path.resolve(import.meta.dirname, '../../scripts', STAGE_MSIX_SCRIPT)
const FEED_URL = 'https://updates.example/releases/win32/canary/canary.appinstaller'

const CANARY_BUNDLE_XML = `<?xml version="1.0" encoding="utf-8"?>
<AppInstaller xmlns="http://schemas.microsoft.com/appx/appinstaller/2018" Version="26.1201.2.4413" Uri="${FEED_URL}">
  <MainBundle Name="NousResearch.HermesBundledCanary" Publisher="CN=Nous Research, O=Nous Research" Version="26.1201.2.4413" Uri="https://updates.example/releases/win32/canary/HermesBundled-26.1201.2.4413-win.msixbundle" />
  <UpdateSettings>
    <OnLaunch HoursBetweenUpdateChecks="12" />
  </UpdateSettings>
</AppInstaller>`

const CANARY_ENTRY: AppInstallerMainEntry = {
  kind: 'MainBundle',
  name: 'NousResearch.HermesBundledCanary',
  publisher: 'CN=Nous Research, O=Nous Research',
  version: '26.1201.2.4413',
  uri: 'https://updates.example/releases/win32/canary/HermesBundled-26.1201.2.4413-win.msixbundle'
}

const canaryReader = async (): Promise<NativeCommandResult> => ({ stdout: JSON.stringify(CANARY_ENTRY), stderr: '' })

const tempDirs: string[] = []

afterEach((): void => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()

    if (dir) {
      fs.rmSync(dir, { recursive: true, force: true })
    }
  }
})

describe('checkAppInstallerMainEntry', () => {
  it('accepts a MainBundle on the feed origin for the installed identity', () => {
    expect(checkAppInstallerMainEntry(CANARY_ENTRY, FEED_URL, 'NousResearch.HermesBundledCanary')).toEqual(CANARY_ENTRY)
  })

  it('rejects cross-origin URIs, bad versions, identity mismatches, and missing attributes', () => {
    expect(() =>
      checkAppInstallerMainEntry(
        { ...CANARY_ENTRY, uri: 'https://evil.example/HermesBundled-26.1201.2.4413-win.msixbundle' },
        FEED_URL
      )
    ).toThrow(/origin mismatch/)
    expect(() => checkAppInstallerMainEntry({ ...CANARY_ENTRY, version: '26.99999.2.4413' }, FEED_URL)).toThrow(
      /Out-of-range/
    )
    expect(() => checkAppInstallerMainEntry({ ...CANARY_ENTRY, version: '26.1201.2' }, FEED_URL)).toThrow(
      /Invalid Windows package version/
    )
    expect(() => checkAppInstallerMainEntry(CANARY_ENTRY, FEED_URL, 'NousResearch.HermesBundled')).toThrow(
      /identity mismatch/
    )
    expect(() => checkAppInstallerMainEntry({ ...CANARY_ENTRY, publisher: ' ' }, FEED_URL)).toThrow(
      /missing required attributes/
    )
    expect(() => checkAppInstallerMainEntry({ ...CANARY_ENTRY, kind: 'Package' }, FEED_URL)).toThrow(
      /Unexpected App Installer main entry/
    )
  })
})

describe('readAppInstallerMainEntry', () => {
  it('hands the reader an ASCII-only path so the OEM code page cannot mangle it', async () => {
    const file = 'C:\\Users\\Zoë 用户\\AppData\\Roaming\\Hermes\\updates\\canary.appinstaller'
    const inputs: string[] = []

    const entry = await readAppInstallerMainEntry(file, async (_script, input) => {
      inputs.push(input)

      return canaryReader()
    })

    expect(entry).toEqual(CANARY_ENTRY)
    expect(inputs).toHaveLength(1)
    expect(inputs[0]).toMatch(/^[\x20-\x7e]*$/)
    expect(JSON.parse(inputs[0])).toEqual({ file })
  })

  it('rejects reader output that is not one main entry', async () => {
    for (const stdout of ['null', '{"kind":"MainBundle"}', JSON.stringify({ ...CANARY_ENTRY, uri: null })]) {
      await expect(
        readAppInstallerMainEntry('update.appinstaller', async () => ({ stdout, stderr: '' }))
      ).rejects.toThrow('App Installer descriptor reader returned no MainBundle or MainPackage')
    }

    await expect(
      readAppInstallerMainEntry('update.appinstaller', async () => ({
        stdout: JSON.stringify({ error: 'root must be AppInstaller' }),
        stderr: ''
      }))
    ).rejects.toThrow('App Installer descriptor rejected: root must be AppInstaller')
  })
})

// The same descriptors through the real XML reader, wherever a PowerShell is installed (CI's Linux
// runners ship pwsh). Hand-rolled tag matching read every one of the hostile cases differently.
const powershell = ['pwsh', 'powershell'].find(
  shell => spawnSync(shell, ['-NoProfile', '-Command', 'exit 0']).status === 0
)

const runRealPowerShell = (script: string, input: string): Promise<NativeCommandResult> =>
  runChannelCommand(
    powershell!,
    ['-NoProfile', '-NonInteractive', '-EncodedCommand', Buffer.from(script, 'utf16le').toString('base64')],
    30_000,
    input
  )

const descriptor = (body: string, root = 'xmlns="http://schemas.microsoft.com/appx/appinstaller/2018"'): string =>
  `<?xml version="1.0" encoding="utf-8"?>\n<AppInstaller ${root} Version="26.1201.2.4413" Uri="${FEED_URL}">\n${body}\n</AppInstaller>`

const BUNDLE_ATTRS =
  'Name="NousResearch.HermesBundledCanary" Publisher="CN=Nous Research, O=Nous Research" Version="26.1201.2.4413"'

const BUNDLE_URI = 'https://updates.example/releases/win32/canary/HermesBundled-26.1201.2.4413-win.msixbundle'
const BUNDLE = `<MainBundle ${BUNDLE_ATTRS} Uri="${BUNDLE_URI}" />`

describe.skipIf(!powershell)('stageMsixPackage with the real descriptor reader', () => {
  async function stageFrom(xml: string): Promise<{ packageUri: string | undefined; result: Promise<unknown> }> {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'msix-stage-xml-'))
    tempDirs.push(dir)
    const descriptorFile = path.join(dir, 'update.appinstaller')
    fs.writeFileSync(descriptorFile, xml, 'utf8')
    let packageUri: string | undefined

    const result = stageMsixPackage(
      {
        descriptorFile,
        descriptorUrl: FEED_URL,
        identityName: 'NousResearch.HermesBundledCanary',
        scriptPath: realScriptPath
      },
      {
        command: runRealPowerShell,
        spawn: (_command, args, opts): ChildProcess => {
          packageUri = args[args.indexOf('-PackageUri') + 1]

          return spawn(
            process.execPath,
            [
              '-e',
              `console.log(JSON.stringify({ event: 'done', ok: true, stagedFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj', version: '26.1201.2.4413' }))`
            ],
            opts
          )
        }
      }
    )

    await result.catch((): void => {})

    return { packageUri, result }
  }

  it.each([
    ['a BOM-prefixed canary descriptor', `\uFEFF${CANARY_BUNDLE_XML}`, BUNDLE_URI],
    [
      'character references in the package URI',
      descriptor(
        `<MainBundle ${BUNDLE_ATTRS} Uri="https://updates.example/releases/win32/canary/HermesBundled&#45;26.1201.2.4413-win.msixbundle" />`
      ),
      BUNDLE_URI
    ],
    [
      'a ">" inside a quoted attribute',
      descriptor(
        `<MainBundle Name="NousResearch.HermesBundledCanary" Publisher="CN=Nous Research > Ops" Version="26.1201.2.4413" Uri="${BUNDLE_URI}" />`
      ),
      BUNDLE_URI
    ],
    ['a commented-out second MainBundle', descriptor(`<!-- ${BUNDLE} -->\n${BUNDLE}`), BUNDLE_URI]
  ])(
    'stages %s from the descriptor App Installer reads',
    async (_name, xml, expectedUri) => {
      const { packageUri, result } = await stageFrom(xml)

      await expect(result).resolves.toMatchObject({ stagedFullName: expect.stringContaining('_26.1201.2.4413_') })
      expect(packageUri).toBe(expectedUri)
    },
    30_000
  )

  const ONE_MAIN = 'rejected: it must declare exactly one MainBundle or MainPackage'

  it.each([
    ['a DTD', CANARY_BUNDLE_XML.replace('?>\n', '?>\n<!DOCTYPE AppInstaller [<!ENTITY x "y">]>\n'), 'DTD'],
    ['a MainBundle only inside CDATA', descriptor(`<![CDATA[${BUNDLE}]]>`), ONE_MAIN],
    ['a MainBundle nested under another element', descriptor(`<UpdateSettings>${BUNDLE}</UpdateSettings>`), ONE_MAIN],
    [
      'a MainBundle in a foreign namespace',
      descriptor(`<x:MainBundle xmlns:x="urn:example:other" ${BUNDLE_ATTRS} Uri="${BUNDLE_URI}" />`),
      ONE_MAIN
    ],
    ['two MainBundles', descriptor(`${BUNDLE}\n${BUNDLE}`), ONE_MAIN],
    [
      'a root other than AppInstaller',
      CANARY_BUNDLE_XML.replaceAll('AppInstaller', 'AppInstallerX'),
      'rejected: root must be AppInstaller'
    ]
  ])(
    'refuses %s before the stager starts',
    async (_name, xml, reason) => {
      const { packageUri, result } = await stageFrom(xml)

      await expect(result).rejects.toThrow(reason)
      expect(packageUri).toBeUndefined()
    },
    30_000
  )
})

const INSTALLED_FULL_NAME = 'NousResearch.HermesBundledCanary_26.1130.23.2922_x64__e60prshbsznhj'
const OLDER_FULL_NAME = 'NousResearch.HermesBundledCanary_26.1129.4.1000_x64__e60prshbsznhj'
const REACHED_WINRT = expect.objectContaining({ event: 'error', ok: false, error: 'the stager reached WinRT' })

const WAITING_FOR_CHECK = {
  event: 'progress',
  stage: 'fetch',
  percent: null,
  message: 'Waiting for Windows to finish checking this version of Hermes.'
}

const STAGING = {
  event: 'progress',
  stage: 'fetch',
  phase: 'staging',
  percent: null,
  message: 'Downloading and staging the Hermes update.'
}

/**
 * A fake Get-WinEvent over the AppXDeploymentServer validation events: (record id, event id, minutes after
 * 17:00, package). Windows returns the newest first and can log several events in one millisecond.
 * An 'unreadable' read throws.
 */
function fakeValidationLog(batches: Array<Array<[number, number, number, string]> | 'unreadable'>): string {
  const toPs = (batch: Array<[number, number, number, string]> | 'unreadable'): string =>
    batch === 'unreadable'
      ? `'unreadable'`
      : `@(${batch
          .map(
            ([recordId, id, minute, fullName]) =>
              `[pscustomobject]@{ RecordId = ${recordId}; Id = ${id}; TimeCreated = ([datetime]'2026-12-02T17:00:00Z').AddMinutes(${minute}); Message = 'Validation event ${id} on package ${fullName} with flags 0x102.' }`
          )
          .join(', ')})`

  return `
$global:reads = 0
function Get-WinEvent {
  param($FilterHashtable, $ErrorAction)
  $batches = New-Object System.Collections.Generic.List[object]
${batches.map(batch => `  $batches.Add(${toPs(batch)})`).join('\n')}
  $batch = $batches[[Math]::Min($global:reads, $batches.Count - 1)]
  $global:reads++
  if ($batch -is [string]) { throw 'The event log is busy.' }
  return $batch | Where-Object { $FilterHashtable.Id -contains $_.Id }
}
function Start-Sleep { param($Seconds) $global:slept++ }
`
}

describe.skipIf(!powershell)('stage-msix-update.ps1 before it stages anything', () => {
  // Faked Appx cmdlets: these paths end before the script loads WinRT. `prelude` defines more fakes.
  function runStager(
    publisher: string,
    targetVersion: string,
    prelude = ''
  ): { status: number | null; lines: unknown[]; stderr: string } {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), 'msix-stager-'))
    tempDirs.push(root)
    const quote = (value: string): string => `'${value.replaceAll("'", "''")}'`
    const wrapper = path.join(root, 'run.ps1')
    fs.writeFileSync(
      wrapper,
      `\uFEFF
function Get-AppxPackage {
  param($Name)
  return [pscustomobject]@{ Version = '26.1130.23.2922'; Publisher = 'CN=Nous Research, O=Nous Research'; PackageFamilyName = 'NousResearch.HermesBundledCanary_e60prshbsznhj'; PackageFullName = '${INSTALLED_FULL_NAME}'; Architecture = 'X64' }
}
function Add-Type { throw 'the stager reached WinRT' }
$global:slept = 0
${prelude}
& ${quote(realScriptPath)} -PackageUri '${CANARY_ENTRY.uri}' -IdentityName 'NousResearch.HermesBundledCanary' -Publisher ${quote(publisher)} -TargetVersion ${quote(targetVersion)}
$code = $LASTEXITCODE
[Console]::Error.WriteLine("slept=$global:slept")
exit $code
`,
      'utf8'
    )

    const result = spawnSync(powershell!, ['-NoProfile', '-NonInteractive', '-File', wrapper], {
      encoding: 'utf8',
      timeout: 30_000
    })

    return {
      status: result.status,
      stderr: result.stderr,
      lines: result.stdout
        .split(/\r?\n/)
        .filter(line => line.trim().startsWith('{'))
        .map(line => JSON.parse(line))
    }
  }

  it('refuses a descriptor whose publisher is not the installed one, which would deploy another family', () => {
    const { status, lines } = runStager('CN=Someone Else', '26.1201.2.4413')

    expect(status).toBe(2)
    expect(lines).toEqual([
      {
        event: 'error',
        ok: false,
        error: 'Descriptor publisher CN=Someone Else does not match the installed CN=Nous Research, O=Nous Research'
      }
    ])
  }, 30_000)

  it('waits while Windows checks the installed version, then stages', () => {
    const { status, lines, stderr } = runStager(
      'CN=Nous Research, O=Nous Research',
      '26.1201.2.4413',
      fakeValidationLog([
        [[1, 8100, 0, INSTALLED_FULL_NAME]],
        [[1, 8100, 0, INSTALLED_FULL_NAME]],
        [
          [4, 8101, 6, INSTALLED_FULL_NAME],
          [3, 8100, 6, INSTALLED_FULL_NAME],
          [2, 8101, 6, INSTALLED_FULL_NAME],
          [1, 8100, 0, INSTALLED_FULL_NAME]
        ]
      ])
    )

    expect(lines).toEqual([WAITING_FOR_CHECK, STAGING, REACHED_WINRT])
    expect(status).toBe(1)
    expect(stderr).toMatch(/^slept=1$/m)
  }, 30_000)

  it('keeps waiting through a failed read once a check is under way', () => {
    const { status, lines, stderr } = runStager(
      'CN=Nous Research, O=Nous Research',
      '26.1201.2.4413',
      fakeValidationLog([
        [[1, 8100, 0, INSTALLED_FULL_NAME]],
        'unreadable',
        [
          [2, 8101, 4, INSTALLED_FULL_NAME],
          [1, 8100, 0, INSTALLED_FULL_NAME]
        ]
      ])
    )

    expect(lines).toEqual([WAITING_FOR_CHECK, STAGING, REACHED_WINRT])
    expect(status).toBe(1)
    expect(stderr).toMatch(/^slept=1$/m)
  }, 30_000)

  it('gives up with Hermes still running when the check does not finish', () => {
    const clock = `
$global:now = [datetime]'2026-12-02T17:00:00Z'
function Get-Date { $global:now }
`

    const { status, lines, stderr } = runStager(
      'CN=Nous Research, O=Nous Research',
      '26.1201.2.4413',
      `${fakeValidationLog([[[1, 8100, 0, INSTALLED_FULL_NAME]]])}${clock}
function Start-Sleep { param($Seconds) $global:slept++; $global:now = $global:now.AddSeconds($Seconds) }
`
    )

    expect(lines).toEqual([
      WAITING_FOR_CHECK,
      {
        event: 'error',
        ok: false,
        error: 'Windows is still checking this version of Hermes. Try the update again in a few minutes.'
      }
    ])
    expect(status).toBe(1)
    expect(stderr).toMatch(/^slept=121$/m)
  }, 30_000)

  it('stages at once when the check is over or belongs to another version', () => {
    const { status, lines, stderr } = runStager(
      'CN=Nous Research, O=Nous Research',
      '26.1201.2.4413',
      fakeValidationLog([
        [
          [3, 8100, 5, OLDER_FULL_NAME],
          [2, 8104, 3, INSTALLED_FULL_NAME],
          [1, 8100, 0, INSTALLED_FULL_NAME]
        ]
      ])
    )

    expect(lines).toEqual([STAGING, REACHED_WINRT])
    expect(status).toBe(1)
    expect(stderr).toMatch(/^slept=0$/m)
  }, 30_000)

  it('stages at once when the deployment log cannot be read', () => {
    const { status, lines, stderr } = runStager(
      'CN=Nous Research, O=Nous Research',
      '26.1201.2.4413',
      `
function Get-WinEvent { param($FilterHashtable, $ErrorAction) throw 'No events were found that match the specified selection criteria.' }
function Start-Sleep { param($Seconds) $global:slept++ }
`
    )

    expect(lines).toEqual([STAGING, REACHED_WINRT])
    expect(status).toBe(1)
    expect(stderr).toMatch(/^slept=0$/m)
  }, 30_000)

  it('reports an already-current package without staging when the publisher matches', () => {
    const { status, lines } = runStager('CN=Nous Research, O=Nous Research', '26.1130.23.2922')

    expect(status).toBe(0)
    expect(lines).toEqual([{ event: 'done', ok: true, alreadyCurrent: true, version: '26.1130.23.2922' }])
  }, 30_000)
})

describe('stageMsixPackage', () => {
  it('returns null without spawning when the staging script is absent', async () => {
    let spawned = false

    const result = await stageMsixPackage(
      {
        descriptorFile: 'unused.appinstaller',
        descriptorUrl: FEED_URL,
        identityName: 'NousResearch.HermesBundledCanary',
        scriptPath: path.join(os.tmpdir(), 'does-not-exist-stage-msix-update.ps1')
      },
      {
        spawn: (): never => {
          spawned = true
          throw new Error('must not spawn')
        }
      }
    )

    expect(result).toBeNull()
    expect(spawned).toBe(false)
  })

  it('copies the script outside the package, streams progress, returns stagedFullName, and cleans up', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'msix-stage-test-'))
    tempDirs.push(dir)
    const descriptorFile = path.join(dir, 'update.appinstaller')
    fs.writeFileSync(descriptorFile, CANARY_BUNDLE_XML, 'utf8')

    const progress: StageMsixProgress[] = []
    let capturedStageDir = ''
    let capturedCommand = ''
    let capturedArgs: string[] = []

    const result = await stageMsixPackage(
      {
        descriptorFile,
        descriptorUrl: FEED_URL,
        identityName: 'NousResearch.HermesBundledCanary',
        scriptPath: realScriptPath,
        onProgress: event => progress.push(event)
      },
      {
        command: canaryReader,
        spawn: (command, args, opts): ChildProcess => {
          capturedCommand = command
          capturedArgs = args
          const copiedPath = args[args.indexOf('-File') + 1]
          capturedStageDir = path.dirname(copiedPath)
          expect(capturedStageDir).not.toBe(path.dirname(realScriptPath))
          expect(fs.readFileSync(copiedPath)).toEqual(fs.readFileSync(realScriptPath))

          return spawn(
            process.execPath,
            [
              '-e',
              `
              console.log(JSON.stringify({ event: 'progress', stage: 'fetch', percent: 45, message: 'Downloading update.' }));
              console.log(JSON.stringify({ event: 'done', ok: true, stagedFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj', version: '26.1201.2.4413' }));
              `
            ],
            opts
          )
        }
      }
    )

    expect(capturedCommand).toBe(POWERSHELL_PATH)
    expect(capturedArgs.slice(capturedArgs.indexOf('-Publisher'), capturedArgs.indexOf('-Publisher') + 2)).toEqual([
      '-Publisher',
      'CN=Nous Research, O=Nous Research'
    ])
    expect(capturedArgs).toEqual(
      buildStageMsixArgs(path.join(capturedStageDir, STAGE_MSIX_SCRIPT), {
        kind: 'MainBundle',
        name: 'NousResearch.HermesBundledCanary',
        publisher: 'CN=Nous Research, O=Nous Research',
        version: '26.1201.2.4413',
        uri: 'https://updates.example/releases/win32/canary/HermesBundled-26.1201.2.4413-win.msixbundle'
      })
    )
    expect(progress).toEqual([{ stage: 'fetch', percent: 45, message: 'Downloading update.' }])
    expect(result).toEqual({
      stagedFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj',
      version: '26.1201.2.4413',
      alreadyCurrent: false
    })
    expect(fs.existsSync(capturedStageDir)).toBe(false)
  })

  it('stages the script without fs.copyFile, which fails for EFS-encrypted resources on Windows 11 Home', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'msix-stage-efs-'))
    tempDirs.push(dir)
    const descriptorFile = path.join(dir, 'update.appinstaller')
    fs.writeFileSync(descriptorFile, CANARY_BUNDLE_XML, 'utf8')
    const copyFile = vi
      .spyOn(fs.promises, 'copyFile')
      .mockRejectedValue(
        Object.assign(new Error('UNKNOWN: unknown error, copyfile'), { code: 'UNKNOWN', errno: -4094 })
      )

    try {
      let copiedPath = ''
      const result = await stageMsixPackage(
        {
          descriptorFile,
          descriptorUrl: FEED_URL,
          identityName: 'NousResearch.HermesBundledCanary',
          scriptPath: realScriptPath
        },
        {
          command: canaryReader,
          spawn: (_command, args, opts): ChildProcess => {
            copiedPath = args[args.indexOf('-File') + 1]
            expect(fs.readFileSync(copiedPath)).toEqual(fs.readFileSync(realScriptPath))

            return spawn(
              process.execPath,
              [
                '-e',
                `
              console.log(JSON.stringify({ event: 'done', ok: true, stagedFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj', version: '26.1201.2.4413' }));
              `
              ],
              opts
            )
          }
        }
      )

      expect(copyFile).not.toHaveBeenCalled()
      expect(result).toEqual({
        stagedFullName: 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj',
        version: '26.1201.2.4413',
        alreadyCurrent: false
      })
      expect(fs.existsSync(path.dirname(copiedPath))).toBe(false)
    } finally {
      copyFile.mockRestore()
    }
  })

  describe('timeout', () => {
    afterEach((): void => {
      vi.useRealTimers()
    })

    const STAGED_FULL_NAME = 'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj'

    /** Starts stageMsixPackage against a stager child the test writes lines to, on a fake clock. */
    async function startStager(timeoutMs: number): Promise<{
      line: (payload: object) => void
      exit: (code: number) => void
      killed: () => boolean
      outcome: Promise<{ value?: unknown; error?: string }>
    }> {
      vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] })
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'msix-stage-timeout-'))
      tempDirs.push(dir)
      const descriptorFile = path.join(dir, 'update.appinstaller')
      fs.writeFileSync(descriptorFile, CANARY_BUNDLE_XML, 'utf8')

      const stdout = new EventEmitter()
      let killed = false

      const child = Object.assign(new EventEmitter(), {
        stdout,
        stderr: new EventEmitter(),
        kill: (): boolean => {
          killed = true

          return true
        }
      }) as unknown as ChildProcess

      let spawned: () => void = () => {}
      const started = new Promise<void>(resolve => (spawned = resolve))

      const outcome = stageMsixPackage(
        {
          descriptorFile,
          descriptorUrl: FEED_URL,
          identityName: CANARY_ENTRY.name,
          scriptPath: realScriptPath,
          timeoutMs
        },
        {
          command: canaryReader,
          spawn: (): ChildProcess => {
            spawned()

            return child
          }
        }
      ).then(
        value => ({ value }),
        (error: Error) => ({ error: error.message })
      )

      await started

      return {
        line: payload => stdout.emit('data', `${JSON.stringify(payload)}\n`),
        exit: code => child.emit('close', code, null),
        killed: () => killed,
        outcome
      }
    }

    it('gives the download its whole budget after the wait for Windows', async () => {
      const stager = await startStager(1000)

      stager.line(WAITING_FOR_CHECK)
      vi.advanceTimersByTime(900)
      stager.line(STAGING)
      vi.advanceTimersByTime(900)
      stager.line({ event: 'done', ok: true, stagedFullName: STAGED_FULL_NAME, version: '26.1201.2.4413' })
      stager.exit(0)

      expect(await stager.outcome).toEqual({
        value: { stagedFullName: STAGED_FULL_NAME, version: '26.1201.2.4413', alreadyCurrent: false }
      })
      expect(stager.killed()).toBe(false)
    })

    it('still stops a download that runs past the budget', async () => {
      const stager = await startStager(1000)

      stager.line(STAGING)
      vi.advanceTimersByTime(1000)

      expect(await stager.outcome).toEqual({ error: 'MSIX update staging timed out after 1s' })
      expect(stager.killed()).toBe(true)
    })

    it('counts the wait against the budget until staging starts', async () => {
      const stager = await startStager(1000)

      stager.line(WAITING_FOR_CHECK)
      vi.advanceTimersByTime(600)
      stager.line(WAITING_FOR_CHECK)
      vi.advanceTimersByTime(400)

      expect(await stager.outcome).toEqual({ error: 'MSIX update staging timed out after 1s' })
      expect(stager.killed()).toBe(true)
    })
  })

  it('surfaces WinRT staging errors with HRESULT and cleans up temp staging dir', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'msix-stage-err-'))
    tempDirs.push(dir)
    const descriptorFile = path.join(dir, 'update.appinstaller')
    fs.writeFileSync(descriptorFile, CANARY_BUNDLE_XML, 'utf8')
    let capturedStageDir = ''

    await expect(
      stageMsixPackage(
        {
          descriptorFile,
          descriptorUrl: FEED_URL,
          identityName: 'NousResearch.HermesBundledCanary',
          scriptPath: realScriptPath
        },
        {
          command: canaryReader,
          spawn: (_command, args, opts): ChildProcess => {
            capturedStageDir = path.dirname(args[args.indexOf('-File') + 1])

            return spawn(
              process.execPath,
              [
                '-e',
                `console.log(JSON.stringify({ event: 'error', ok: false, hresult: '0x80072EE7', error: 'Network unreachable' })); process.exit(1);`
              ],
              opts
            )
          }
        }
      )
    ).rejects.toThrow('Network unreachable (0x80072EE7)')

    expect(fs.existsSync(capturedStageDir)).toBe(false)
  })

  it('returns null so callers fall back to App Installer when staging is unsupported', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'msix-stage-unsup-'))
    tempDirs.push(dir)
    const descriptorFile = path.join(dir, 'update.appinstaller')
    fs.writeFileSync(descriptorFile, CANARY_BUNDLE_XML, 'utf8')

    const result = await stageMsixPackage(
      {
        descriptorFile,
        descriptorUrl: FEED_URL,
        identityName: 'NousResearch.HermesBundledCanary',
        scriptPath: realScriptPath
      },
      {
        command: canaryReader,
        spawn: (_command, _args, opts): ChildProcess =>
          spawn(
            process.execPath,
            [
              '-e',
              `console.log(JSON.stringify({ event: 'unsupported', ok: false, error: 'StagePackageOptions unavailable' })); process.exit(3);`
            ],
            opts
          )
      }
    )

    expect(result).toBeNull()
  })

  it('rejects a stagedFullName carrying shell metacharacters or a foreign identity', async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'msix-stage-badname-'))
    tempDirs.push(dir)
    const descriptorFile = path.join(dir, 'update.appinstaller')
    fs.writeFileSync(descriptorFile, CANARY_BUNDLE_XML, 'utf8')

    for (const badFullName of [
      'NousResearch.HermesBundledCanary_26.1201.2.4413_x64__e60prshbsznhj & calc',
      'OtherVendor.App_26.1201.2.4413_x64__e60prshbsznhj'
    ]) {
      await expect(
        stageMsixPackage(
          {
            descriptorFile,
            descriptorUrl: FEED_URL,
            identityName: 'NousResearch.HermesBundledCanary',
            scriptPath: realScriptPath
          },
          {
            command: canaryReader,
            spawn: (_command, _args, opts): ChildProcess =>
              spawn(
                process.execPath,
                [
                  '-e',
                  `console.log(JSON.stringify({ event: 'done', ok: true, stagedFullName: ${JSON.stringify(badFullName)}, version: '26.1201.2.4413' }));`
                ],
                opts
              )
          }
        )
      ).rejects.toThrow('Invalid staged MSIX package full name')
    }
  })
})
