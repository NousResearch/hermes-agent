import { type ChildProcess, spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import {
  buildStageMsixArgs,
  parseAppInstallerDescriptor,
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

const tempDirs: string[] = []

afterEach((): void => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()

    if (dir) {
      fs.rmSync(dir, { recursive: true, force: true })
    }
  }
})

describe('parseAppInstallerDescriptor', () => {
  it('extracts MainBundle metadata when origin and identity match', () => {
    const parsed = parseAppInstallerDescriptor(
      `\uFEFF${CANARY_BUNDLE_XML}`,
      FEED_URL,
      'NousResearch.HermesBundledCanary'
    )

    expect(parsed).toEqual({
      kind: 'MainBundle',
      name: 'NousResearch.HermesBundledCanary',
      publisher: 'CN=Nous Research, O=Nous Research',
      version: '26.1201.2.4413',
      uri: 'https://updates.example/releases/win32/canary/HermesBundled-26.1201.2.4413-win.msixbundle'
    })
  })

  it('extracts MainPackage metadata and decodes XML entities', () => {
    const xml = `<!-- comment --><AppInstaller Version="0.0.2.0" Uri="${FEED_URL}">
      <MainPackage Name="NousResearch.HermesChannel1" Publisher="CN=Nous &amp; Co" Version="0.0.2.0" Uri="https://updates.example/releases/channel-builds/abc/win32/app.msix" />
    </AppInstaller>`

    expect(parseAppInstallerDescriptor(xml, FEED_URL, 'NousResearch.HermesChannel1')).toEqual({
      kind: 'MainPackage',
      name: 'NousResearch.HermesChannel1',
      publisher: 'CN=Nous & Co',
      version: '0.0.2.0',
      uri: 'https://updates.example/releases/channel-builds/abc/win32/app.msix'
    })
  })

  it('rejects DTD declarations, cross-origin URIs, bad versions, and identity mismatches', () => {
    expect(() =>
      parseAppInstallerDescriptor(`<!DOCTYPE AppInstaller [<!ENTITY x "y">]>${CANARY_BUNDLE_XML}`, FEED_URL)
    ).toThrow(/DTD/)

    const crossOrigin = CANARY_BUNDLE_XML.replace(
      'https://updates.example/releases/win32/canary/HermesBundled-26.1201.2.4413-win.msixbundle',
      'https://evil.example/HermesBundled-26.1201.2.4413-win.msixbundle'
    )

    expect(() => parseAppInstallerDescriptor(crossOrigin, FEED_URL)).toThrow(/origin mismatch/)

    const badVersion = CANARY_BUNDLE_XML.replaceAll('26.1201.2.4413', '26.99999.2.4413')
    expect(() => parseAppInstallerDescriptor(badVersion, FEED_URL)).toThrow(/Out-of-range/)

    expect(() => parseAppInstallerDescriptor(CANARY_BUNDLE_XML, FEED_URL, 'NousResearch.HermesBundled')).toThrow(
      /identity mismatch/
    )
  })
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

  it('returns null so callers fall back to App Installer when deferred staging is unsupported', async () => {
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
        spawn: (_command, _args, opts): ChildProcess =>
          spawn(
            process.execPath,
            [
              '-e',
              `console.log(JSON.stringify({ event: 'unsupported', ok: false, error: 'DeferRegistrationWhenPackagesAreInUse unavailable' })); process.exit(3);`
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
