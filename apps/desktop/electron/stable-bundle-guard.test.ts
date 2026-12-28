import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it } from 'vitest'

import type { InstallStamp } from './install-stamp'
import {
  bundleStampVersion,
  isStableBundledDesktop,
  isStableBundledStamp,
  readPayloadInstallStamp
} from './stable-bundle-guard'

const tempDirs: string[] = []

function makeTempDir(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-stable-guard-'))
  tempDirs.push(dir)

  return dir
}

afterEach(() => {
  while (tempDirs.length > 0) {
    const dir = tempDirs.pop()!
    fs.rmSync(dir, { recursive: true, force: true })
  }
})

function makeStableStamp(overrides: Partial<InstallStamp> = {}): InstallStamp {
  return {
    schemaVersion: 1,
    distribution: 'desktop-app',
    payload: 'bundled',
    source: 'build',
    tag: 'v0.25.0',
    commit: 'abc1234567890',
    commitDate: 1700000000,
    branch: 'main',
    builtAt: '2026-12-09T00:00:00Z',
    dirty: false,
    baseVersion: '0.25.0',
    displayVersion: '0.25.0',
    distance: 0,
    updateMechanism: 'electron-updater',
    ...overrides
  }
}

describe('isStableBundledStamp and isStableBundledDesktop', () => {
  it.each([
    ['macOS/Linux Stable bundled (electron-updater)', makeStableStamp({ updateMechanism: 'electron-updater' })],
    ['Windows sideload Stable MSIX (app-installer)', makeStableStamp({ updateMechanism: 'app-installer' })],
    ['Windows Store Stable MSIX (microsoft-store)', makeStableStamp({ updateMechanism: 'microsoft-store' })]
  ])('accepts %s', (_label, stamp) => {
    expect(isStableBundledStamp(stamp)).toBe(true)
    expect(isStableBundledDesktop({ isPackaged: true, stamp, env: {}, argv: ['Hermes'] })).toBe(true)
  })

  it.each([
    ['null stamp (dev/source)', null],
    ['Official Canary tag', makeStableStamp({ tag: 'canary.20261209T120000Z-v0.25.0' })],
    ['Canary tag', makeStableStamp({ tag: 'v0.25.0-canary.20261209T120000Z' })],
    ['Canary build metadata tag', makeStableStamp({ tag: 'v0.25.0+canary.20261209T120000Z' })],
    [
      'Canary CLI command name',
      makeStableStamp({
        runtime: {
          repoDir: 'repo',
          toolsDir: 'tools',
          storePython: 'py',
          sitePackages: 'sp',
          commands: { hermes: 'bin/hermes-canary' }
        }
      })
    ],
    ['commit build', makeStableStamp({ source: 'commit-build', updateMechanism: 'external', tag: null })],
    [
      'custom channel build',
      makeStableStamp({
        source: 'channel-build',
        channelBuild: {
          schema: 1,
          buildId: 'b1',
          channel: 'pr-123',
          sequence: 1,
          repository: 'NousResearch/hermes-agent',
          commit: 'abc1234',
          sourceVersion: '0.25.0',
          version: '0.25.0-pr.1',
          windowsVersion: '0.25.0.1',
          identity: {
            token: 'pr123',
            displayName: 'Hermes Agent PR123',
            appId: 'com.nousresearch.hermes-agent.pr123',
            appNamePascal: 'HermesAgentPR123',
            artifactNamePascal: 'HermesBundledPR123',
            cliName: 'hermes-pr123',
            windowsExecutableName: 'HermesAgentPR123.exe',
            msixAppIdWithOrg: 'NousResearch.HermesAgentPR123'
          },
          bundleEnv: {},
          publicBase: 'https://downloads.example.com'
        }
      })
    ],
    ['Light desktop app', makeStableStamp({ payload: 'light' })],
    ['Bootstrap desktop app', makeStableStamp({ payload: 'bootstrap' })],
    ['Nix steward', makeStableStamp({ source: 'nix', updateMechanism: 'external' })],
    ['Docker steward', makeStableStamp({ source: 'docker', updateMechanism: 'external' })],
    ['External update mechanism', makeStableStamp({ updateMechanism: 'external' })]
  ])('rejects %s', (_label, stamp) => {
    expect(isStableBundledStamp(stamp)).toBe(false)
    expect(isStableBundledDesktop({ isPackaged: true, stamp, env: {}, argv: ['Hermes'] })).toBe(false)
  })

  it('rejects unpackaged dev launches and CI/automated launches', () => {
    const stable = makeStableStamp()

    expect(isStableBundledDesktop({ isPackaged: false, stamp: stable, env: {}, argv: ['Hermes'] })).toBe(false)
    expect(isStableBundledDesktop({ isPackaged: true, stamp: stable, env: { CI: '1' }, argv: ['Hermes'] })).toBe(false)
    expect(
      isStableBundledDesktop({ isPackaged: true, stamp: stable, env: { GITHUB_ACTIONS: 'true' }, argv: ['Hermes'] })
    ).toBe(false)
    expect(
      isStableBundledDesktop({
        isPackaged: true,
        stamp: stable,
        env: { HERMES_DESKTOP_USER_DATA_DIR: '/tmp/test-ud' },
        argv: ['Hermes']
      })
    ).toBe(false)
    expect(
      isStableBundledDesktop({
        isPackaged: true,
        stamp: stable,
        env: {},
        argv: ['Hermes', '--remote-debugging-port=9222']
      })
    ).toBe(false)
  })
})

describe('bundleStampVersion and readPayloadInstallStamp', () => {
  it('extracts normalized SemVer from tag, displayVersion, baseVersion, or fallback', () => {
    expect(bundleStampVersion({ tag: 'v0.25.0' })).toBe('0.25.0')
    expect(bundleStampVersion({ tag: 'v0.0.0', displayVersion: '0.24.1' })).toBe('0.24.1')
    expect(bundleStampVersion({ tag: null, baseVersion: '0.23.0' })).toBe('0.23.0')
    expect(bundleStampVersion(null, '0.22.0')).toBe('0.22.0')
    expect(bundleStampVersion(null, '0.0.0')).toBeNull()
  })

  it('reads install-stamp.json from standard payload layouts', () => {
    const dir = makeTempDir()
    const payloadA = path.join(dir, 'a', 'agent-payload')
    fs.mkdirSync(path.join(payloadA, 'hermes-agent'), { recursive: true })
    fs.writeFileSync(
      path.join(payloadA, 'hermes-agent', 'install-stamp.json'),
      JSON.stringify(makeStableStamp({ tag: 'v0.25.0' })),
      'utf8'
    )

    const payloadB = path.join(dir, 'b', 'agent-payload')
    fs.mkdirSync(path.join(payloadB, 'repo'), { recursive: true })
    fs.writeFileSync(
      path.join(payloadB, 'repo', 'install-stamp.json'),
      JSON.stringify(makeStableStamp({ tag: 'v0.24.0' })),
      'utf8'
    )

    expect(bundleStampVersion(readPayloadInstallStamp(payloadA))).toBe('0.25.0')
    expect(bundleStampVersion(readPayloadInstallStamp(payloadB))).toBe('0.24.0')
    expect(readPayloadInstallStamp(path.join(dir, 'missing'))).toBeNull()
  })
})
