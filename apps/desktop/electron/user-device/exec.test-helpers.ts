import { existsSync, mkdtempSync, rmSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { delimiter, join } from 'node:path'

import { afterAll } from 'vitest'

import { buildDeviceExecHost } from '../../scripts/build-device-exec-host.mjs'

import { deviceShell, realDescriptorHost } from './descriptor'
import { type DeviceExecSpec, runDeviceExec } from './executor'

const isWindows = process.platform === 'win32'

const shell = deviceShell(
  realDescriptorHost({
    appVersion: 'test',
    findOnPath: name => (process.env.PATH ?? '').split(delimiter).map(dir => join(dir, name)).find(existsSync) ?? null,
    hermesToolsDirs: []
  })
)

if (!shell) {
  throw new Error('These tests run real commands: install bash (on Windows, Git for Windows)')
}

const dir = mkdtempSync(join(tmpdir(), 'device exec '))
const host = isWindows ? buildDeviceExecHost({ distDir: dir }) : undefined

afterAll(() => rmSync(dir, { force: true, maxRetries: 3, recursive: true }))

/** This computer as the executor sees it: its own bash and, on Windows, a freshly built command host. */
export const thisComputer = {
  env: { PATH: process.env.PATH, SystemRoot: process.env.SystemRoot },
  isWindows,
  shell,
  spawnCwd: dir
}

export const runHere = (spec: DeviceExecSpec) => runDeviceExec(spec, host)
