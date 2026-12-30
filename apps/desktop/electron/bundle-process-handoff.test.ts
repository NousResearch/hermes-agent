import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, it } from 'vitest'

import { refreshLinuxBundledGatewayService, repairLinuxBundledGatewayService } from './bundle-process-handoff'

// Fedora Atomic: /home links to /var/home. Desktop sees $HOME; `hermes gateway install` writes the resolved path.
let base: string
let home: string
let realHome: string
let unit: string

const PRIVATE = 'hermes-agent/.hermes/bin/hermes'

const payload = (at: string, build: string): string =>
  path.join(at, '.local', 'share', 'hermes', 'bundles', build, 'agent-payload')

const unitText = (service: string, tools: string, exe = PRIVATE): string =>
  [
    '[Service]',
    `ExecStart="${service}/${exe}" "--profile" "work" "gateway" "run"`,
    `ExecStopPost=-"${service}/${exe}" "--run-module" "gateway.cgroup_cleanup"`,
    `Environment="PATH=/usr/bin:${tools}/tools/node/bin:/bin"`,
    ''
  ].join('\n')

beforeEach(() => {
  base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-symlink-home-')))
  // The link must be a suffix of the real path: that is what a plain text replacement gets wrong.
  realHome = path.join(base, 'var', base, 'home', 'u')
  fs.mkdirSync(realHome, { recursive: true })
  fs.symlinkSync(path.dirname(realHome), path.join(base, 'home'))
  home = path.join(base, 'home', 'u')
  unit = path.join(home, '.config', 'systemd', 'user', 'hermes-gateway.service')
  fs.mkdirSync(path.dirname(unit), { recursive: true })
  const launcher = path.join(payload(home, 'new'), 'bin', 'hermes')
  fs.mkdirSync(path.dirname(launcher), { recursive: true })
  fs.writeFileSync(launcher, '#!/bin/sh\nif [ "$1" = --run-module ]; then exit 0; fi\n', { mode: 0o755 })
})

afterEach(() => fs.rmSync(base, { recursive: true, force: true }))

const deps = () => ({ homeDir: home, env: {}, reloadDaemon: async () => undefined, log: () => undefined })

it.skipIf(process.platform === 'win32')('an update moves a unit that names the payload by its real path', async () => {
  // PATH keeps the other spelling: every spelling of the old payload has to move.
  fs.writeFileSync(unit, unitText(payload(realHome, 'old'), payload(home, 'old')))

  expect(
    await refreshLinuxBundledGatewayService(payload(home, 'new'), {
      ...deps(),
      previousPayloadDir: payload(home, 'old')
    })
  ).toBe(true)
  expect(fs.readFileSync(unit, 'utf8')).toBe(unitText(payload(home, 'new'), payload(home, 'new'), 'bin/hermes'))
})

it.skipIf(process.platform === 'win32')(
  'a relaunch repairs the unit an earlier update broke, and only that',
  async () => {
    const other = path.join(path.dirname(unit), 'hermes-gateway-other.service')
    const otherText = unitText(payload(realHome, 'other'), payload(realHome, 'other'))
    fs.writeFileSync(unit, unitText(payload(realHome, 'new'), payload(realHome, 'new')))
    fs.writeFileSync(other, otherText)

    expect(await repairLinuxBundledGatewayService(payload(home, 'new'), deps())).toBe(true)
    expect(fs.readFileSync(unit, 'utf8')).toBe(
      unitText(payload(realHome, 'new'), payload(realHome, 'new'), 'bin/hermes')
    )
    expect(fs.readFileSync(other, 'utf8')).toBe(otherText)
  }
)
