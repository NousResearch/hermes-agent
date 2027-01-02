import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, expect, it } from 'vitest'

import {
  refreshLinuxBundledGatewayService,
  repairLinuxBundledGatewayService,
  rewriteSystemdBundlePayloadPaths
} from './bundle-process-handoff'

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

// Written by `hermes gateway install` for a payload below a folder named `100%`.
const PERCENT_UNIT = `[Unit]
Description=Hermes Agent Gateway - Messaging Platform Integration
After=network-online.target
Wants=network-online.target
StartLimitIntervalSec=0

[Service]
Type=simple
ExecStart="@BASE@/100%%/.local/share/hermes/bundles/1.0.2-old/agent-payload/hermes-agent/.hermes/bin/hermes" "gateway" "run"
WorkingDirectory=@BASE@/100%%/.local/share/hermes/bundles/1.0.2-old/agent-payload/hermes-agent
Environment="PATH=@BASE@/100%%/.local/share/hermes/bundles/1.0.2-old/agent-payload/hermes-agent/node_modules/.bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

Environment="HERMES_HOME=@BASE@/100%%/.hermes"
Environment="HERMES_SUPERVISED_CHILD=1"
Restart=always
RestartSec=5
RestartForceExitStatus=75
SuccessExitStatus=75
RestartPreventExitStatus=78
KillMode=mixed
KillSignal=SIGTERM
ExecReload=/bin/kill -USR1 $MAINPID
ExecStop=-"@BASE@/100%%/.local/share/hermes/bundles/1.0.2-old/agent-payload/hermes-agent/.hermes/bin/hermes" "--run-module" "gateway.systemd_stop_mark"
ExecStopPost=-"@BASE@/100%%/.local/share/hermes/bundles/1.0.2-old/agent-payload/hermes-agent/.hermes/bin/hermes" "--run-module" "gateway.cgroup_cleanup"
TimeoutStopSec=70
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=default.target
`

// The same unit from an older release: `%` is doubled in the commands only.
const OLDER_PERCENT_UNIT = PERCENT_UNIT.split('\n')
  .map(line => (/^(?:Environment|WorkingDirectory)=/.test(line) ? line.replaceAll('%%', '%') : line))
  .join('\n')

it.skipIf(process.platform === 'win32').each([
  ['current', PERCENT_UNIT],
  ['older release', OLDER_PERCENT_UNIT]
])(
  'an update finds and moves every line that names a payload below a percent folder (%s unit)',
  async (_name, text) => {
    const bundles = path.join(base, '100%', '.local', 'share', 'hermes', 'bundles')
    const next = path.join(bundles, '1.0.3-new', 'agent-payload')
    const launcher = path.join(payload(home, 'new'), 'bin', 'hermes')
    fs.mkdirSync(path.join(bundles, '1.0.2-old', 'agent-payload'), { recursive: true })
    fs.writeFileSync(
      path.join(bundles, '1.0.2-old', 'install-stamp.json'),
      JSON.stringify({
        payload: 'bundled',
        distribution: 'desktop-app',
        source: 'build',
        updateMechanism: 'electron-updater',
        tag: 'v1.0.2'
      })
    )
    fs.mkdirSync(path.join(next, 'bin'), { recursive: true })
    fs.copyFileSync(launcher, path.join(next, 'bin', 'hermes'))
    fs.writeFileSync(unit, text.replaceAll('@BASE@', base))

    expect(await refreshLinuxBundledGatewayService(next, deps())).toBe(true)

    const moved = PERCENT_UNIT.replaceAll('1.0.2-old', '1.0.3-new').replaceAll(PRIVATE, 'bin/hermes')
    const homeLine = /^Environment="HERMES_HOME=.*$/m // names no payload, so it stays as it was
    expect(fs.readFileSync(unit, 'utf8')).toBe(
      moved.replace(homeLine, () => homeLine.exec(text)![0]).replaceAll('@BASE@', base)
    )
  }
)

it('keeps a dollar sign single in Environment= and doubles it in commands', () => {
  const written = (build: string): string =>
    [
      `ExecStart="/srv/a$$b 100%%/${build}/bin/hermes" "gateway" "run"`,
      `WorkingDirectory=/srv/a$b 100%%/${build}`,
      `Environment="PATH=/usr/bin:/srv/a$b 100%%/${build}/tools"`
    ].join('\n')

  expect(rewriteSystemdBundlePayloadPaths(written('old'), '/srv/a$b 100%/new', '/srv/a$b 100%/old')).toBe(
    written('new')
  )
})
