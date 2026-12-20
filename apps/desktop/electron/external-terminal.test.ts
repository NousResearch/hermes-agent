import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import {
  buildTerminalScript,
  isOpenInTerminalRequest,
  launchExternalTerminal,
  posixQuote,
  resolveTerminalLaunch,
  terminalScriptEnv,
  terminalScriptExtension,
  tuiResumeArgs,
  windowsQuote
} from './external-terminal'

test('a missing terminal rejects with the spawn error for the IPC handler', async () => {
  await assert.rejects(
    launchExternalTerminal({ command: path.join(process.execPath, '..', 'missing-hermes-terminal'), args: [] }),
    { code: 'ENOENT' }
  )
})

test('launch resolves while the terminal is still running', async () => {
  const child = await launchExternalTerminal({ command: process.execPath, args: ['-e', 'setTimeout(() => {}, 30000)'] })
  try {
    assert.ok(child.pid)
    assert.equal(child.exitCode, null)
  } finally {
    child.kill()
  }
})

const never = () => null
const always = (command: string) => `/usr/bin/${command}`

test('tuiResumeArgs resumes the session in the TUI', () => {
  assert.deepEqual(tuiResumeArgs('20260814_101010_abc123'), ['--tui', '--resume', '20260814_101010_abc123'])
})

test('tuiResumeArgs pins the profile ahead of the mode flag', () => {
  assert.deepEqual(tuiResumeArgs('sess', 'work'), ['--profile', 'work', '--tui', '--resume', 'sess'])
})

test('posixQuote survives embedded single quotes', () => {
  assert.equal(posixQuote("/tmp/o'brien"), `'/tmp/o'\\''brien'`)
})

test('windowsQuote doubles embedded quotes', () => {
  assert.equal(windowsQuote('C:\\a "b"'), '"C:\\a ""b"""')
})

test('windowsQuote doubles % so a batch script cannot expand %VAR% in a value', () => {
  assert.equal(windowsQuote('sess-%COMSPEC%'), '"sess-%%COMSPEC%%"')

  const script = buildTerminalScript({
    args: ['--tui', '--resume', 'sess-%USERPROFILE%'],
    command: 'C:\\hermes\\hermes.exe',
    cwd: 'C:\\Users\\b\\100%',
    env: { HERMES_NOTE: '50%off' },
    platform: 'win32'
  })

  assert.deepEqual(script.split('\r\n'), [
    '@echo off',
    'cd /d "C:\\Users\\b\\100%%"',
    'set "HERMES_NOTE=50%%off"',
    '"C:\\hermes\\hermes.exe" "--tui" "--resume" "sess-%%USERPROFILE%%"',
    ''
  ])
})

test('terminalScriptEnv drops PATH in any casing and keeps the rest', () => {
  const env = terminalScriptEnv(
    { Path: 'C:\\junk', PATH: '/junk', PYTHONPATH: '/repo', PYTHONUTF8: '1' },
    '/home/b/.hermes'
  )

  assert.deepEqual(env, { PYTHONPATH: '/repo', PYTHONUTF8: '1', HERMES_HOME: '/home/b/.hermes' })
})

test('terminalScriptEnv skips empty values and an absent home', () => {
  assert.deepEqual(terminalScriptEnv({ PYTHONPATH: '' }), {})
})

test('buildTerminalScript execs the resolved runtime with its env', () => {
  const script = buildTerminalScript({
    args: ['-m', 'hermes_cli.main', '--tui', '--resume', 'sess'],
    command: '/home/b/.hermes/hermes-agent/venv/bin/python',
    cwd: "/home/b/o'brien",
    env: { PYTHONPATH: '/home/b/.hermes/hermes-agent' },
    platform: 'darwin'
  })

  assert.equal(
    script,
    [
      '#!/bin/sh',
      `cd '/home/b/o'\\''brien' || exit 1`,
      `export PYTHONPATH='/home/b/.hermes/hermes-agent'`,
      `exec '/home/b/.hermes/hermes-agent/venv/bin/python' '-m' 'hermes_cli.main' '--tui' '--resume' 'sess'`,
      ''
    ].join('\n')
  )
})

test('buildTerminalScript emits a cmd script on Windows', () => {
  const script = buildTerminalScript({
    args: ['--tui', '--resume', 'sess'],
    command: 'C:\\hermes\\venv\\Scripts\\hermes.exe',
    cwd: 'C:\\Users\\b',
    env: { PYTHONUTF8: '1' },
    platform: 'win32'
  })

  assert.deepEqual(script.split('\r\n'), [
    '@echo off',
    'cd /d "C:\\Users\\b"',
    'set "PYTHONUTF8=1"',
    '"C:\\hermes\\venv\\Scripts\\hermes.exe" "--tui" "--resume" "sess"',
    ''
  ])
})

test('buildTerminalScript refuses control characters so no value can add a launcher line', () => {
  const withLineBreak = 'safe-value\r\n@echo extra-line'

  const base = {
    args: ['--tui', '--resume', 'sess'],
    command: 'C:\\hermes\\hermes.exe',
    cwd: 'C:\\Users\\b',
    env: { PYTHONUTF8: '1' },
    platform: 'win32' as const
  }

  const unsafeBuilders = [
    () => buildTerminalScript({ ...base, args: ['--tui', '--resume', withLineBreak] }),
    () => buildTerminalScript({ ...base, command: withLineBreak }),
    () => buildTerminalScript({ ...base, cwd: withLineBreak }),
    () => buildTerminalScript({ ...base, env: { PYTHONPATH: withLineBreak } }),
    () => buildTerminalScript({ ...base, env: { [withLineBreak]: 'value' } })
  ]

  for (const build of unsafeBuilders) {
    assert.throws(build, /contains control characters/)
  }
})

test('isOpenInTerminalRequest refuses control characters in the session id, profile and cwd', () => {
  const withLineBreak = 'safe-value\r\n@echo extra-line'

  assert.equal(isOpenInTerminalRequest('20260814_101010_abc123', { cwd: 'C:\\Users\\b', profile: 'work' }), true)
  assert.equal(isOpenInTerminalRequest('agent:main:legacy/session id_2026'), true)
  assert.equal(isOpenInTerminalRequest('   '), false)
  assert.equal(isOpenInTerminalRequest(42), false)
  assert.equal(isOpenInTerminalRequest(withLineBreak), false)
  assert.equal(isOpenInTerminalRequest('sess\u0085'), false)
  assert.equal(isOpenInTerminalRequest('sess', { profile: withLineBreak }), false)
  assert.equal(isOpenInTerminalRequest('sess', { cwd: withLineBreak }, 'win32'), false)
})

test.skipIf(process.platform === 'win32')('a POSIX working directory with a tab still opens through /bin/sh', () => {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'open-in-terminal-'))

  try {
    const cwd = path.join(root, 'a\tb')
    fs.mkdirSync(cwd)

    const script = buildTerminalScript({ args: [], command: 'pwd', cwd, platform: process.platform })
    const run = spawnSync('/bin/sh', [], { encoding: 'utf8', input: script })

    assert.equal(run.status, 0, run.stderr)
    assert.equal(run.stdout, `${cwd}\n`)
  } finally {
    fs.rmSync(root, { force: true, recursive: true })
  }
})

test('the POSIX launcher refuses only NUL in values, which /bin/sh cannot carry', () => {
  const spec = {
    args: ['--resume', 'sess'],
    command: '/usr/bin/hermes',
    cwd: '/home/b/a\tb',
    platform: 'linux' as const
  }

  assert.match(buildTerminalScript(spec), /^cd '\/home\/b\/a\tb' \|\| exit 1$/m)
  assert.throws(() => buildTerminalScript({ ...spec, cwd: '/home/b/a\u0000b' }), /cwd contains control characters/)
  assert.throws(() => buildTerminalScript({ ...spec, env: { 'A\nB': 'value' } }), /environment key contains/)
  assert.throws(() => buildTerminalScript({ ...spec, cwd: 'C:\\a\tb', platform: 'win32' }), /cwd contains control/)
})

test('isOpenInTerminalRequest accepts a POSIX cwd with a tab but not a Windows one', () => {
  assert.equal(isOpenInTerminalRequest('sess', { cwd: '/home/b/a\tb' }, 'linux'), true)
  assert.equal(isOpenInTerminalRequest('sess', { cwd: '/home/b/a\u0000b' }, 'linux'), false)
  assert.equal(isOpenInTerminalRequest('sess', { cwd: 'C:\\a\tb' }, 'win32'), false)
  assert.equal(isOpenInTerminalRequest('se\tss', { cwd: '/home/b' }, 'linux'), false)
  assert.equal(isOpenInTerminalRequest('sess', { profile: 'wo\trk' }, 'linux'), false)
})

test('terminalScriptExtension matches what the platform binds to a terminal', () => {
  assert.equal(terminalScriptExtension('darwin'), '.command')
  assert.equal(terminalScriptExtension('win32'), '.cmd')
  assert.equal(terminalScriptExtension('linux'), '.sh')
})

test('macOS opens the script with no -a so LaunchServices picks the user handler', () => {
  assert.deepEqual(resolveTerminalLaunch({ findOnPath: never, platform: 'darwin', scriptPath: '/tmp/x.command' }), {
    command: 'open',
    args: ['/tmp/x.command']
  })
})

test('Windows prefers Windows Terminal and falls back to a cmd console', () => {
  assert.deepEqual(
    resolveTerminalLaunch({
      findOnPath: command => (command === 'wt.exe' ? 'C:\\wt.exe' : null),
      platform: 'win32',
      scriptPath: 'C:\\x.cmd'
    }),
    { command: 'C:\\wt.exe', args: ['cmd.exe', '/k', 'C:\\x.cmd'] }
  )

  assert.deepEqual(resolveTerminalLaunch({ findOnPath: never, platform: 'win32', scriptPath: 'C:\\x.cmd' }), {
    command: 'cmd.exe',
    args: ['/c', 'start', '', 'cmd.exe', '/k', 'C:\\x.cmd']
  })
})

test("Linux leads with the user's x-terminal-emulator alternative", () => {
  assert.deepEqual(resolveTerminalLaunch({ findOnPath: always, platform: 'linux', scriptPath: '/tmp/x.sh' }), {
    command: '/usr/bin/x-terminal-emulator',
    args: ['-e', '/bin/sh', '/tmp/x.sh']
  })
})

test('Linux falls down the emulator ladder and omits a flagless terminal', () => {
  const onlyKitty = (command: string) => (command === 'kitty' ? '/usr/bin/kitty' : null)

  assert.deepEqual(resolveTerminalLaunch({ findOnPath: onlyKitty, platform: 'linux', scriptPath: '/tmp/x.sh' }), {
    command: '/usr/bin/kitty',
    args: ['/bin/sh', '/tmp/x.sh']
  })
})

test('Linux with no emulator installed reports no launch', () => {
  assert.equal(resolveTerminalLaunch({ findOnPath: never, platform: 'linux', scriptPath: '/tmp/x.sh' }), null)
})

test('tuiResumeArgs drops a profile value that is not a valid profile id', () => {
  // A non-slug (numeric roster id, display label) must never cross into the
  // TUI launch argv — the CLI used to str()-coerce it into profiles/0 (#88842).
  assert.deepEqual(tuiResumeArgs('sess', 0 as unknown as string), ['--tui', '--resume', 'sess'])
  assert.deepEqual(tuiResumeArgs('sess', ''), ['--tui', '--resume', 'sess'])
  assert.deepEqual(tuiResumeArgs('sess', 'Not A Slug!'), ['--tui', '--resume', 'sess'])
})

test('tuiResumeArgs normalizes a valid profile id like the CLI', () => {
  assert.deepEqual(tuiResumeArgs('sess', 'Work'), ['--profile', 'work', '--tui', '--resume', 'sess'])
})
