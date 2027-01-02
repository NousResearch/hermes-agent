import { chmodSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import path from 'node:path'

import { afterAll, describe, expect, it } from 'vitest'

import { lacksTool, runDeviceExec, toolsPrelude } from './executor'

describe.skipIf(process.platform === 'win32')('the tools Hermes supplies to commands on this computer', () => {
  const dir = mkdtempSync(path.join(tmpdir(), "device tools' "))
  afterAll(() => rmSync(dir, { force: true, recursive: true }))

  const program = (folder: string, name: string) => {
    mkdirSync(path.join(dir, folder), { recursive: true })
    writeFileSync(path.join(dir, folder, name), `#!/bin/sh\necho ${folder}\n`)
    chmodSync(path.join(dir, folder, name), 0o755)
    return path.join(dir, folder)
  }
  const ours = { commands: ['python3', 'python'], dir: program('ours', 'python3') }
  const run = async (command: string, PATH: string, more: object = {}) => {
    const spec = { command, env: { PATH }, isWindows: false, login: false, shell: '/bin/bash', spawnCwd: dir, timeoutMs: 20_000 }
    return (await runDeviceExec({ ...spec, tools: [ours], ...more }).done).output.trim()
  }

  it('fills in what is missing, for programs a command starts too, and never replaces the user’s own', async () => {
    expect(await run('python3', dir)).toBe('ours')
    expect(await run('/bin/bash -c python3', dir)).toBe('ours')
    expect(await run('python3', program('theirs', 'python3'))).toBe('theirs')
    // python.org on Windows installs only `python`: ours must not come before it.
    expect(await run('python', program('theirs-too', 'python'))).toBe('theirs-too')
  })

  it('does not count the Microsoft Store stand-in as Python', async () => {
    const store = program('AppData/Local/Microsoft/WindowsApps', 'python3')
    expect(await run('python3', store)).toBe('ours')
    // Windows lists the stand-in first, so the user's real Python is found but never runs.
    expect(await run('python3', `${store}:${program('theirs', 'python3')}`)).toBe('theirs')
    program('AppData/Local/Microsoft/WindowsApps', 'python')
    expect(await run('python; python3', `${store}:${program('theirs-too', 'python')}`)).toBe('theirs-too\nours')
  })

  it('keeps Python from the Microsoft Store, which has a versioned alias beside the stand-in’s names', async () => {
    const store = program('store/Microsoft/WindowsApps', 'python3')
    program('store/Microsoft/WindowsApps', 'python3.12.exe')
    expect(await run('python3', store)).toBe('store/Microsoft/WindowsApps')
  })

  it('passes the stand-in without moving the user’s other folders around', async () => {
    const store = program('AppData/Local/Microsoft/WindowsApps', 'python3')
    const first = program('first', 'node')
    const later = program('later', 'python3')
    program('later', 'node')
    expect(await run('python3; node', `${first}:${store}:${later}`)).toBe('later\nfirst')
  })

  it('comes back after a saved PATH replaces it, when the backend asks', async () => {
    const saved = `PATH=/nonexistent:${JSON.stringify(program('driver-old', 'x'))}`
    const cuaDriver = path.join(program('driver', 'cua-driver'), 'cua-driver')
    expect(await run(`${saved}; _hermes_device_tools; python3; cua-driver`, dir, { cuaDriver })).toBe('ours\ndriver')
    // A virtual environment the agent activated stays in front.
    const venv = program('venv', 'cua-driver')
    expect(await run(`PATH=${JSON.stringify(venv)}:$PATH; _hermes_device_tools; cua-driver`, dir, { cuaDriver })).toBe('venv')
    // Asked twice, PATH does not grow.
    expect(await run('a=$PATH; _hermes_device_tools; [ "$a" = "$PATH" ] && echo same', dir, { cuaDriver })).toBe('same')
  })

  it('says a tool is missing by the same rules', async () => {
    const lacks = (PATH: string, ...tools: string[][]) =>
      lacksTool(tools, { env: { PATH }, isWindows: false, shell: '/bin/bash', spawnCwd: dir })
    const python = ['python3', 'python']
    const theirs = program('theirs-too', 'python')
    const store = program('AppData/Local/Microsoft/WindowsApps', 'python3')
    expect(await lacks(`${store}:${theirs}`, python)).toBe(false)
    expect(await lacks(theirs, python, ['hermes-no-such-tool'])).toBe(true)
    expect(await lacksTool([python], { env: {}, isWindows: false, shell: '/bin/false', spawnCwd: dir })).toBe(true)
  })

  it('adds nothing to a command when there is nothing to supply', () => {
    expect(toolsPrelude({ tools: [] }, 'linux')).toBe('')
  })
})
