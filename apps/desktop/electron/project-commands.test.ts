import { execFile, execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterAll, describe, expect, it } from 'vitest'

import { MAX_PROJECT_COMMAND_ENV } from '../../shared/src/project-command-limits'

import { oneShotRun, oneShotShellArgs, readProjectCommandsFile } from './project-commands'

const scratch = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-project-commands-'))
const git = (cwd: string, ...args: string[]) =>
  execFileSync('git', args, {
    cwd,
    env: { ...process.env, GIT_AUTHOR_EMAIL: 't@e.st', GIT_AUTHOR_NAME: 't', GIT_COMMITTER_EMAIL: 't@e.st', GIT_COMMITTER_NAME: 't' }
  })

afterAll(() => fs.rmSync(scratch, { force: true, recursive: true }))

describe('readProjectCommandsFile', () => {
  it('reads each worktree\'s own file under one shared project, and nothing outside git', async () => {
    const repo = path.join(scratch, 'repo')
    fs.mkdirSync(path.join(repo, '.hermes'), { recursive: true })
    fs.writeFileSync(path.join(repo, '.hermes', 'commands.json'), '{"commands":[]}')
    git(repo, 'init', '-q')
    git(repo, 'add', '.')
    git(repo, 'commit', '-qm', 'init')
    const lane = path.join(scratch, 'lane')
    git(repo, 'worktree', 'add', '-q', lane)
    fs.writeFileSync(path.join(lane, '.hermes', 'commands.json'), '{"commands":[{"id":"x","command":"true"}]}')
    fs.mkdirSync(path.join(lane, 'sub'))

    const main = await readProjectCommandsFile(repo, 'git', 'linux')
    const other = await readProjectCommandsFile(path.join(lane, 'sub'), 'git', 'linux')

    expect(main?.root).toBe(fs.realpathSync(repo))
    expect(other?.root).toBe(fs.realpathSync(lane))
    expect(other?.project).toBe(main?.project)
    expect(other?.text).toContain('"x"')
    expect(other?.sha256).not.toBe(main?.sha256)
    expect(await readProjectCommandsFile(scratch, 'git', 'linux')).toBeNull()
    expect(await readProjectCommandsFile(repo, null, 'linux')).toBeNull()
  })
})

describe('one-shot runs', () => {
  it('runs the command through the terminal\'s own shell so it exits with the command\'s status', () => {
    expect(oneShotShellArgs({ args: ['-il'], name: 'zsh' }, 'pnpm test')).toEqual(['-il', '-c', 'pnpm test'])
    expect(oneShotShellArgs({ args: ['-NoLogo'], name: 'pwsh.exe' }, 'pnpm test')).toEqual([
      '-NoLogo',
      '-Command',
      'pnpm test'
    ])
    expect(oneShotShellArgs({ args: [], name: 'cmd.exe' }, 'pnpm test')).toEqual(['/d', '/s', '/c', 'pnpm test'])
  })

  it('refuses an empty command and any environment it cannot pass whole, never a trimmed copy', () => {
    const env = (count: number) => Object.fromEntries(Array.from({ length: count }, (_, i) => [`V${i}`, String(i)]))

    expect(oneShotRun({ command: '  ' })).toBeNull()
    expect(oneShotRun('pnpm test')).toBeNull()
    expect(oneShotRun({ command: 'pnpm test', env: { CI: '1', 'A-B': '2' } })).toBeNull()
    expect(oneShotRun({ command: 'pnpm test', env: { CI: '1', N: 3 } })).toBeNull()
    expect(oneShotRun({ command: 'pnpm test', env: env(MAX_PROJECT_COMMAND_ENV + 1) })).toBeNull()
    expect(oneShotRun({ command: 'pnpm test', env: env(MAX_PROJECT_COMMAND_ENV) })?.env).toEqual(
      env(MAX_PROJECT_COMMAND_ENV)
    )
  })

  it.skipIf(process.platform === 'win32')('runs a reviewed command in its own worktree through sh with every env entry', async () => {
    const repo = path.join(scratch, 'run-repo')
    fs.mkdirSync(repo, { recursive: true })
    git(repo, 'init', '-q')
    git(repo, 'commit', '-q', '--allow-empty', '-m', 'init')
    const lane = path.join(scratch, 'run-lane')
    git(repo, 'worktree', 'add', '-q', lane)

    const env = Object.fromEntries(Array.from({ length: MAX_PROJECT_COMMAND_ENV }, (_, i) => [`PC_${i}`, String(i)]))
    const run = oneShotRun({ command: 'printf "%s %s" "$PWD" "$PC_63"; exit 3', env })!

    for (const root of [repo, lane]) {
      const out = await new Promise<{ code: null | number; stdout: string }>(resolve => {
        const child = execFile('sh', oneShotShellArgs({ args: [], name: 'sh' }, run.command), {
          cwd: root,
          env: { ...process.env, ...run.env }
        })
        let stdout = ''
        child.stdout?.on('data', chunk => (stdout += chunk))
        child.on('close', code => resolve({ code, stdout }))
      })

      expect(out).toEqual({ code: 3, stdout: `${fs.realpathSync(root)} 63` })
    }
  })
})
