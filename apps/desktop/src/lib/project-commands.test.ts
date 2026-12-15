import { describe, expect, it } from 'vitest'

import { MAX_PROJECT_COMMAND_ENV } from '../../../shared/src/project-command-limits'

import { parseProjectCommands, projectCommandCwd } from './project-commands'

const file = (commands: unknown[]) => JSON.stringify({ commands })

describe('parseProjectCommands', () => {
  it('keeps this platform\'s commands with their folder and environment, and counts the rest', () => {
    const parsed = parseProjectCommands(
      file([
        { command: 'pnpm test', cwd: './apps//desktop/', env: { CI: '1' }, id: 'test', label: 'Desktop tests' },
        { command: 'make', id: 'mac-only', platforms: ['darwin'] },
        { command: 'cat /etc/passwd', cwd: '../outside', id: 'escape' },
        { command: 'x', cwd: '/abs', id: 'absolute' },
        { command: 'y', env: { 'BAD-NAME': '1' }, id: 'bad-env' },
        { command: 'again', id: 'test' },
        { id: 'no-command' }
      ]),
      'linux'
    )

    expect(parsed.commands).toEqual([
      { command: 'pnpm test', cwd: 'apps/desktop', env: { CI: '1' }, id: 'test', label: 'Desktop tests', platforms: [] }
    ])
    expect(parsed.otherPlatforms).toBe(1)
    expect(parsed.skipped).toBe(5)
    expect(parsed.error).toBeUndefined()
  })

  it('skips an entry with more environment settings than a run can pass, instead of trimming it', () => {
    const env = (count: number) => Object.fromEntries(Array.from({ length: count }, (_, i) => [`V${i}`, '1']))
    const parsed = parseProjectCommands(
      file([
        { command: 'ok', env: env(MAX_PROJECT_COMMAND_ENV), id: 'fits' },
        { command: 'too many', env: env(MAX_PROJECT_COMMAND_ENV + 1), id: 'over' }
      ]),
      'linux'
    )

    expect(parsed.commands.map(command => command.id)).toEqual(['fits'])
    expect(parsed.skipped).toBe(1)
  })

  it('marks an unusable file instead of guessing', () => {
    expect(parseProjectCommands('{', 'linux').error).toBe('invalid')
    expect(parseProjectCommands('{"commands": {}}', 'linux').error).toBe('invalid')
  })

  it('places a command folder under the worktree root', () => {
    expect(projectCommandCwd('/repo/.worktrees/a', 'apps/desktop')).toBe('/repo/.worktrees/a/apps/desktop')
    expect(projectCommandCwd('/repo', '')).toBe('/repo')
    expect(projectCommandCwd('C:\\repo', 'apps/desktop')).toBe('C:\\repo\\apps\\desktop')
  })
})
