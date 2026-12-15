// @vitest-environment jsdom
import { act, renderHook } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import type { HermesProjectCommandsFile } from '@/global'
import { $currentCwd } from '@/store/session'

import { useProjectCommands } from './project-command-items'

const fileFor = (root: string, command: string): HermesProjectCommandsFile => ({
  file: `${root}/.hermes/commands.json`,
  platform: 'linux',
  project: '/repo/.git',
  root,
  sha256: `sha-${root}`,
  text: JSON.stringify({ commands: [{ command, id: 'test' }] })
})

// Each read waits until the test answers it, so the order reads finish in is the test's choice.
function deferredReads() {
  const pending: { cwd: string; answer: (file: HermesProjectCommandsFile | null) => void }[] = []

  Object.assign(window, {
    hermesDesktop: {
      git: {
        projectCommands: (cwd: string) =>
          new Promise<HermesProjectCommandsFile | null>(resolve => pending.push({ answer: resolve, cwd }))
      }
    }
  })

  return pending
}

const flush = () => act(() => new Promise(resolve => setTimeout(resolve, 0)))

afterEach(() => {
  $currentCwd.set('')
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('useProjectCommands', () => {
  it('never shows a worktree\'s commands after the folder moved to another, refreshes included', async () => {
    const reads = deferredReads()
    $currentCwd.set('/repo/.worktrees/a')
    const { result } = renderHook(() => useProjectCommands())

    act(() => result.current.refresh()) // the menu opening on worktree A
    act(() => $currentCwd.set('/repo/.worktrees/b'))
    await flush()

    const forB = reads.filter(read => read.cwd === '/repo/.worktrees/b')
    forB.forEach(read => read.answer(fileFor('/repo/.worktrees/b', 'echo b')))
    await flush()
    reads.filter(read => read.cwd === '/repo/.worktrees/a').forEach(read => read.answer(fileFor('/repo/.worktrees/a', 'echo a')))
    await flush()

    expect(result.current.state?.file.root).toBe('/repo/.worktrees/b')
    // A row runs in the folder its commands were read from.
    expect(result.current.cwd).toBe('/repo/.worktrees/b')
  })

  it('finds a commands file added after the first read when the window regains focus', async () => {
    const reads = deferredReads()
    $currentCwd.set('/repo')
    const { result } = renderHook(() => useProjectCommands())

    await flush()
    reads.shift()?.answer(null)
    await flush()
    expect(result.current.state).toBeNull()

    act(() => {
      window.dispatchEvent(new Event('focus'))
    })
    await flush()
    reads.shift()?.answer(fileFor('/repo', 'echo new'))
    await flush()

    expect(result.current.state?.commands[0]?.command).toBe('echo new')
  })
})
