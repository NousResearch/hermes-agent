import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, expect, it, vi } from 'vitest'

import { fileDiffVsHead, gitFor, repoStatus, reviewCommit, reviewList, reviewStage } from './git-review-ops'

const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'allow-config-'))

afterEach(() => {
  vi.restoreAllMocks()
  fs.rmSync(dir, { force: true, recursive: true })
})

it("authorizes the app's own git settings and nothing else", async () => {
  const git = (...args: string[]) => execFileSync('git', ['-C', dir, ...args], { stdio: 'pipe' })
  git('init', '-q')
  git('config', 'user.name', 'Test')
  git('config', 'user.email', 'test@example.com')
  // A repository whose own filter and hook names the reads pin off by name.
  git('config', 'filter.lfs.clean', 'cat')
  git('config', 'filter.lfs.required', 'true')
  git('config', 'hook.lint.command', 'true')
  git('config', 'hook.lint.event', 'pre-commit')
  fs.writeFileSync(path.join(dir, 'notes.md'), 'one\n')

  const warned = vi.spyOn(process, 'emitWarning').mockImplementation(() => undefined)
  const unlisted = () =>
    warned.mock.calls.map(([message]) => String(message)).filter(text => text.includes('simple-git'))

  await reviewStage(dir, 'notes.md', 'git')
  await reviewCommit(dir, 'Add notes', false, 'git')
  fs.writeFileSync(path.join(dir, 'notes.md'), 'two\n')
  expect(await repoStatus(dir, 'git')).toMatchObject({ files: [expect.objectContaining({ path: 'notes.md' })] })
  expect((await reviewList(dir, 'uncommitted', '', 'git')).files).toHaveLength(1)
  expect(await fileDiffVsHead(dir, 'notes.md', 'git')).toContain('+two')
  expect(unlisted()).toEqual([])

  // The guard still refuses a program setting the app never sets, and still names an unknown one.
  await expect(gitFor(dir, 'git').raw(['-c', 'diff.external=true', 'status'])).rejects.toThrow(/diff.external/i)
  await gitFor(dir, 'git').raw(['-c', 'hermes.unknown=true', 'status'])
  expect(unlisted()).toEqual([expect.stringContaining('hermes.unknown')])
})
