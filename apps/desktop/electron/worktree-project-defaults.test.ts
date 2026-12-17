import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import { addIsolatedWorktree, ensureGitRepo } from './git-worktree-ops'

function scratch(): { lanes: string; other: string; repo: string; root: string } {
  const root = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-wt-projects-')))
  const [repo, other, lanes] = ['repo', 'other', 'lanes'].map(name => path.join(root, name))

  for (const dir of [repo, other, lanes]) {
    fs.mkdirSync(dir)
  }

  return { lanes, other, repo, root }
}

const trees = (repo: string) =>
  execFileSync('git', ['worktree', 'list', '--porcelain'], { cwd: repo })
    .toString()
    .split('\n')
    .filter((line: string) => line.startsWith('worktree '))

test('worktree_projects: an opted-in project starts its chat in a lane under its parent and prefix; others do not', async () => {
  const { lanes, other, repo, root } = scratch()

  try {
    await ensureGitRepo('git', repo)
    await ensureGitRepo('git', other)
    const projects = [{ branch_prefix: 'feat/', isolate: true, parent: lanes, path: repo }]

    const lane = await addIsolatedWorktree(repo, { name: 'task' }, 'git', 0, projects)

    assert.equal(lane?.branch, 'feat/task')
    assert.equal(path.dirname(lane!.path), lanes)
    assert.equal(fs.existsSync(path.join(repo, '.worktrees')), false)

    // A chat started inside that lane is already isolated.
    assert.equal(await addIsolatedWorktree(lane!.path, {}, 'git', 0, projects), null)
    // A project the profile does not list, and the same project under a
    // profile without the setting, start where they are.
    assert.equal(await addIsolatedWorktree(other, {}, 'git', 0, projects), null)
    assert.equal(await addIsolatedWorktree(repo, {}, 'git', 0, undefined), null)
    assert.equal(trees(other).length, 1)
  } finally {
    fs.rmSync(root, { force: true, recursive: true })
  }
})

test('worktree_projects: a missing parent folder refuses before git writes to the main checkout', async () => {
  const { repo, root } = scratch()

  try {
    await ensureGitRepo('git', repo)
    const gone = path.join(root, 'unmounted')
    const projects = [{ isolate: true, parent: gone, path: repo }]

    await assert.rejects(
      addIsolatedWorktree(repo, { name: 'task' }, 'git', 0, projects),
      /worktree_parent_unavailable/
    )
    assert.equal(trees(repo).length, 1)
    assert.equal(fs.existsSync(path.join(repo, '.git', 'worktrees')), false)
    assert.equal(fs.existsSync(gone), false)
  } finally {
    fs.rmSync(root, { force: true, recursive: true })
  }
})
