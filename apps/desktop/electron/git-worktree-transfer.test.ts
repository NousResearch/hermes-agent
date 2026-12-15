import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, test } from 'vitest'

import { addWorktree } from './git-worktree-ops'
import type { TransferError } from './git-worktree-transfer'
import { handoffTargets, handoffWork, previewHandoff, seedCandidates } from './git-worktree-transfer'

const ID = ['-c', 'user.email=t@example.com', '-c', 'user.name=T']
const cleanups: string[] = []

const sh = (cwd: string, ...args: string[]) => execFileSync('git', [...ID, ...args], { cwd, encoding: 'utf8' })
// The main checkout lists its linked worktrees' folder as untracked: not anyone's work.
const status = (cwd: string) =>
  sh(cwd, 'status', '--porcelain=v1', '--untracked-files=all')
    .split('\n')
    .filter((line: string) => line && !line.includes('.worktrees/'))
    .join('\n')
const branchOf = (cwd: string) => sh(cwd, 'branch', '--show-current').trim()
const read = (cwd: string, file: string) => fs.readFileSync(path.join(cwd, file), 'utf8')

afterEach(() => {
  for (const dir of cleanups.splice(0)) {
    fs.chmodSync(dir, 0o755)
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

// A repo on `main` with a linked worktree on `feat` (one commit ahead) whose
// work is staged, unstaged, untracked and ignored, all at once.
function repoWithWorktree() {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-handoff-')))
  cleanups.push(base)
  const main = path.join(base, 'repo')
  fs.mkdirSync(main)
  sh(main, 'init', '-q', '-b', 'main')
  fs.writeFileSync(path.join(main, '.gitignore'), '.env\n')
  fs.writeFileSync(path.join(main, 'a.txt'), 'one\n')
  fs.writeFileSync(path.join(main, 'b.txt'), 'two\n')
  sh(main, 'add', '.')
  sh(main, 'commit', '-qm', 'init')
  const wt = path.join(main, '.worktrees', 'feat')
  sh(main, 'worktree', 'add', '-q', '-b', 'feat', wt)
  fs.writeFileSync(path.join(wt, 'c.txt'), 'three\n')
  sh(wt, 'add', 'c.txt')
  sh(wt, 'commit', '-qm', 'feat commit')
  fs.writeFileSync(path.join(wt, 'a.txt'), 'one\nstaged\n')
  sh(wt, 'add', 'a.txt')
  fs.writeFileSync(path.join(wt, 'b.txt'), 'two\nunstaged\n')
  fs.writeFileSync(path.join(wt, 'new.txt'), 'untracked\n')
  fs.writeFileSync(path.join(wt, '.env'), 'SECRET=1\n')

  return { main, wt }
}

test('a worktree hands its branch and work to the main checkout and back, staged state kept', async () => {
  const { main, wt } = repoWithWorktree()
  const before = status(wt)

  const preview = await previewHandoff(wt, main, 'git')
  assert.deepEqual(preview.blockers, [])
  assert.equal(preview.ahead, 1)
  assert.deepEqual(preview.changes.map(change => `${change.status}:${change.path}:${change.staged}`).sort(), [
    'modified:a.txt:true',
    'modified:b.txt:false',
    'untracked:new.txt:false'
  ])

  const moved = await handoffWork(wt, main, 'git')
  assert.equal(moved.branch, 'feat')
  assert.match(moved.recoveryRef, /^refs\/hermes\/handoff\/feat\//)
  assert.equal(branchOf(main), 'feat')
  assert.equal(status(main), before)
  assert.equal(read(main, 'b.txt'), 'two\nunstaged\n')
  // The source is left clean and detached; the ignored secret never moves.
  assert.equal(branchOf(wt), '')
  assert.equal(status(wt), '')
  assert.equal(read(wt, '.env'), 'SECRET=1\n')
  assert.equal(fs.existsSync(path.join(main, '.env')), false)

  const targets = await handoffTargets(main, 'git')
  assert.deepEqual(targets?.back, { branch: 'feat', path: wt })

  await handoffWork(main, wt, 'git')
  assert.equal(branchOf(wt), 'feat')
  assert.equal(status(wt), before)
  // The main checkout returns to the branch it had before the work arrived.
  assert.equal(branchOf(main), 'main')
  assert.equal(status(main), '')
})

test('a dirty overlapping destination refuses before anything changes', async () => {
  const { main, wt } = repoWithWorktree()
  fs.writeFileSync(path.join(main, 'b.txt'), 'two\nmine\n')
  const [mainBefore, wtBefore] = [status(main), status(wt)]

  const preview = await previewHandoff(wt, main, 'git')
  assert.deepEqual(preview.blockers, [{ code: 'destination-dirty', overlapping: ['b.txt'], paths: ['b.txt'] }])

  await assert.rejects(handoffWork(wt, main, 'git'), (err: TransferError) => err.code === 'blocked')
  assert.equal(status(main), mainBefore)
  assert.equal(status(wt), wtBefore)
  assert.equal(branchOf(main), 'main')
  assert.equal(branchOf(wt), 'feat')
  assert.equal(sh(main, 'for-each-ref', 'refs/hermes').trim(), '')
})

test('a failure after the source was cleared unwinds both checkouts and keeps a recovery ref', async () => {
  const { main, wt } = repoWithWorktree()
  const before = status(wt)
  // The destination cannot write its files, so checking the branch out fails.
  fs.chmodSync(main, 0o555)
  cleanups.unshift(main)

  await assert.rejects(handoffWork(wt, main, 'git'), (err: TransferError) => {
    assert.equal(err.code, 'unwound', err.message)
    assert.match(err.recoveryRef ?? '', /^refs\/hermes\/handoff\/feat\//)

    return true
  })
  fs.chmodSync(main, 0o755)
  assert.equal(branchOf(wt), 'feat')
  assert.equal(status(wt), before)
  assert.equal(branchOf(main), 'main')
  assert.equal(status(main), '')
})

test('a step that fails halfway is itself undone: the cleared source gets every edit back', async () => {
  const { main, wt } = repoWithWorktree()
  // Clearing the source resets tracked edits, then cannot delete this file.
  fs.mkdirSync(path.join(wt, 'sub'))
  fs.writeFileSync(path.join(wt, 'sub', 'u.txt'), 'stuck\n')
  const before = status(wt)
  fs.chmodSync(path.join(wt, 'sub'), 0o555)

  try {
    await assert.rejects(handoffWork(wt, main, 'git'), (err: TransferError) => err.code === 'unwound')
  } finally {
    fs.chmodSync(path.join(wt, 'sub'), 0o755)
  }

  assert.equal(branchOf(wt), 'feat')
  assert.equal(status(wt), before)
  assert.equal(read(wt, 'a.txt'), 'one\nstaged\n')
  assert.equal(read(wt, 'b.txt'), 'two\nunstaged\n')
  assert.equal(read(wt, 'new.txt'), 'untracked\n')
  assert.equal(branchOf(main), 'main')
  assert.equal(status(main), '')
})

test('two windows moving the same work at once: one moves it, the other is refused, nothing is lost', async () => {
  const { main, wt } = repoWithWorktree()
  const before = status(wt)

  const results = await Promise.allSettled([handoffWork(wt, main, 'git'), handoffWork(wt, main, 'git')])
  const codes = results.map(r => (r.status === 'fulfilled' ? 'ok' : (r.reason as TransferError).code)).sort()

  assert.deepEqual(codes, ['blocked', 'ok'])
  assert.equal(branchOf(main), 'feat')
  assert.equal(status(main), before)
  assert.equal(read(main, 'b.txt'), 'two\nunstaged\n')
  assert.equal(status(wt), '')
})

test('an ignored destination file the branch would replace refuses the move and is kept', async () => {
  const { main, wt } = repoWithWorktree()
  // `feat` tracks a file the main checkout keeps as an ignored local file.
  fs.writeFileSync(path.join(wt, '.env'), 'FROM_FEAT=1\n')
  sh(wt, 'add', '-f', '.env')
  sh(wt, 'commit', '-qm', 'track env')
  fs.writeFileSync(path.join(main, '.env'), 'MINE=1\n')
  const wtBefore = status(wt)

  const preview = await previewHandoff(wt, main, 'git')
  assert.deepEqual(preview.blockers, [{ code: 'destination-dirty', overlapping: [], paths: ['.env'] }])
  await assert.rejects(handoffWork(wt, main, 'git'), (err: TransferError) => err.code === 'blocked')
  assert.equal(read(main, '.env'), 'MINE=1\n')
  assert.equal(branchOf(main), 'main')
  assert.equal(status(wt), wtBefore)
})

test('moving work back returns the main checkout to the branch it had, read from any subfolder', async () => {
  const { main, wt } = repoWithWorktree()
  sh(main, 'switch', '-q', '-c', 'release/2.1')
  const before = status(wt)

  await handoffWork(wt, main, 'git')
  assert.equal(branchOf(main), 'feat')

  // From a main-checkout subfolder Git reports the common dir relative to it.
  const deep = path.join(main, 'deep', 'er')
  fs.mkdirSync(deep, { recursive: true })
  const targets = await handoffTargets(deep, 'git')
  assert.equal(targets?.isMain, true)
  assert.deepEqual(targets?.back, { branch: 'feat', path: wt })

  await handoffWork(main, wt, 'git')
  assert.equal(branchOf(wt), 'feat')
  assert.equal(status(wt), before)
  assert.equal(branchOf(main), 'release/2.1')
})

test('seed filenames are literal: a wildcard-looking name copies only itself', async () => {
  const { main } = repoWithWorktree()
  fs.writeFileSync(path.join(main, 'a*.txt'), 'star\n')
  fs.writeFileSync(path.join(main, 'abc.txt'), 'abc\n')
  sh(main, 'add', '.')
  sh(main, 'commit', '-qm', 'glob names')
  fs.writeFileSync(path.join(main, 'a*.txt'), 'star\nchosen\n')
  fs.writeFileSync(path.join(main, 'abc.txt'), 'abc\nnot chosen\n')

  const lane = await addWorktree(main, { branch: 'glob', name: 'glob', seedPaths: ['a*.txt'] }, 'git', 0)
  assert.equal(read(lane.path, 'a*.txt'), 'star\nchosen\n')
  assert.equal(read(lane.path, 'abc.txt'), 'abc\n')
})

test('a new worktree is seeded from chosen edits; the source stays dirty and ignored files stay out', async () => {
  const { main } = repoWithWorktree()
  fs.writeFileSync(path.join(main, 'a.txt'), 'one\nfix\n')
  fs.writeFileSync(path.join(main, 'b.txt'), 'two\nnot chosen\n')
  fs.writeFileSync(path.join(main, 'notes.txt'), 'draft\n')
  fs.writeFileSync(path.join(main, '.env'), 'SECRET=1\n')
  const before = status(main)

  const offered = (await seedCandidates(main, 'git')).map(change => change.path).sort()
  assert.deepEqual(offered, ['a.txt', 'b.txt', 'notes.txt'])

  for (const name of ['left', 'right']) {
    const lane = await addWorktree(main, { branch: name, name, seedPaths: ['a.txt', 'notes.txt'] }, 'git', 0)
    assert.equal(read(lane.path, 'a.txt'), 'one\nfix\n')
    assert.equal(read(lane.path, 'b.txt'), 'two\n')
    assert.equal(read(lane.path, 'notes.txt'), 'draft\n')
    assert.equal(fs.existsSync(path.join(lane.path, '.env')), false)
    // Seeded work lands unstaged, as it was in the source.
    assert.equal(sh(lane.path, 'diff', '--cached', '--name-only').trim(), '')
  }

  assert.equal(status(main), before)
  await assert.rejects(addWorktree(main, { branch: 'leak', name: 'leak', seedPaths: ['.env'] }, 'git', 0))
  assert.equal(sh(main, 'branch', '--list', 'leak').trim(), '')
})

test('a seed that conflicts with the chosen base leaves no lane and no branch behind', async () => {
  const { main } = repoWithWorktree()
  // The base `other` rewrote a.txt differently from the edit being seeded.
  sh(main, 'switch', '-q', '-c', 'other')
  fs.writeFileSync(path.join(main, 'a.txt'), 'uno\n')
  sh(main, 'commit', '-qam', 'rewrite')
  sh(main, 'switch', '-q', 'main')
  fs.writeFileSync(path.join(main, 'a.txt'), 'ONE REWRITTEN\n')

  await assert.rejects(
    addWorktree(main, { base: 'other', branch: 'clash', name: 'clash', seedPaths: ['a.txt'] }, 'git', 0),
    (err: TransferError) => err.code === 'seed-conflict'
  )
  assert.equal(fs.existsSync(path.join(main, '.worktrees', 'clash')), false)
  assert.equal(sh(main, 'branch', '--list', 'clash').trim(), '')
  assert.equal(read(main, 'a.txt'), 'ONE REWRITTEN\n')
})
