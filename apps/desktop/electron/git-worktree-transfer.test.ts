import assert from 'node:assert/strict'
import { execFile, execFileSync, spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, onTestFinished, test } from 'vitest'

import { addWorktree } from './git-worktree-ops'
import type { TransferError } from './git-worktree-transfer'
import {
  handoffLockAddress,
  handoffTargets,
  handoffWork,
  previewHandoff,
  seedCandidates
} from './git-worktree-transfer'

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
    assert.match(err.recoveryRef ?? '', /^refs\/hermes\/handoff-undone\/feat\//)

    return true
  })
  fs.chmodSync(main, 0o755)
  assert.equal(branchOf(wt), 'feat')
  assert.equal(status(wt), before)
  assert.equal(branchOf(main), 'main')
  assert.equal(status(main), '')
})

test('a move back that fails and is undone still offers the way back', async () => {
  const { main, wt } = repoWithWorktree()
  await handoffWork(wt, main, 'git')
  const before = status(main)
  // The worktree cannot write its files, so moving back fails and is undone.
  fs.chmodSync(wt, 0o555)
  cleanups.unshift(wt)

  await assert.rejects(handoffWork(main, wt, 'git'), (err: TransferError) => err.code === 'unwound')
  fs.chmodSync(wt, 0o755)

  assert.equal(status(main), before)
  assert.equal((await handoffTargets(main, 'git'))?.back?.path, wt)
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

// Each child is a separate Node process (a second Desktop instance) running
// the real module; both start the hand-off at the same instant.
function handoffInChild(wt: string, main: string, startAt: number) {
  const tsx = path.join(__dirname, '..', 'node_modules', '.bin', 'tsx')
  const mod = path.join(__dirname, 'git-worktree-transfer.ts')

  const script = [
    `void (async () => {`,
    `const { handoffWork } = await import(${JSON.stringify(mod)})`,
    `await new Promise(r => setTimeout(r, Math.max(0, ${startAt} - Date.now())))`,
    `try { await handoffWork(${JSON.stringify(wt)}, ${JSON.stringify(main)}, 'git'); console.log('RESULT ok') }`,
    `catch (err) { console.log('RESULT ' + (err.code ?? err.message)) }`,
    `})()`
  ].join('\n')

  return new Promise<string>((resolve, reject) => {
    execFile(tsx, ['--eval', script], { encoding: 'utf8', timeout: 60_000 }, (err, stdout) =>
      err ? reject(err) : resolve(/RESULT (\S+)/.exec(stdout)?.[1] ?? stdout)
    )
  })
}

test('two Desktop processes moving the same work at once: one moves it, the other is refused, nothing is lost', async () => {
  const { main, wt } = repoWithWorktree()
  const before = status(wt)
  const startAt = Date.now() + 4_000

  const codes = (await Promise.all([handoffInChild(wt, main, startAt), handoffInChild(wt, main, startAt)])).sort()

  assert.deepEqual(codes, ['blocked', 'ok'])
  assert.equal(branchOf(main), 'feat')
  assert.equal(status(main), before)
  assert.equal(read(main, 'b.txt'), 'two\nunstaged\n')
  assert.equal(status(wt), '')
}, 90_000)

test('a hand-off waits while another process holds the repository and goes ahead once that process dies', async () => {
  const { main, wt } = repoWithWorktree()
  const before = status(wt)
  const commonDir = path.join(main, '.git')

  const holder = spawn(
    process.execPath,
    [
      '-e',
      `require('node:net').createServer(s => s.destroy()).listen(${JSON.stringify(handoffLockAddress(commonDir))}, () => console.log('held'))`
    ],
    { stdio: ['ignore', 'pipe', 'inherit'] }
  )

  onTestFinished(() => void holder.kill('SIGKILL'))
  await new Promise(resolve => holder.stdout!.once('data', resolve))

  // A hand-off whose wait runs out is refused with its own reason, not a Git lock.
  const refused = await handoffWork(wt, main, 'git', 200).catch((err: TransferError) => err)
  assert.equal((refused as TransferError).code, 'blocked')
  assert.deepEqual((refused as TransferError).preview?.blockers, [{ code: 'handoff-running' }])

  let settled = false
  const moving = handoffWork(wt, main, 'git').finally(() => (settled = true))
  await new Promise(resolve => setTimeout(resolve, 1_500))

  assert.equal(settled, false)
  assert.equal(branchOf(main), 'main')
  assert.equal(status(wt), before)

  holder.kill('SIGKILL')
  const moved = await moving

  assert.equal(moved.branch, 'feat')
  assert.equal(branchOf(main), 'feat')
  assert.equal(status(main), before)
}, 30_000)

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

// `main` tracks the folder `config/`; `feat` has a file `config` in its place.
function repoReplacingFolderWithFile() {
  const { main, wt } = repoWithWorktree()
  fs.mkdirSync(path.join(main, 'config', 'nested'), { recursive: true })
  fs.writeFileSync(path.join(main, 'config', 'settings.json'), '{}\n')
  fs.writeFileSync(path.join(main, 'config', 'nested', 'deep.json'), '[]\n')
  sh(main, 'add', 'config')
  sh(main, 'commit', '-qm', 'config folder')
  fs.writeFileSync(path.join(wt, 'config'), 'flat\n')
  sh(wt, 'add', 'config')
  // Commit only `config`: the fixture's staged a.txt stays staged.
  sh(wt, 'commit', '-qm', 'config becomes a file', '--', 'config')

  return { main, wt }
}

test('a clean folder of tracked files the branch replaces with a file moves, and moves back', async () => {
  const { main, wt } = repoReplacingFolderWithFile()
  const before = status(wt)

  assert.deepEqual((await previewHandoff(wt, main, 'git')).blockers, [])
  await handoffWork(wt, main, 'git')
  assert.equal(branchOf(main), 'feat')
  assert.equal(read(main, 'config'), 'flat\n')
  assert.equal(status(main), before)

  await handoffWork(main, wt, 'git')
  assert.equal(branchOf(main), 'main')
  assert.equal(read(main, 'config/settings.json'), '{}\n')
  assert.equal(status(wt), before)
})

test('local data inside a folder the branch replaces refuses the move: untracked, ignored, symlink, unreadable', async () => {
  const cases: Record<string, (main: string) => void> = {
    untracked: main => fs.writeFileSync(path.join(main, 'config', 'notes.txt'), 'draft\n'),
    ignored: main => fs.writeFileSync(path.join(main, 'config', 'nested', '.env'), 'MINE=1\n'),
    symlink: main => fs.symlinkSync('../a.txt', path.join(main, 'config', '.env')),
    unreadable: main => {
      fs.mkdirSync(path.join(main, 'config', '.env'))
      fs.writeFileSync(path.join(main, 'config', '.env', 'key'), 'MINE=1\n')
      fs.chmodSync(path.join(main, 'config', '.env'), 0o000)
    }
  }

  for (const [name, plant] of Object.entries(cases)) {
    const { main, wt } = repoReplacingFolderWithFile()
    plant(main)
    const before = { main: status(main), wt: status(wt) }

    try {
      const preview = await previewHandoff(wt, main, 'git')
      const paths = name === 'untracked' ? ['config/notes.txt', 'config'] : ['config']
      assert.deepEqual(preview.blockers, [{ code: 'destination-dirty', overlapping: [], paths }], name)
      await assert.rejects(handoffWork(wt, main, 'git'), (err: TransferError) => err.code === 'blocked')
    } finally {
      name === 'unreadable' && fs.chmodSync(path.join(main, 'config', '.env'), 0o755)
    }

    assert.equal(branchOf(main), 'main', name)
    assert.equal(read(main, 'config/settings.json'), '{}\n', name)
    assert.deepEqual({ main: status(main), wt: status(wt) }, before, name)
  }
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
