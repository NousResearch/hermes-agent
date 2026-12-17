import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, test } from 'vitest'

import { reviewDiff, reviewList, reviewResolveTarget, reviewSnapshot } from './git-review-ops'

// Review a pinned range against a real repository: one past turn (bounded by two working-tree
// snapshots) or the work since a chosen base. Same contract as the remote twin
// (tests/hermes_cli/test_web_git_review_range.py).

const tempDirs: string[] = []

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

function makeRepo() {
  const root = fs.mkdtempSync(path.join(os.tmpdir(), 'review-range-'))
  tempDirs.push(root)

  const git = (...args: string[]) =>
    execFileSync('git', args, {
      cwd: root,
      encoding: 'utf8',
      env: {
        ...process.env,
        GIT_AUTHOR_EMAIL: 't@example.com',
        GIT_AUTHOR_NAME: 'Test',
        GIT_COMMITTER_EMAIL: 't@example.com',
        GIT_COMMITTER_NAME: 'Test'
      },
      stdio: 'pipe'
    }).trim()

  const write = (rel: string, text: string) => fs.writeFileSync(path.join(root, rel), text)

  git('init', '-q', '-b', 'main')
  write('app.py', 'v0\n')
  git('add', '-A')
  git('commit', '-qm', 'base')

  return { git, root, write }
}

const paths = (listing: { files: { path: string }[] }) => listing.files.map(file => file.path)

test('a past turn shows only its own interval, mid-turn commit and uncommitted edit included', async () => {
  const { git, root, write } = makeRepo()
  const turns: {
    end: Awaited<ReturnType<typeof reviewSnapshot>>
    start: Awaited<ReturnType<typeof reviewSnapshot>>
  }[] = []

  for (let n = 1; n <= 5; n += 1) {
    const start = await reviewSnapshot(root, 'git')
    write(`turn${n}.py`, `${n}\n`)

    if (n === 2) {
      git('add', 'turn2.py')
      git('commit', '-qm', 'mid-turn commit')
      write('app.py', 'edited in turn two\n')
    }

    turns.push({ end: await reviewSnapshot(root, 'git'), start })
  }

  const statusBefore = git('status', '--porcelain')
  const refsBefore = git('for-each-ref')
  const { end, start } = turns[1]

  assert.ok(start && end)
  assert.notEqual(end.head, start.head, 'the mid-turn commit moved HEAD')

  const spec = `${start.tree}..${end.tree}`

  assert.deepEqual(paths(await reviewList(root, 'range', spec, 'git')), ['app.py', 'turn2.py'])
  assert.match(await reviewDiff(root, 'app.py', 'range', spec, false, 'git'), /\+edited in turn two/)
  assert.equal(git('status', '--porcelain'), statusBefore, 'the user index and tree are untouched')
  assert.equal(git('for-each-ref'), refsBefore, 'no refs are written')
  assert.deepEqual(
    fs.readdirSync(path.join(root, '.git')).filter(name => name.includes('hermes-review')),
    [],
    'no private index is left behind'
  )

  assert.deepEqual(await reviewList(root, 'range', `${'0'.repeat(40)}..${end.tree}`, 'git'), {
    base: null,
    files: [],
    unavailable: 'missing'
  })
  await assert.rejects(reviewList(root, 'range', '--output=x..HEAD', 'git'), /Invalid review range/)
})

test('a chosen base resolves to its real merge base, discloses a move, and never falls back', async () => {
  const { git, root, write } = makeRepo()

  git('checkout', '-qb', 'release/1.2')
  write('release.txt', 'rc\n')
  git('add', '-A')
  git('commit', '-qm', 'release prep')
  const fork = git('rev-parse', 'HEAD')
  git('checkout', '-qb', 'feature')
  write('feature.py', 'f\n')
  git('add', '-A')
  git('commit', '-qm', 'feature work')

  const pinned = await reviewResolveTarget(root, 'release/1.2', 'mergeBase', 'git')

  assert.ok(!('error' in pinned))
  assert.equal(pinned.sha, fork)
  assert.deepEqual(paths(await reviewList(root, 'range', `${pinned.sha}..HEAD`, 'git')), ['feature.py'])

  git('checkout', '-q', 'release/1.2')
  git('commit', '-qm', 'release moved', '--allow-empty')
  git('checkout', '-q', 'feature')
  const moved = await reviewResolveTarget(root, 'release/1.2', 'mergeBase', 'git')

  assert.ok(!('error' in moved))
  assert.notEqual(moved.target, pinned.target)
  assert.equal(moved.sha, pinned.sha)
  assert.ok(!('error' in pinned))
  assert.equal(moved.head, git('rev-parse', 'HEAD').trim())
  assert.equal(pinned.head, moved.head)

  // Merging the ref moves its merge base (and HEAD) while the ref itself stays put.
  git('merge', '-q', '--no-edit', 'release/1.2')
  const merged = await reviewResolveTarget(root, 'release/1.2', 'mergeBase', 'git')

  assert.ok(!('error' in merged))
  assert.equal(merged.target, moved.target)
  assert.equal(merged.sha, moved.target)
  assert.notEqual(merged.sha, moved.sha)
  assert.equal(merged.head, git('rev-parse', 'HEAD').trim())
  assert.notEqual(merged.head, moved.head)

  assert.deepEqual(await reviewResolveTarget(root, 'no-such-branch', 'mergeBase', 'git'), { error: 'unknown' })
  assert.deepEqual(await reviewResolveTarget(root, '--all', 'commit', 'git'), { error: 'invalid' })
  assert.deepEqual(await reviewResolveTarget(root, 'main', 'sideways', 'git'), { error: 'invalid' })
  git('checkout', '-q', '--orphan', 'unrelated')
  git('commit', '-qm', 'unrelated root', '--allow-empty')
  assert.deepEqual(await reviewResolveTarget(root, 'feature', 'mergeBase', 'git'), { error: 'unrelated' })
})

// Every object id the repository's own store holds (loose and packed).
const storedObjects = (git: (...args: string[]) => string) =>
  git('cat-file', '--batch-all-objects', '--batch-check=%(objectname)').split('\n').sort()

test('a snapshot keeps its objects out of the repository store and never stages secrets or filtered files', async () => {
  const { git, root, write } = makeRepo()

  // A clean/smudge filter stands in for git-crypt: the repository stores the reversed text.
  git('config', 'filter.crypt.clean', 'rev')
  git('config', 'filter.crypt.smudge', 'rev')
  write('.gitattributes', 'vault.txt filter=crypt\n')
  write('vault.txt', 'vault original\n')
  git('add', '-A')
  git('commit', '-qm', 'vault')
  const before = storedObjects(git)

  const start = await reviewSnapshot(root, 'git')
  write('vault.txt', 'VAULT-PLAINTEXT\n')
  write('.env', 'API_KEY=ENV-SECRET\n')
  write('notes.py', 'draft\n')
  const end = await reviewSnapshot(root, 'git')

  assert.ok(start && end)
  assert.deepEqual(storedObjects(git), before, 'the repository object store is untouched')

  const spec = `${start.tree}..${end.tree}`

  assert.deepEqual(paths(await reviewList(root, 'range', spec, 'git')), ['notes.py'])
  assert.match(await reviewDiff(root, 'notes.py', 'range', spec, false, 'git'), /\+draft/)
  assert.equal(await reviewDiff(root, 'vault.txt', 'range', spec, false, 'git'), '')
  assert.equal(await reviewDiff(root, '.env', 'range', spec, false, 'git'), '')
})
