import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, test } from 'vitest'

import { reviewReadCommand } from '../../shared/src/review-read-command'

import { reviewDiff, reviewList, reviewRangeAccess, reviewResolveTarget, reviewSnapshot } from './git-review-ops'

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

test('a tracked file replaced by a directory never expands into unchecked descendants', async () => {
  const { git, root, write } = makeRepo()
  write('changed', 'tracked')
  git('add', 'changed')
  git('commit', '-qm', 'tracked file')
  fs.unlinkSync(path.join(root, 'changed'))
  fs.mkdirSync(path.join(root, 'changed'))
  write('changed/.env', 'private fixture')
  assert.equal(await reviewSnapshot(root, 'git'), null)
})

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

// The request is a POSIX shell command; Windows runners have no `sh` on every image.
test.skipIf(process.platform === 'win32')(
  "the review request's command reads a turn's snapshots in a plain shell and writes nothing",
  async () => {
    const { git, root, write } = makeRepo()
    const sh = (command: string) =>
      execFileSync('sh', ['-c', command], { cwd: os.tmpdir(), encoding: 'utf8', stdio: 'pipe' })

    const start = await reviewSnapshot(root, 'git')
    write('turn.py', 'written by the turn\n')
    write('app.py', "edited 'quoted' in the turn\n")
    const end = await reviewSnapshot(root, 'git')

    assert.ok(start && end)
    const before = storedObjects(git)
    const access = await reviewRangeAccess(root, `${start.tree}..${end.tree}`, 'git')

    assert.ok(!('unavailable' in access) && access.objects, 'snapshot ends name the private store')
    // The bug: the bare ids the request used to carry do not exist for plain git in the repository.
    assert.throws(() => git('diff', start.tree, end.tree), /bad object|unknown revision|Invalid/i)

    const storeBefore = fs.readdirSync(access.objects, { recursive: true }).sort()
    const out = sh(reviewReadCommand({ ...access, cwd: root }))

    assert.match(out, /\+written by the turn/)
    assert.match(out, /\+edited 'quoted' in the turn/)
    assert.deepEqual(storedObjects(git), before, 'the repository object store is untouched')
    assert.deepEqual(fs.readdirSync(access.objects, { recursive: true }).sort(), storeBefore, 'the store is only read')

    // Real commits are named as they are: no private directory in the request.
    write('later.py', 'x\n')
    git('add', '-A')
    git('commit', '-qm', 'later')
    const commits = await reviewRangeAccess(root, `${git('rev-parse', 'HEAD~1')}..${git('rev-parse', 'HEAD')}`, 'git')

    assert.ok(!('unavailable' in commits))
    assert.equal(commits.objects, null)
    assert.match(sh(reviewReadCommand({ ...commits, cwd: root })), /\+x/)
    assert.deepEqual(await reviewRangeAccess(root, `${'0'.repeat(40)}..${end.tree}`, 'git'), { unavailable: 'missing' })
  }
)

test('a turn whose draft blob was pruned reads as missing, not empty; other scopes are untouched', async () => {
  const { git, root, write } = makeRepo()
  const start = await reviewSnapshot(root, 'git')
  write('draft.py', 'pruned draft\n')
  const end = await reviewSnapshot(root, 'git')

  assert.ok(start && end)

  const spec = `${start.tree}..${end.tree}`
  const access = await reviewRangeAccess(root, spec, 'git')

  assert.ok('objects' in access && access.objects)

  const blob = git('hash-object', 'draft.py')
  fs.rmSync(path.join(access.objects, blob.slice(0, 2), blob.slice(2)))

  assert.deepEqual(await reviewList(root, 'range', spec, 'git'), { base: null, files: [], unavailable: 'missing' })
  await assert.rejects(reviewDiff(root, 'draft.py', 'range', spec, false, 'git'), /unavailable/)
  assert.deepEqual(paths(await reviewList(root, 'uncommitted', null, 'git')), ['draft.py'])
  assert.match(await reviewDiff(root, 'draft.py', 'uncommitted', null, false, 'git'), /\+pruned draft/)
})

test('a renamed draft whose blob both ends share was pruned reads as missing, not a retryable failure', async () => {
  const { git, root, write } = makeRepo()
  write('draft.py', 'renamed draft\n')
  const start = await reviewSnapshot(root, 'git')
  fs.renameSync(path.join(root, 'draft.py'), path.join(root, 'moved.py'))
  const end = await reviewSnapshot(root, 'git')

  assert.ok(start && end)

  const spec = `${start.tree}..${end.tree}`
  const access = await reviewRangeAccess(root, spec, 'git')

  assert.ok('objects' in access && access.objects)

  // One blob, named by both trees: no object the two trees do not share is missing.
  const blob = git('hash-object', 'moved.py')
  fs.rmSync(path.join(access.objects, blob.slice(0, 2), blob.slice(2)))

  assert.deepEqual(await reviewList(root, 'range', spec, 'git'), { base: null, files: [], unavailable: 'missing' })
  await assert.rejects(reviewDiff(root, 'moved.py', 'range', spec, false, 'git'), /unavailable/)
})

// A real git behind a wrapper that dies (killed, as on a timeout) for one kind of call: what a
// transient failure looks like to the review ops, with real git answering everything else.
function flakyGit(dir: string, failing: string): string {
  const bin = path.join(dir, 'flaky-git')
  const real = execFileSync('sh', ['-c', 'command -v git'], { encoding: 'utf8' }).trim()

  fs.writeFileSync(
    bin,
    `#!/bin/sh\ncase " $* " in *" ${failing} "*) kill -9 $$ ;; esac\nexec ${JSON.stringify(real)} "$@"\n`,
    { mode: 0o755 }
  )

  return bin
}

for (const [failing, reads] of [
  ['diff', ['list', 'diff']], // the read itself
  ['--path-format=absolute', ['list', 'diff', 'access']], // the store lookup
  ['--verify', ['list', 'access']], // the presence probe (a diff that reads needs none)
  ['--version', ['list', 'diff', 'access']] // the repository's program-name discovery
] as const) {
  test.skipIf(process.platform === 'win32')(`a git call that could not run (${failing}) never reads as a pruned turn`, async () => {
    const { root, write } = makeRepo()
    const start = await reviewSnapshot(root, 'git')
    write('draft.py', 'kept draft\n')
    const end = await reviewSnapshot(root, 'git')

    assert.ok(start && end)

    const spec = `${start.tree}..${end.tree}`
    const flaky = flakyGit(fs.mkdtempSync(path.join(os.tmpdir(), 'flaky-git-')), failing)
    tempDirs.push(path.dirname(flaky))

    const calls = {
      access: () => reviewRangeAccess(root, spec, flaky),
      diff: () => reviewDiff(root, 'draft.py', 'range', spec, false, flaky),
      list: () => reviewList(root, 'range', spec, flaky)
    }

    for (const name of reads) {
      await assert.rejects(calls[name](), /read failed/, name)
    }

    assert.deepEqual(paths(await reviewList(root, 'range', spec, 'git')), ['draft.py'])
    assert.match(await reviewDiff(root, 'draft.py', 'range', spec, false, 'git'), /\+kept draft/)
  })
}

test('rows listed from a nested folder open their own diff, glob characters literal', async () => {
  const { git, root, write } = makeRepo()
  const nested = path.join(root, 'apps', 'desktop')
  fs.mkdirSync(nested, { recursive: true })
  write('apps/desktop/keep.ts', 'k\n')
  git('add', '-A')
  git('commit', '-qm', 'nested folder')
  const start = await reviewSnapshot(nested, 'git')
  write('apps/desktop/w[1]*.ts', 'pinned\n')
  write('apps/desktop/w1x.ts', 'glob sibling\n')
  write('app.py', 'edited at the top\n')
  const end = await reviewSnapshot(nested, 'git')

  assert.ok(start && end)
  const spec = `${start.tree}..${end.tree}`
  const rows = paths(await reviewList(nested, 'range', spec, 'git'))

  assert.deepEqual([...rows].sort(), ['app.py', 'apps/desktop/w1x.ts', 'apps/desktop/w[1]*.ts'])
  const pinned = await reviewDiff(nested, 'apps/desktop/w[1]*.ts', 'range', spec, false, 'git')

  assert.match(pinned, /\+pinned/)
  assert.doesNotMatch(pinned, /glob sibling/)
  assert.match(await reviewDiff(nested, 'app.py', 'range', spec, false, 'git'), /\+edited at the top/)

  const untracked = (await reviewList(nested, 'uncommitted', null, 'git')).files.filter(file => file.status === '?')

  assert.deepEqual(
    untracked.map((file: { added: number; path: string }) => [file.path, file.added]).sort(),
    [
      ['apps/desktop/w1x.ts', 1],
      ['apps/desktop/w[1]*.ts', 1]
    ]
  )
  assert.match(await reviewDiff(nested, 'apps/desktop/w[1]*.ts', 'uncommitted', null, false, 'git'), /\+pinned/)

  fs.writeFileSync(path.join(path.dirname(root), `${path.basename(root)}-outside.txt`), 'secret\n')
  await assert.rejects(
    reviewDiff(nested, `../${path.basename(root)}-outside.txt`, 'uncommitted', null, false, 'git'),
    /Invalid review path/
  )
  await assert.rejects(reviewDiff(nested, path.join(root, 'app.py'), 'range', spec, false, 'git'), /Invalid review path/)
})

// Permission bits do not bind root; Windows has no POSIX modes.
test.skipIf(process.platform === 'win32' || process.getuid?.() === 0)(
  'a private store git cannot open is a retryable failure, never a pruned turn',
  async () => {
    const { root, write } = makeRepo()
    const start = await reviewSnapshot(root, 'git')
    write('draft.py', 'kept draft\n')
    const end = await reviewSnapshot(root, 'git')

    assert.ok(start && end)

    const spec = `${start.tree}..${end.tree}`
    const access = await reviewRangeAccess(root, spec, 'git')

    assert.ok('objects' in access && access.objects)
    fs.chmodSync(path.dirname(access.objects), 0)

    try {
      await assert.rejects(reviewList(root, 'range', spec, 'git'), /read failed/)
      await assert.rejects(reviewDiff(root, 'draft.py', 'range', spec, false, 'git'), /read failed/)
      await assert.rejects(reviewRangeAccess(root, spec, 'git'), /read failed/)
      // Taking a snapshot into that store skips the snapshot; it never throws.
      assert.equal(await reviewSnapshot(root, 'git'), null)
    } finally {
      fs.chmodSync(path.dirname(access.objects), 0o700)
    }

    assert.deepEqual(paths(await reviewList(root, 'range', spec, 'git')), ['draft.py'])
  }
)
