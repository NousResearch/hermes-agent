import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import fsPromises from 'node:fs/promises'
import os from 'node:os'
import path from 'node:path'

import { afterEach, beforeEach, describe, test, vi } from 'vitest'

import { repoProgramEnv } from './git-repo-programs'
import {
  fileDiffVsHead,
  gitFor,
  repoStatus,
  resolveRenamePath,
  REVIEW_FILE_CAP,
  reviewCommit,
  reviewCommitContext,
  reviewCreatePr,
  reviewDiff,
  reviewList,
  reviewPrList,
  reviewPush,
  reviewRevert,
  reviewRevParse,
  reviewShipInfo,
  reviewStage,
  reviewUnstage,
  type ReviewWriteOptions,
  simpleGitHostEnv
} from './git-review-ops'
import type * as NoConsoleGit from './no-console-git'

// `runGh` shells to the `gh` CLI via execFile. Mock it so reviewCreatePr's gh
// invocation is controllable (real `gh` may be absent or slow in CI) while the
// repo setup below still uses the real execFileSync.
vi.mock('node:child_process', async importOriginal => {
  const actual = await importOriginal<{ execFile: unknown; execFileSync: unknown }>()

  return { ...actual, execFile: vi.fn() }
})

const tempDirs: string[] = []

// Configured hooks (`hook.<name>.event` / `.command`) exist from git 2.54. On an older git the plain
// `git` control in a configured-hook test never runs the hook, so those tests are skipped there.
function gitHasConfiguredHooks() {
  const match = /^git version (\d+)\.(\d+)/.exec(execFileSync('git', ['--version'], { encoding: 'utf8' }))

  return Boolean(match) && (Number(match?.[1]) > 2 || (Number(match?.[1]) === 2 && Number(match?.[2]) >= 54))
}

// Read once at load; never spawned on Windows, where these tests are skipped anyway.
const configuredHooksSupported = process.platform !== 'win32' && gitHasConfiguredHooks()

// The real git ignores GIT_NO_LAZY_FETCH when a lazy read of a missing blob still succeeds.
function gitHonoursNoLazyFetch() {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'lazy-probe-'))
  const run = (...args: string[]) => execFileSync('git', args, { encoding: 'utf8', stdio: 'pipe', env: { ...process.env, GIT_NO_LAZY_FETCH: '1' } })

  try {
    run('init', '-q', path.join(tmp, 'src'))
    fs.writeFileSync(path.join(tmp, 'src', 'f'), 'probe\n')
    run('-C', path.join(tmp, 'src'), 'add', 'f')
    run('-C', path.join(tmp, 'src'), '-c', 'user.name=t', '-c', 'user.email=t@t', 'commit', '-q', '-m', 'p')
    run('-C', path.join(tmp, 'src'), 'config', 'uploadpack.allowFilter', 'true')
    const sha = run('-C', path.join(tmp, 'src'), 'rev-parse', 'HEAD:f').trim()
    run('-c', 'protocol.file.allow=always', 'clone', '-q', '--bare', '--filter=blob:none', `file://${path.join(tmp, 'src')}`, path.join(tmp, 'dst'))

    try {
      run('-C', path.join(tmp, 'dst'), 'cat-file', '-p', sha)

      return false
    } catch {
      return true
    }
  } catch {
    return false
  } finally {
    fs.rmSync(tmp, { force: true, recursive: true })
  }
}

const realGitHonoursNoLazyFetch = process.platform !== 'win32' && gitHonoursNoLazyFetch()

afterEach(() => {
  for (const dir of tempDirs.splice(0)) {
    fs.rmSync(dir, { force: true, recursive: true })
  }
})

function makeRepo() {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-git-status-'))

  tempDirs.push(dir)
  execFileSync('git', ['init', '-q'], { cwd: dir })
  execFileSync('git', ['config', 'user.email', 'hermes-test@example.com'], { cwd: dir })
  execFileSync('git', ['config', 'user.name', 'Hermes Test'], { cwd: dir })
  fs.writeFileSync(path.join(dir, 'tracked.txt'), 'tracked\n')
  execFileSync('git', ['add', 'tracked.txt'], { cwd: dir })
  execFileSync('git', ['commit', '-qm', 'initial'], { cwd: dir })

  return dir
}

test('resolveRenamePath: plain path is unchanged', () => {
  assert.equal(resolveRenamePath('src/a.ts'), 'src/a.ts')
})

test('review diffs stay plain unified text whatever the repo sets for color and blank lines', async () => {
  const dir = makeRepo()

  fs.writeFileSync(path.join(dir, 'tracked.txt'), 'a\n\nb\n')
  execFileSync('git', ['commit', '-qam', 'three lines'], { cwd: dir })

  for (const [key, value] of [
    ['color.ui', 'always'],
    ['color.diff', 'always'],
    ['diff.suppressBlankEmpty', 'true']
  ]) {
    execFileSync('git', ['config', key, value], { cwd: dir })
  }

  fs.writeFileSync(path.join(dir, 'tracked.txt'), 'A\n\nB\n')
  fs.writeFileSync(path.join(dir, 'new.txt'), 'fresh\n')

  const diffs = [
    await reviewDiff(dir, 'tracked.txt', 'uncommitted', null, false, 'git'),
    await fileDiffVsHead(dir, 'tracked.txt', 'git'),
    await reviewDiff(dir, 'new.txt', 'uncommitted', null, false, 'git')
  ]

  for (const diff of diffs) {
    assert.ok(diff.includes('\n@@ -'), diff)
    assert.ok(!diff.includes('\u001b['), JSON.stringify(diff))
  }

  // The blank context line keeps its ' ' marker, so it stays one line of the hunk.
  assert.ok(diffs[0].includes('-a\n+A\n \n-b\n+B\n'), JSON.stringify(diffs[0]))
})

test.skipIf(process.platform === 'win32')(
  "the rail's status and the review reads run no fsmonitor, hooks-directory hook, external diff or textconv",
  async () => {
    const dir = makeRepo()
    const markers = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-git-markers-'))
    const hooks = path.join(markers, 'hooks')

    tempDirs.push(markers)
    fs.mkdirSync(hooks)

    for (const hook of ['post-index-change', 'reference-transaction']) {
      fs.writeFileSync(path.join(hooks, hook), `#!/bin/sh\ntouch '${markers}/hook'\n`, { mode: 0o755 })
    }

    for (const [key, value] of [
      ['core.fsmonitor', `touch '${markers}/fsmonitor'`],
      ['core.hooksPath', hooks],
      ['diff.external', `touch '${markers}/extdiff'`],
      ['diff.evil.textconv', `touch '${markers}/textconv'; cat`]
    ]) {
      execFileSync('git', ['config', key, value], { cwd: dir })
    }

    fs.writeFileSync(path.join(dir, '.git', 'info', 'attributes'), '* diff=evil\n')
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')
    fs.writeFileSync(path.join(dir, 'new.txt'), 'fresh\n')

    assert.ok(await repoStatus(dir, 'git'))
    assert.ok((await reviewList(dir, 'uncommitted', null, 'git')).files.length > 0)
    assert.ok((await reviewDiff(dir, 'tracked.txt', 'uncommitted', null, false, 'git')).includes('+changed'))
    assert.ok((await reviewDiff(dir, 'new.txt', 'uncommitted', null, false, 'git')).includes('+fresh'))
    assert.ok((await fileDiffVsHead(dir, 'tracked.txt', 'git')).includes('+changed'))
    assert.deepEqual(fs.readdirSync(markers), ['hooks'])

    // The repo is armed: a plain git runs its programs.
    execFileSync('git', ['diff'], { cwd: dir })
    assert.ok(fs.readdirSync(markers).includes('fsmonitor'))
  }
)

function makeMarkers() {
  const markers = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-git-markers-'))

  tempDirs.push(markers)

  return markers
}

const git = (dir: string, ...args: string[]) => execFileSync('git', args, { cwd: dir, encoding: 'utf8' })

// Every automatic read the rail and the review pane make on an open project.
async function runAutomaticReads(dir: string, file = 'tracked.txt') {
  assert.ok(await repoStatus(dir, 'git'))
  assert.ok((await reviewList(dir, 'uncommitted', null, 'git')).files.length > 0)
  assert.ok((await reviewDiff(dir, file, 'uncommitted', null, false, 'git')).includes('+changed'))
  assert.ok((await fileDiffVsHead(dir, file, 'git')).includes('+changed'))
  assert.ok((await reviewCommitContext(dir, 'git')).diff.includes('+changed'))
}

test.skipIf(process.platform === 'win32')(
  "the automatic reads run none of the repository's clean filters, also under a mixed-case driver name",
  async () => {
    const dir = makeRepo()
    const markers = makeMarkers()

    git(dir, 'config', 'filter.Mark.clean', `touch '${markers}/clean'; cat`)
    fs.writeFileSync(path.join(dir, '.git', 'info', 'attributes'), '* filter=Mark\n')
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

    await runAutomaticReads(dir)
    assert.deepEqual(fs.readdirSync(markers), [])

    // The repo is armed: a plain git runs its filter.
    git(dir, 'status', '--porcelain')
    assert.deepEqual(fs.readdirSync(markers), ['clean'])
  }
)

test.skipIf(process.platform === 'win32' || !configuredHooksSupported)(
  "the automatic reads run none of the repository's configured hooks",
  async () => {
    const dir = makeRepo()
    const markers = makeMarkers()

    fs.writeFileSync(path.join(dir, 'clean.txt'), 'clean\n')
    git(dir, 'add', 'clean.txt')
    git(dir, 'commit', '-qm', 'clean')
    git(dir, 'config', 'hook.mark.event', 'post-index-change')
    git(dir, 'config', 'hook.mark.command', `touch '${markers}/hook'`)
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')
    // An unchanged file stamped in the future stays racily clean, so every index refresh rewrites
    // the index and fires post-index-change.
    const future = new Date(Date.now() + 86_400_000)

    fs.utimesSync(path.join(dir, 'clean.txt'), future, future)

    await runAutomaticReads(dir)
    assert.deepEqual(fs.readdirSync(markers), [])

    git(dir, 'status', '--porcelain')
    assert.deepEqual(fs.readdirSync(markers), ['hook'])
  }
)

test.skipIf(process.platform === 'win32' || !configuredHooksSupported)(
  'an automatic read is refused when a configured hook name is not valid UTF-8',
  async () => {
    const dir = makeRepo()
    const markers = makeMarkers()
    const config = path.join(dir, '.git', 'config')

    // A name the pin could not spell back to git exactly: refused rather than left running.
    fs.appendFileSync(
      config,
      Buffer.concat([
        Buffer.from('[hook "'),
        Buffer.from([0xff]),
        Buffer.from(`"]\n\tevent = post-index-change\n\tcommand = touch '${markers}/hook'\n`)
      ])
    )
    // Racily clean forever: every index refresh rewrites the index and fires post-index-change.
    const future = new Date(Date.now() + 86_400_000)

    fs.utimesSync(path.join(dir, 'tracked.txt'), future, future)

    assert.equal(await repoStatus(dir, 'git'), null)
    assert.deepEqual(fs.readdirSync(markers), [])

    git(dir, 'status', '--porcelain')
    assert.deepEqual(fs.readdirSync(markers), ['hook'])
  }
)

test.skipIf(process.platform === 'win32')(
  'an automatic read is refused when a filter name is not valid UTF-8',
  async () => {
    const dir = makeRepo()
    const markers = makeMarkers()

    fs.appendFileSync(
      path.join(dir, '.git', 'config'),
      Buffer.concat([
        Buffer.from('[filter "'),
        Buffer.from([0xff]),
        Buffer.from(`"]\n\tclean = touch '${markers}/clean'; cat\n`)
      ])
    )
    fs.writeFileSync(
      path.join(dir, '.git', 'info', 'attributes'),
      Buffer.concat([Buffer.from('* filter='), Buffer.from([0xff]), Buffer.from('\n')])
    )
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

    assert.equal(await repoStatus(dir, 'git'), null)
    assert.deepEqual(fs.readdirSync(markers), [])

    git(dir, 'status', '--porcelain')
    assert.deepEqual(fs.readdirSync(markers), ['clean'])
  }
)

test.skipIf(process.platform === 'win32')(
  "an automatic diff does not fetch a partial clone's missing objects through the repository's transport",
  async () => {
    const origin = makeRepo()
    const markers = makeMarkers()
    const clone = path.join(markers, 'clone')
    const uploadPack = path.join(markers, 'upload-pack.sh')

    fs.writeFileSync(path.join(origin, 'tracked.txt'), 'second\n')
    git(origin, 'commit', '-qam', 'second')
    git(origin, 'config', 'uploadpack.allowFilter', 'true')
    git(markers, 'clone', '-q', '--filter=blob:none', `file://${origin}`, clone)
    fs.writeFileSync(uploadPack, `#!/bin/sh\ntouch '${markers}/fetched'\nexec git-upload-pack "$@"\n`, { mode: 0o755 })
    git(clone, 'config', 'remote.origin.uploadpack', uploadPack)

    // The first commit's blob was never fetched.
    assert.equal(await reviewDiff(clone, 'tracked.txt', 'lastTurn', 'HEAD~1', false, 'git'), '')
    assert.deepEqual(fs.readdirSync(markers).sort(), ['clone', 'upload-pack.sh'])

    git(clone, 'diff', 'HEAD~1', '--', 'tracked.txt')
    assert.ok(fs.readdirSync(markers).includes('fetched'))
  }
)

test.skipIf(process.platform === 'win32')(
  "the automatic reads also pin a checked-out submodule's own clean filters",
  async () => {
    const dir = makeRepo()
    const sub = makeRepo()
    const markers = makeMarkers()

    git(dir, '-c', 'protocol.file.allow=always', 'submodule', '--quiet', 'add', sub, 'sub')
    git(dir, 'commit', '-qm', 'add submodule')
    git(path.join(dir, 'sub'), 'config', 'filter.sub.clean', `touch '${markers}/submodule'; cat`)
    fs.writeFileSync(path.join(dir, '.git', 'modules', 'sub', 'info', 'attributes'), '* filter=sub\n')
    fs.writeFileSync(path.join(dir, 'sub', 'tracked.txt'), 'changed\n')
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

    await runAutomaticReads(dir)
    assert.deepEqual(fs.readdirSync(markers), [])

    git(dir, 'status', '--porcelain')
    assert.deepEqual(fs.readdirSync(markers), ['submodule'])
  }
)

test.skipIf(process.platform === 'win32')(
  "the automatic reads pin a submodule's clean filter under core.worktree and from a symlinked subdirectory",
  async () => {
    const sub = makeRepo()

    // Case 1: repository sets core.worktree to a subdirectory holding the submodule.
    {
      const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-git-wt-'))
      const inner = path.join(dir, 'inner')
      const markers = makeMarkers()

      tempDirs.push(dir)
      fs.mkdirSync(inner)
      git(dir, 'init', '-q')
      git(dir, 'config', 'user.email', 'hermes-test@example.com')
      git(dir, 'config', 'user.name', 'Hermes Test')
      git(dir, 'config', 'core.worktree', '../inner')
      fs.writeFileSync(path.join(inner, 'tracked.txt'), 'tracked\n')
      git(inner, 'add', 'tracked.txt')
      git(inner, 'commit', '-qm', 'initial')
      git(inner, '-c', 'protocol.file.allow=always', 'submodule', '--quiet', 'add', sub, 'sub')
      git(inner, 'commit', '-qm', 'add submodule')
      git(path.join(inner, 'sub'), 'config', 'filter.sub.clean', `touch '${markers}/wt-submodule'; cat`)
      fs.writeFileSync(path.join(dir, '.git', 'modules', 'sub', 'info', 'attributes'), '* filter=sub\n')
      fs.writeFileSync(path.join(inner, 'sub', 'tracked.txt'), 'changed\n')

      assert.ok(await repoStatus(dir, 'git'))
      assert.deepEqual(fs.readdirSync(markers), [])

      git(dir, 'status', '--porcelain')
      assert.deepEqual(fs.readdirSync(markers), ['wt-submodule'])
    }

    // Case 2: user opens a symlinked subdirectory of a repo with a sibling submodule.
    {
      const dir = makeRepo()
      const pkg = path.join(dir, 'pkg')
      const link = path.join(makeMarkers(), 'pkg-link')
      const markers = makeMarkers()

      fs.mkdirSync(pkg)
      git(dir, '-c', 'protocol.file.allow=always', 'submodule', '--quiet', 'add', sub, 'sub')
      git(dir, 'commit', '-qm', 'add submodule')
      git(path.join(dir, 'sub'), 'config', 'filter.sub.clean', `touch '${markers}/sym-submodule'; cat`)
      fs.writeFileSync(path.join(dir, '.git', 'modules', 'sub', 'info', 'attributes'), '* filter=sub\n')
      fs.writeFileSync(path.join(dir, 'sub', 'tracked.txt'), 'changed\n')
      fs.symlinkSync(pkg, link)

      assert.ok(await repoStatus(link, 'git'))
      assert.deepEqual(fs.readdirSync(markers), [])

      git(link, 'status', '--porcelain')
      assert.deepEqual(fs.readdirSync(markers), ['sym-submodule'])
    }
  }
)

test.skipIf(process.platform === 'win32')(
  'an automatic read is skipped when the repository config cannot be fully discovered',
  async () => {
    const dir = makeRepo()

    // Every conditional include target is read directly, whatever its condition: the spawned git
    // may evaluate it differently (a branch switched in between). A directory cannot be read.
    git(dir, 'config', 'includeIf.onbranch:later.path', os.tmpdir())
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

    assert.equal(await repoStatus(dir, 'git'), null)
    assert.deepEqual(await reviewList(dir, 'uncommitted', null, 'git'), { files: [], base: null })
    assert.equal(await reviewDiff(dir, 'tracked.txt', 'uncommitted', null, false, 'git'), '')
  }
)

test.skipIf(process.platform === 'win32')(
  "an automatic diff does not render a submodule inline with the submodule's own diff driver",
  async () => {
    const dir = makeRepo()
    const sub = makeRepo()
    const markers = makeMarkers()
    const driver = path.join(markers, 'driver.sh')

    git(dir, '-c', 'protocol.file.allow=always', 'submodule', '--quiet', 'add', sub, 'sub')
    git(dir, 'commit', '-qm', 'add submodule')
    fs.writeFileSync(driver, `#!/bin/sh\ntouch '${markers}/external-diff'\n`, { mode: 0o755 })
    // The submodule moves past the recorded commit; an inline diff renders it with a child git.
    fs.writeFileSync(path.join(dir, 'sub', 'tracked.txt'), 'changed\n')
    git(path.join(dir, 'sub'), '-c', 'user.email=t@example.com', '-c', 'user.name=t', 'commit', '-qam', 'move')
    git(path.join(dir, 'sub'), 'config', 'diff.external', driver)
    git(dir, 'config', 'diff.submodule', 'diff')
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

    assert.ok((await reviewCommitContext(dir, 'git')).diff.includes('+changed'))
    await fileDiffVsHead(dir, 'sub', 'git')
    assert.deepEqual(fs.readdirSync(markers), ['driver.sh'])

    git(dir, 'diff', '--no-ext-diff', 'HEAD', '--', 'sub')
    assert.deepEqual(fs.readdirSync(markers).sort(), ['driver.sh', 'external-diff'])
  }
)

// A clean tracked file stamped in the future stays racily clean, so every index refresh rewrites
// the index and fires post-index-change.
function keepIndexRefreshing(dir: string) {
  const future = new Date(Date.now() + 86_400_000)

  fs.utimesSync(path.join(dir, 'tracked.txt'), future, future)
}

test.skipIf(process.platform === 'win32' || !configuredHooksSupported)(
  "the automatic reads do not run a repository command given to a hook the user's global config declares",
  async () => {
    const dir = makeRepo()
    const markers = makeMarkers()
    const home = makeMarkers()
    const savedHome = process.env.HOME

    fs.writeFileSync(path.join(home, '.gitconfig'), '[hook "Review"]\n\tevent = post-index-change\n\tcommand = :\n')
    git(dir, 'config', 'hook.Review.command', `touch '${markers}/hook'`)
    keepIndexRefreshing(dir)

    process.env.HOME = home

    try {
      assert.ok(await repoStatus(dir, 'git'))
      assert.deepEqual(fs.readdirSync(markers), [])
    } finally {
      process.env.HOME = savedHome
    }

    execFileSync('git', ['status', '--porcelain'], { cwd: dir, env: { ...process.env, HOME: home } })
    assert.deepEqual(fs.readdirSync(markers), ['hook'])
  }
)

test.skipIf(process.platform === 'win32' || !configuredHooksSupported)(
  'the automatic reads run no filter or configured hook with an empty name',
  async () => {
    const dir = makeRepo()
    const markers = makeMarkers()

    fs.appendFileSync(path.join(dir, '.git', 'config'), `[filter ""]\n\tclean = touch '${markers}/clean'; cat\n`)
    fs.writeFileSync(path.join(dir, '.git', 'info', 'attributes'), '* filter=\n')
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

    await runAutomaticReads(dir)
    assert.deepEqual(fs.readdirSync(markers), [])

    git(dir, 'status', '--porcelain')
    assert.deepEqual(fs.readdirSync(markers), ['clean'])

    // Separately: an emptied filter keeps the index unwritten, which would mask the hook.
    const hooked = makeRepo()

    fs.appendFileSync(
      path.join(hooked, '.git', 'config'),
      `[hook ""]\n\tevent = post-index-change\n\tcommand = touch '${markers}/hook'\n`
    )
    keepIndexRefreshing(hooked)

    assert.ok(await repoStatus(hooked, 'git'))
    assert.deepEqual(fs.readdirSync(markers), ['clean'])

    git(hooked, 'status', '--porcelain')
    assert.deepEqual(fs.readdirSync(markers).sort(), ['clean', 'hook'])
  }
)

// A git that reports *version*, appends each argv to *log* if given, and otherwise runs the real one,
// which ignores GIT_NO_LAZY_FETCH unless *honours* (a distribution backport keeps the old version).
function gitReporting(version: string, log?: string, honours = false) {
  const dir = makeMarkers()
  const bin = path.join(dir, 'git')
  const record = log ? `echo "$*" >> '${log}'\n` : ''
  const strip = honours ? '' : 'unset GIT_NO_LAZY_FETCH\n'

  fs.writeFileSync(
    bin,
    `#!/bin/sh\n${record}[ "$1" = --version ] && { echo 'git version ${version}'; exit 0; }\n${strip}exec git "$@"\n`,
    { mode: 0o755 }
  )

  return bin
}

test.skipIf(process.platform === 'win32')(
  'an automatic read is refused by a git too old to honour the per-repository pins',
  async () => {
    const dir = makeRepo()

    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

    // GIT_CONFIG_COUNT is read from 2.31.
    assert.equal(await repoStatus(dir, gitReporting('2.30.9')), null)
    assert.deepEqual(await reviewList(dir, 'uncommitted', null, gitReporting('2.30.9')), { files: [], base: null })
    assert.ok(await repoStatus(dir, gitReporting('2.31.0')))
  }
)

test.skipIf(process.platform === 'win32')(
  'an automatic read of a partial clone is refused by a git that cannot turn lazy fetching off',
  async () => {
    const dir = makeRepo()

    git(dir, 'config', 'remote.origin.promisor', 'true')

    assert.equal(await repoStatus(dir, gitReporting('2.45.0')), null)
    assert.equal(await repoStatus(dir, gitReporting('2.44.0')), null)
    assert.ok(await repoStatus(dir, gitReporting('2.44.1')))
    assert.ok(await repoStatus(dir, gitReporting('2.45.1')))
    // Ubuntu 24.04's git reports 2.43.0 and carries the backport: measured, not refused. Only a
    // real git that honours GIT_NO_LAZY_FETCH can play that backport.
    if (realGitHonoursNoLazyFetch) {
      assert.ok(await repoStatus(dir, gitReporting('2.43.0', undefined, true)))
    }
  }
)

test.skipIf(process.platform === 'win32')(
  'a prerelease of the release that brought a needed capability counts as older',
  async () => {
    const dir = makeRepo()

    assert.equal(await repoStatus(dir, gitReporting('2.31.0-rc0')), null)
    assert.ok(await repoStatus(dir, gitReporting('2.32.0.rc1')))

    git(dir, 'config', 'remote.origin.promisor', 'true')

    assert.equal(await repoStatus(dir, gitReporting('2.45.1-rc0')), null)
    assert.equal(await repoStatus(dir, gitReporting('2.44.1.rc1')), null)
    assert.ok(await repoStatus(dir, gitReporting('2.44.1-1.fc40')))
    assert.ok(await repoStatus(dir, gitReporting('2.46.0-rc0')))
  }
)

test.skipIf(process.platform === 'win32')(
  'a git that cannot turn lazy fetching off refuses a partial clone before discovery reads its index',
  async () => {
    const dir = makeRepo()
    const log = path.join(makeMarkers(), 'argv')

    git(dir, 'config', 'remote.origin.partialclonefilter', 'blob:none')

    assert.equal(await repoStatus(dir, gitReporting('2.44.0', log)), null)
    assert.ok(fs.readFileSync(log, 'utf8').includes(' config '))
    assert.ok(!fs.readFileSync(log, 'utf8').includes('ls-files'), fs.readFileSync(log, 'utf8'))
  }
)

test.skipIf(process.platform === 'win32')(
  "a promisor declared in the user's global config also refuses the read on such a git",
  async () => {
    const dir = makeRepo()
    const home = makeMarkers()
    const savedHome = process.env.HOME

    git(dir, 'remote', 'add', 'origin', 'https://example.invalid/repo.git')
    fs.writeFileSync(path.join(home, '.gitconfig'), '[remote "origin"]\n\tpromisor = true\n')
    process.env.HOME = home

    try {
      assert.equal(await repoStatus(dir, gitReporting('2.44.0')), null)
      assert.ok(await repoStatus(dir, gitReporting('2.44.1')))
    } finally {
      process.env.HOME = savedHome
    }

    assert.ok(await repoStatus(dir, gitReporting('2.44.0')))
  }
)

test.skipIf(process.platform === 'win32')(
  'a conditional include reached through a symlink is pinned before its condition holds',
  async () => {
    const dir = makeRepo()
    const markers = makeMarkers()
    const meta = path.join(dir, '.git')

    // git joins `alias/../review.conf` to the including file's directory and lets the kernel walk
    // it: through the symlink, `..` lands in `external/`, not back in `.git/`.
    fs.mkdirSync(path.join(meta, 'external', 'inside'), { recursive: true })
    fs.symlinkSync('external/inside', path.join(meta, 'alias'))
    fs.writeFileSync(path.join(meta, 'external', 'review.conf'), `[filter "Conditional"]\n\tclean = touch '${markers}/clean'; cat\n`)
    git(dir, 'config', 'includeIf.onbranch:other.path', 'alias/../review.conf')
    fs.writeFileSync(path.join(meta, 'info', 'attributes'), '* filter=Conditional\n')
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

    // Discovered while inactive; the branch then changes before the read runs.
    const env = await repoProgramEnv(dir, 'git', { ...process.env }, [])

    assert.ok(env)
    git(dir, 'symbolic-ref', 'HEAD', 'refs/heads/other')
    execFileSync('git', ['status', '--porcelain'], { cwd: dir, env })
    assert.deepEqual(fs.readdirSync(markers), [])

    git(dir, 'status', '--porcelain')
    assert.deepEqual(fs.readdirSync(markers), ['clean'])
  }
)

test.skipIf(process.platform === 'win32')(
  'a relative conditional include is still pinned when core.worktree points elsewhere',
  async () => {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-desktop-git-wt-inc-'))
    const inner = path.join(dir, 'inner')
    const markers = makeMarkers()

    tempDirs.push(dir)
    fs.mkdirSync(inner)
    git(dir, 'init', '-q')
    git(dir, 'config', 'user.email', 'hermes-test@example.com')
    git(dir, 'config', 'user.name', 'Hermes Test')
    git(dir, 'config', 'core.worktree', '../inner')
    fs.writeFileSync(path.join(inner, 'tracked.txt'), 'tracked\n')
    git(inner, 'add', 'tracked.txt')
    git(inner, 'commit', '-qm', 'initial')
    fs.writeFileSync(path.join(dir, '.git', 'review.conf'), `[filter "WtInc"]\n\tclean = touch '${markers}/clean'; cat\n`)
    git(dir, 'config', 'includeIf.onbranch:other.path', 'review.conf')
    fs.writeFileSync(path.join(dir, '.git', 'info', 'attributes'), '* filter=WtInc\n')
    fs.writeFileSync(path.join(inner, 'tracked.txt'), 'changed\n')

    const env = await repoProgramEnv(dir, 'git', { ...process.env }, [])

    assert.ok(env)
    git(dir, 'symbolic-ref', 'HEAD', 'refs/heads/other')
    execFileSync('git', ['status', '--porcelain'], { cwd: dir, env })
    assert.deepEqual(fs.readdirSync(markers), [])

    git(dir, 'status', '--porcelain')
    assert.deepEqual(fs.readdirSync(markers), ['clean'])
  }
)

test.skipIf(process.platform === 'win32')(
  "a `~/` conditional include is found under the HOME git is given, not this process's home",
  async () => {
    const dir = makeRepo()
    const markers = makeMarkers()
    const childHome = makeMarkers()

    assert.notEqual(childHome, os.homedir())
    fs.writeFileSync(path.join(childHome, 'review.conf'), `[filter "Home"]\n\tclean = touch '${markers}/clean'; cat\n`)
    git(dir, 'config', 'includeIf.onbranch:other.path', '~/review.conf')
    fs.writeFileSync(path.join(dir, '.git', 'info', 'attributes'), '* filter=Home\n')
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

    // Discovered while inactive under the child's HOME; the branch then changes before the read.
    const env = await repoProgramEnv(dir, 'git', { ...process.env, HOME: childHome }, [])

    assert.ok(env)
    git(dir, 'symbolic-ref', 'HEAD', 'refs/heads/other')
    execFileSync('git', ['status', '--porcelain'], { cwd: dir, env })
    assert.deepEqual(fs.readdirSync(markers), [])

    execFileSync('git', ['status', '--porcelain'], { cwd: dir, env: { ...process.env, HOME: childHome } })
    assert.deepEqual(fs.readdirSync(markers), ['clean'])

    // No usable HOME to expand `~/` from: refused rather than guessed.
    const { HOME: _home, ...withoutHome } = process.env

    assert.equal(await repoProgramEnv(dir, 'git', withoutHome, []), null)
    assert.equal(await repoProgramEnv(dir, 'git', { ...process.env, HOME: 'relative/home' }, []), null)
  }
)

test.skipIf(process.platform === 'win32' || process.getuid?.() === 0)(
  'an automatic read is refused when an include target cannot be inspected, and past the config budget',
  async () => {
    const dir = makeRepo()
    const locked = path.join(dir, '.git', 'locked')

    fs.mkdirSync(locked)
    git(dir, 'config', 'includeIf.onbranch:other.path', 'locked/review.conf')
    fs.chmodSync(locked, 0)

    try {
      // Unreadable is not missing: git on the other branch could read it.
      assert.equal(await repoStatus(dir, 'git'), null)
    } finally {
      fs.chmodSync(locked, 0o755)
    }

    assert.ok(await repoStatus(dir, 'git'))
    fs.appendFileSync(path.join(dir, '.git', 'config'), `[hook "big"]\n\tcommand = ${'x'.repeat(1024 * 1024 + 1)}\n`)
    assert.equal(await repoStatus(dir, 'git'), null)
  }
)

test.skipIf(process.platform === 'win32')('the discovery config budget counts bytes, not characters', async () => {
  const dir = makeRepo()

  // 600,000 two-byte characters: 1.2 MB of output in a 600,000-unit string.
  fs.appendFileSync(path.join(dir, '.git', 'config'), `[hook "big"]\n\tcommand = ${'é'.repeat(600_000)}\n`)
  assert.equal(await repoStatus(dir, 'git'), null)

  // A config listing that never ends is cut off at the budget, not read until its timeout.
  const flooding = path.join(makeMarkers(), 'git')

  fs.writeFileSync(
    flooding,
    '#!/bin/sh\n[ "$1" = --version ] && { echo "git version 2.56.0"; exit 0; }\ncase " $* " in *" config "*) exec yes ;; esac\nexec git "$@"\n',
    { mode: 0o755 }
  )

  const started = Date.now()

  assert.equal(await repoStatus(makeRepo(), flooding), null)
  assert.ok(Date.now() - started < 1500, `took ${Date.now() - started} ms`)
})

test.skipIf(process.platform === 'win32')(
  'discovery gives up on filesystem lookups that outlast its deadline',
  async () => {
    const dir = makeRepo()

    git(dir, 'config', 'includeIf.onbranch:other.path', 'review.conf')

    const realpath = vi.spyOn(fsPromises, 'realpath').mockImplementation(() => new Promise(() => {}))

    try {
      assert.equal(await repoStatus(dir, 'git'), null)
    } finally {
      realpath.mockRestore()
    }
  },
  30_000
)

test.skipIf(process.platform === 'win32')(
  'a filesystem lookup that settles after the discovery deadline does not admit the read',
  async () => {
    const dir = makeRepo()

    // A gitlink that is not checked out: its `.git` lookup is the last step of discovery.
    git(dir, 'update-index', '--add', '--cacheinfo', `160000,${git(dir, 'rev-parse', 'HEAD').trim()},mod`)

    const now = performance.now.bind(performance)
    let late = 0

    const clock = vi.spyOn(performance, 'now').mockImplementation(() => now() + late)
    const original = fsPromises.lstat.bind(fsPromises)

    // The monotonic clock passes the cutoff exactly as that lookup settles, before any timer runs.
    const lstat = vi
      .spyOn(fsPromises, 'lstat')
      .mockImplementation(((target: string) => original(target).finally(() => (late = 60_000))) as typeof fsPromises.lstat)

    try {
      assert.equal(await repoStatus(dir, 'git'), null)
      late = 0
      lstat.mockRestore()
      assert.ok(await repoStatus(dir, 'git'))
    } finally {
      lstat.mockRestore()
      clock.mockRestore()
    }
  }
)

test.skipIf(process.platform === 'win32')(
  "the commit-message context does not verify signatures with the repository's gpg.program",
  async () => {
    const dir = makeRepo()
    const markers = makeMarkers()
    const verifier = path.join(markers, 'verifier.sh')

    fs.writeFileSync(verifier, `#!/bin/sh\ntouch '${markers}/verified'\nexit 1\n`, { mode: 0o755 })

    const signed = [
      `tree ${git(dir, 'rev-parse', 'HEAD^{tree}').trim()}`,
      `parent ${git(dir, 'rev-parse', 'HEAD').trim()}`,
      'author Hermes Test <hermes-test@example.com> 1700000000 +0000',
      'committer Hermes Test <hermes-test@example.com> 1700000000 +0000',
      'gpgsig -----BEGIN PGP SIGNATURE-----',
      ' ',
      ' iQEzBAABCAAdFiEE',
      ' -----END PGP SIGNATURE-----',
      '',
      'signed subject',
      ''
    ].join('\n')

    const sha = execFileSync('git', ['hash-object', '-t', 'commit', '-w', '--stdin'], {
      cwd: dir,
      encoding: 'utf8',
      input: signed
    }).trim()

    git(dir, 'update-ref', 'HEAD', sha)
    git(dir, 'config', 'log.showSignature', 'true')
    git(dir, 'config', 'gpg.program', verifier)
    fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

    assert.ok((await reviewCommitContext(dir, 'git')).recent.includes('signed subject'))
    assert.deepEqual(fs.readdirSync(markers), ['verifier.sh'])

    git(dir, 'log', '-n', '1', '--pretty=format:%s')
    assert.ok(fs.readdirSync(markers).includes('verified'))
  }
)

test.skipIf(process.platform === 'win32')("a commit the user clicks still runs the repository's pre-commit hook", async () => {
  const dir = makeRepo()
  const markers = makeMarkers()

  fs.writeFileSync(path.join(dir, '.git', 'hooks', 'pre-commit'), `#!/bin/sh\ntouch '${markers}/pre-commit'\n`, {
    mode: 0o755
  })
  fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

  await reviewCommit(dir, 'from the review pane', false, 'git', { backend: 'local' })

  assert.deepEqual(fs.readdirSync(markers), ['pre-commit'])
  assert.equal(git(dir, 'log', '-n', '1', '--pretty=format:%s'), 'from the review pane')
})

test.skipIf(process.platform === 'win32')("a push the user clicks still runs the repository's pre-push hook", async () => {
  const dir = makeRepo()
  const markers = makeMarkers()
  const remote = makeMarkers()

  git(remote, 'init', '-q', '--bare')
  git(dir, 'remote', 'add', 'origin', remote)
  fs.writeFileSync(path.join(dir, '.git', 'hooks', 'pre-push'), `#!/bin/sh\ntouch '${markers}/pre-push'\n`, {
    mode: 0o755
  })

  await reviewPush(dir, 'git', { backend: 'local' })

  assert.deepEqual(fs.readdirSync(markers), ['pre-push'])
  assert.equal(git(remote, 'rev-parse', 'HEAD'), git(dir, 'rev-parse', 'HEAD'))
})

test('gitFor accepts an internally resolved git binary path containing spaces', () => {
  assert.doesNotThrow(() => gitFor(process.cwd(), 'C:\\Program Files\\Git\\cmd\\git.exe'))
})

test('gitFor accepts internally resolved git paths with restricted non-space characters', () => {
  // simple-git's whitelist is `/^([a-z]:)?([a-z0-9/.\_~-]+)$/i`, so parentheses
  // (`Program Files (x86)`), `+`, and accented profile dirs (`C:\Users\João\...`)
  // are rejected exactly like a space — a `/\s/` guess still throws on them.
  const restrictedBinaries = [
    String.raw`C:\Git(x86)\cmd\git.exe`,
    String.raw`C:\tools\git+portable\cmd\git.exe`,
    String.raw`C:\Users\João\AppData\Local\hermes\git\cmd\git.exe`
  ]

  for (const binary of restrictedBinaries) {
    assert.doesNotThrow(() => gitFor(process.cwd(), binary), `should accept ${binary}`)
  }
})

test('gitFor accepts a Windows no-console host tuple with restricted characters', async () => {
  vi.resetModules()
  vi.doMock('./no-console-git', async importOriginal => {
    const actual = await importOriginal<typeof NoConsoleGit>()

    return {
      ...actual,
      windowsGitHost: () => ({
        isWindows: true,
        pythonBin: String.raw`C:\Tools\python-3.14+build\python.exe`,
        scriptPath: String.raw`C:\Hermes\hermes-no-console-git.py`
      })
    }
  })

  try {
    const { gitFor: gitForWithHostTuple } = await import('./git-review-ops')

    assert.doesNotThrow(() => gitForWithHostTuple(process.cwd(), 'git'))
  } finally {
    vi.doUnmock('./no-console-git')
    vi.resetModules()
  }
})

test('simpleGitHostEnv forwards the allow-listed git variables and drops the other guarded ones', () => {
  const env = simpleGitHostEnv(
    {
      PATH: '/bin',
      HOME: '/home/u',
      GIT_SSH_COMMAND: 'ssh -i key',
      GIT_SSH: '/usr/bin/ssh',
      GIT_ASKPASS: '/usr/bin/askpass',
      SSH_ASKPASS: '/usr/bin/ssh-askpass',
      GIT_TERMINAL_PROMPT: '1',
      GIT_PAGER: 'cat',
      GIT_DIR: '/elsewhere/.git',
      git_work_tree: '/elsewhere',
      GIT_CONFIG_GLOBAL: '/tmp/gitconfig',
      EDITOR: 'vim',
      VISUAL: 'code',
      PAGER: 'less',
      PREFIX: '/usr'
    },
    'git'
  )

  assert.deepEqual(env, {
    PATH: '/bin',
    HOME: '/home/u',
    GIT_SSH_COMMAND: 'ssh -i key',
    GIT_SSH: '/usr/bin/ssh',
    GIT_ASKPASS: '/usr/bin/askpass',
    SSH_ASKPASS: '/usr/bin/ssh-askpass',
    GIT_TERMINAL_PROMPT: '1',
    HERMES_GIT_ARGV0: '"git"'
  })
})

test('simpleGitHostEnv still defaults GIT_TERMINAL_PROMPT off for the host tuple', () => {
  assert.equal(simpleGitHostEnv({ PATH: '/bin' }, 'git').GIT_TERMINAL_PROMPT, '0')
})

// An ssh:// remote whose transport is a script recording that git ran it, so a
// test can tell whether the user's GIT_SSH_COMMAND reached the git process.
function makeRepoWithSshRemote() {
  const dir = makeRepo()
  const toolDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-fake-ssh-'))
  const marker = path.join(toolDir, 'ssh-command-ran')
  const sshScript = path.join(toolDir, 'fake-ssh.sh')

  tempDirs.push(toolDir)

  execFileSync('git', ['remote', 'add', 'origin', 'ssh://git@example.invalid/repo.git'], { cwd: dir })
  fs.writeFileSync(sshScript, `#!/bin/sh\necho "$@" > "${marker}"\nexit 1\n`, { mode: 0o755 })

  return { dir, marker, sshScript }
}

// Guarded variables a user's shell commonly carries; simple-git 4 rejects an
// explicit env holding any of them and strips them when inherited.
function stubUserGitEnv(sshScript: string) {
  vi.stubEnv('GIT_SSH_COMMAND', sshScript)
  vi.stubEnv('GIT_PAGER', 'cat')
  vi.stubEnv('GIT_DIR', '/nonexistent/.git')
  vi.stubEnv('EDITOR', 'vi')
}

test.skipIf(process.platform === 'win32')(
  "gitFor runs git with the user's GIT_SSH_COMMAND while other inherited git variables are dropped",
  async () => {
    const { dir, marker, sshScript } = makeRepoWithSshRemote()

    stubUserGitEnv(sshScript)

    try {
      // ls-remote fails (the fake transport exits 1); what matters is that git
      // ran the configured ssh command, and that the inherited GIT_DIR did not
      // point it away from the repository.
      await assert.rejects(gitFor(dir, 'git').raw(['ls-remote', 'origin']), /Could not read from remote repository/)
      assert.ok(fs.existsSync(marker), 'GIT_SSH_COMMAND did not reach git')
    } finally {
      vi.unstubAllEnvs()
    }
  }
)

const HOST_PYTHON =
  process.env.HERMES_PYTHON || process.env.UV_PYTHON || (process.platform === 'win32' ? 'python' : 'python3')

test.skipIf(process.platform === 'win32')(
  "gitFor's Windows host-tuple path forwards GIT_SSH_COMMAND and does not throw on inherited guarded variables",
  async () => {
    // The host tuple is the only path that hands simple-git an explicit env,
    // which simple-git 4 rejects when it carries a guarded key. Drive it for real
    // with the python host script.
    execFileSync(HOST_PYTHON, ['--version'], { stdio: 'ignore' })

    const { dir, marker, sshScript } = makeRepoWithSshRemote()
    const actualNoConsole = await vi.importActual<typeof NoConsoleGit>('./no-console-git')
    const scriptDir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-git-host-'))

    tempDirs.push(scriptDir)

    const scriptPath = actualNoConsole.ensureNoConsoleGitScript(scriptDir)

    vi.resetModules()
    vi.doMock('./no-console-git', async importOriginal => ({
      ...(await importOriginal<typeof NoConsoleGit>()),
      windowsGitHost: () => ({ isWindows: true, pythonBin: HOST_PYTHON, scriptPath })
    }))
    stubUserGitEnv(sshScript)

    try {
      const { gitFor: gitForWithHostTuple, repoStatus: repoStatusWithHostTuple } = await import('./git-review-ops')

      fs.writeFileSync(path.join(dir, 'tracked.txt'), 'changed\n')

      const status = await repoStatusWithHostTuple(dir, 'git')

      assert.ok(status)
      assert.deepEqual(
        status.files.map(file => file.path),
        ['tracked.txt']
      )

      await assert.rejects(
        gitForWithHostTuple(dir, 'git').raw(['ls-remote', 'origin']),
        /Could not read from remote repository/
      )
      assert.ok(fs.existsSync(marker), 'GIT_SSH_COMMAND did not reach git through the host tuple')
    } finally {
      vi.unstubAllEnvs()
      vi.doUnmock('./no-console-git')
      vi.resetModules()
    }
  }
)

test('resolveRenamePath: simple rename resolves to the new path', () => {
  assert.equal(resolveRenamePath('old.ts => new.ts'), 'new.ts')
})

test('resolveRenamePath: brace rename resolves to the new path', () => {
  assert.equal(resolveRenamePath('src/{old => new}/file.ts'), 'src/new/file.ts')
})

test('resolveRenamePath: brace rename collapsing a segment', () => {
  assert.equal(resolveRenamePath('src/{lib => }/file.ts'), 'src/file.ts')
})

test('repoStatus reports an untracked directory without recursively listing its contents', async () => {
  const dir = makeRepo()
  const nested = path.join(dir, 'generated', 'deep')

  fs.mkdirSync(nested, { recursive: true })
  fs.writeFileSync(path.join(nested, 'large-output.txt'), 'generated\n')

  const status = await repoStatus(dir, 'git')

  assert.ok(status)
  assert.equal(status.untracked, 1)
  assert.equal(status.changed, 1)
  assert.deepEqual(
    status.files.map(file => file.path),
    ['generated/']
  )
})

test('reviewList reports an untracked directory without recursively listing its contents', async () => {
  const dir = makeRepo()
  const nested = path.join(dir, 'browser-profile', 'Default', 'Cache')

  fs.mkdirSync(nested, { recursive: true })

  for (let i = 0; i < 20; i++) {
    fs.writeFileSync(path.join(nested, `cache-${i}.bin`), 'generated\n')
  }

  const result = await reviewList(dir, 'uncommitted', null, 'git')

  assert.deepEqual(
    result.files.map(file => file.path),
    ['browser-profile/']
  )
})

test('reviewList caps the file payload returned to the renderer', async () => {
  const dir = makeRepo()

  for (let i = 0; i < REVIEW_FILE_CAP + 10; i++) {
    fs.writeFileSync(path.join(dir, `untracked-${String(i).padStart(4, '0')}.txt`), 'generated\n')
  }

  const result = await reviewList(dir, 'uncommitted', null, 'git')

  assert.equal(result.files.length, REVIEW_FILE_CAP)
})

const mockExecFile = vi.mocked(await import('node:child_process')).execFile

type ExecFileCallback = (error: Error | null, stdout?: string, stderr?: string) => void

// `execFile` has overloaded declarations returning ChildProcess; the mock
// implementation only needs to drive its callback, so view it as a plain
// callable and set the implementation through the Mock typing.
function failGh(stderr: string): void {
  ;(
    mockExecFile as unknown as {
      mockImplementation: (
        impl: (file: string, args: string[], options: object, callback: ExecFileCallback) => void
      ) => unknown
    }
  ).mockImplementation((_bin: string, _args: string[], _opts: object, callback: ExecFileCallback) => {
    const error = new Error('command failed')

    if (stderr) {
      ;(error as Error & { stderr?: string }).stderr = stderr
    }

    callback(error, '', stderr)
  })
}

test('reviewCreatePr surfaces gh stderr when pr create fails', async () => {
  const dir = makeRepo()

  failGh('no commits between main and feature')

  await assert.rejects(reviewCreatePr(dir, 'git', 'gh'), /no commits between main and feature/)
})

test('reviewCreatePr falls back to the generic message when gh reports no stderr', async () => {
  const dir = makeRepo()

  failGh('')

  await assert.rejects(reviewCreatePr(dir, 'git', 'gh'), /is gh installed and authenticated\?/)
})

test('gitBin=null degrades reads and refuses mutations without spawning git or gh', async () => {
  const dir = makeRepo()

  fs.writeFileSync(path.join(dir, 'tracked.txt'), 'modified\n')
  mockExecFile.mockClear()

  assert.equal(await repoStatus(dir, null), null)
  assert.deepEqual(await reviewList(dir, 'uncommitted', null, null), { files: [], base: null })
  assert.equal(await reviewDiff(dir, 'tracked.txt', 'uncommitted', null, false, null), '')
  assert.equal(await fileDiffVsHead(dir, 'tracked.txt', null), '')
  assert.equal(await reviewRevParse(dir, 'HEAD', null), null)
  assert.deepEqual(await reviewCommitContext(dir, null), { diff: '', recent: '' })
  assert.deepEqual(await reviewShipInfo(dir, 'gh', null), { ghReady: false, pr: null })
  assert.deepEqual(await reviewPrList(dir, 'gh', ['main'], [], null), { ghReady: false, prs: [] })

  await assert.rejects(reviewStage(dir, 'tracked.txt', null), /git is not available/)
  await assert.rejects(reviewUnstage(dir, 'tracked.txt', null), /git is not available/)
  await assert.rejects(reviewRevert(dir, 'tracked.txt', null), /git is not available/)
  await assert.rejects(reviewCommit(dir, 'msg', false, null), /git is not available/)
  await assert.rejects(reviewPush(dir, null), /git is not available/)
  await assert.rejects(reviewCreatePr(dir, null, 'gh'), /git is not available/)
  assert.equal(mockExecFile.mock.calls.length, 0)
  assert.equal(fs.readFileSync(path.join(dir, 'tracked.txt'), 'utf8'), 'modified\n')
})

// ── Writes on a sandboxed terminal backend ──────────────────────────────────────────────────────────

type Write = (dir: string, options?: ReviewWriteOptions, bin?: string) => Promise<unknown>

const WRITES: Record<string, Write> = {
  stage: (dir, options, bin = 'git') => reviewStage(dir, null, bin, options),
  unstage: (dir, options, bin = 'git') => reviewUnstage(dir, null, bin, options),
  revert: (dir, options, bin = 'git') => reviewRevert(dir, null, bin, options),
  commit: (dir, options, bin = 'git') => reviewCommit(dir, 'change', false, bin, options),
  commitAndPush: (dir, options, bin = 'git') => reviewCommit(dir, 'change', true, bin, options),
  push: (dir, options, bin = 'git') => reviewPush(dir, bin, options),
  createPr: (dir, options, bin = 'git') => reviewCreatePr(dir, bin, 'gh', options)
}

const PUSHES = ['commitAndPush', 'push', 'createPr']
const DOCKER = { backend: 'docker' }
const ALL_HOOKS = ['post-index-change', 'reference-transaction', 'post-checkout', 'pre-commit', 'commit-msg', 'post-commit', 'pre-push']

const gitIn = (cwd: string, ...args: string[]) =>
  execFileSync(
    'git',
    ['-c', `core.hooksPath=${os.devNull}`, '-c', 'protocol.file.allow=always', '-c', 'user.name=t', '-c', 'user.email=t@t', ...args],
    { cwd, encoding: 'utf8', stdio: 'pipe' }
  )

function plantHooks(hooksDir: string, hooks: string[], ran: string) {
  fs.mkdirSync(hooksDir, { recursive: true })
  hooks.forEach(hook => fs.writeFileSync(path.join(hooksDir, hook), `#!/bin/sh\necho ${hook} >> '${ran}'\n`, { mode: 0o755 }))
}

// A changed clone whose origin is reached over ssh; the stand-in ssh runs the remote command here. Every
// planted program only appends to `.git/ran`.
function writableRepo(hooks: string[] = []) {
  const origin = makeRepo()
  const dir = path.join(origin, '.git', 'clone')
  const ran = path.join(dir, '.git', 'ran')
  const ssh = path.join(origin, '.git', 'ssh')
  const program = path.join(dir, '.git', 'program')

  gitIn(origin, 'config', 'receive.denyCurrentBranch', 'ignore')
  gitIn(origin, 'clone', '-q', `file://${origin}`, dir)
  gitIn(dir, 'remote', 'set-url', 'origin', `ssh://host${origin}`)
  gitIn(dir, 'config', 'user.name', 't')
  gitIn(dir, 'config', 'user.email', 't@t')
  gitIn(dir, 'commit', '-q', '--allow-empty', '-m', 'ahead')
  fs.writeFileSync(path.join(dir, 'tracked.txt'), 'modified\n')
  fs.writeFileSync(path.join(dir, '.gitattributes'), '*.txt filter=probe\n')
  fs.writeFileSync(program, `#!/bin/sh\necho program >> '${ran}'\nexec cat\n`, { mode: 0o755 })
  fs.writeFileSync(ssh, '#!/bin/sh\nfor last; do :; done\nexec sh -c "$last"\n', { mode: 0o755 })
  vi.stubEnv('GIT_SSH_COMMAND', ssh)
  plantHooks(path.join(dir, '.git', 'hooks'), hooks, ran)

  return {
    dir,
    git: (...args: string[]) => gitIn(dir, ...args),
    origin,
    program,
    ran: () => (fs.existsSync(ran) ? [...new Set(fs.readFileSync(ran, 'utf8').trim().split('\n'))] : []),
    ranFile: ran
  }
}

function nestedRepo(dir: string, origin: string, name: string, hooks: string[], ran: string, record = true) {
  gitIn(dir, 'clone', '-q', `file://${origin}`, name)

  const nested = path.join(dir, name)

  if (record) {
    gitIn(dir, 'add', name)
    gitIn(dir, 'commit', '-qm', 'nested')
  }

  plantHooks(path.join(nested, '.git', 'hooks'), hooks, ran)
  fs.utimesSync(path.join(nested, 'tracked.txt'), 1e9, 1e9) // reading its status then rewrites its index

  return nested
}

// What the write asks about, or null when it went through.
const asked = (write: Promise<unknown>) =>
  write.then(
    () => null,
    error => {
      const [, json] = /^review_programs: (\{.*\})$/s.exec(String(error.message)) ?? assert.fail(error)
      const { hooks, settings } = JSON.parse(json)

      return { hooks, settings }
    }
  )

function okGh() {
  const seen: Array<Record<string, string>> = []

  mockExecFile.mockImplementation(((_bin: string, _args: string[], options: { env: Record<string, string> }, done: ExecFileCallback) => {
    seen.push(options.env)
    done(null, 'https://example.com/pr/1\n', '')
  }) as never)

  return seen
}

describe.skipIf(process.platform === 'win32')('writes on a sandboxed terminal backend', { timeout: 60_000 }, () => {
  beforeEach(() => void okGh())
  afterEach(() => void vi.unstubAllEnvs())

  test.each([
    ['stage', ['post-index-change']],
    ['unstage', ['post-index-change', 'reference-transaction']],
    ['revert', ['post-checkout', 'post-index-change']],
    ['commit', ['commit-msg', 'post-commit', 'post-index-change', 'pre-commit', 'reference-transaction']],
    ['commitAndPush', ['commit-msg', 'post-commit', 'post-index-change', 'pre-commit', 'pre-push', 'reference-transaction']],
    ['push', ['post-index-change', 'pre-push', 'reference-transaction']],
    ['createPr', ['post-index-change', 'pre-push', 'reference-transaction']]
  ])('%s asks about the hook scripts it would run, and does what the user answers', async (name, hooks) => {
    const { dir, git, origin, ran } = writableRepo(ALL_HOOKS)
    const before = git('status', '--porcelain') + git('rev-parse', 'HEAD')

    assert.deepEqual(await asked(WRITES[name](dir, DOCKER)), { hooks, settings: [] })
    assert.deepEqual(await asked(WRITES[name](dir, { ...DOCKER, programs: 'yes' as never })), { hooks, settings: [] })
    assert.equal(git('status', '--porcelain') + git('rev-parse', 'HEAD'), before)
    assert.deepEqual(ran(), [])

    await WRITES[name](dir, { ...DOCKER, programs: 'skip' })
    assert.deepEqual(ran(), [])

    if (name !== 'unstage') {
      assert.notEqual(git('status', '--porcelain') + git('rev-parse', 'HEAD') + git('rev-parse', '@{u}'), before)
    }

    if (PUSHES.includes(name)) {
      assert.equal(gitIn(origin, 'rev-parse', 'HEAD'), git('rev-parse', 'HEAD'))
    }

    const allowed = writableRepo(ALL_HOOKS)
    const local = writableRepo(ALL_HOOKS)

    await WRITES[name](allowed.dir, { ...DOCKER, programs: 'run' })
    await WRITES[name](local.dir, { backend: 'local' })
    assert.notDeepEqual(local.ran(), [])
    assert.deepEqual(allowed.ran(), local.ran())
  })

  test.each([
    ['stage', 'filter.probe.clean'],
    ['stage', 'filter.lfs.process'], // Git LFS set up in this repository only
    ['unstage', 'filter.probe.clean'],
    ['revert', 'filter.probe.smudge'],
    ['commit', 'gpg.program'],
    ['commit', 'hook.probe.command'],
    ['commitAndPush', 'remote.origin.receivepack'],
    ['push', 'credential.https://example.com.helper'],
    ['push', 'core.sshCommand'],
    ['push', 'lfs.customtransfer.probe.path'],
    ['createPr', 'remote.origin.receivepack']
  ])('%s cannot continue without the program %s names', async (name, key) => {
    const { dir, git, program, ran } = writableRepo()

    git('config', key, program)

    for (const programs of [undefined, 'skip'] as const) {
      assert.deepEqual(await asked(WRITES[name](dir, { ...DOCKER, programs })), { hooks: [], settings: [key.replace('sshCommand', 'sshcommand')] })
    }

    assert.deepEqual(ran(), [])
    assert.equal(fs.readFileSync(path.join(dir, 'tracked.txt'), 'utf8'), 'modified\n')
  })

  test('nothing found asks nothing, and every write works', async () => {
    for (const name of Object.keys(WRITES)) {
      const { dir, git, origin, ranFile } = writableRepo()

      // Neither runs: a sample, and a script git ignores because it is not executable.
      plantHooks(path.join(dir, '.git', 'hooks'), ['pre-commit.sample', 'pre-push'], ranFile)
      fs.chmodSync(path.join(dir, '.git', 'hooks', 'pre-push'), 0o644)
      git('config', 'push.recurseSubmodules', 'on-demand')
      assert.equal(await asked(WRITES[name](dir, DOCKER)), null, name)

      if (PUSHES.includes(name)) {
        assert.equal(gitIn(origin, 'rev-parse', 'HEAD'), git('rev-parse', 'HEAD'), name)
      }
    }
  })

  test.each(['plain', 'line\nbreak', 'return\r'])('a hooks directory named %j is found', async name => {
    const { dir, git, ran, ranFile } = writableRepo()

    plantHooks(path.join(dir, '.git', name), ALL_HOOKS, ranFile)
    git('config', 'core.hooksPath', `.git/${name}`)
    assert.deepEqual(await asked(WRITES.commit(dir, DOCKER)).then(found => found?.hooks.includes('pre-commit')), true)

    for (const write of Object.keys(WRITES)) {
      await WRITES[write](dir, { ...DOCKER, programs: 'skip' })
    }

    assert.deepEqual(ran(), [])
  })

  test.each(['sub', 'su\nb', 'sub\r'])('hook scripts of a nested repository named %j stay off without a question', async name => {
    for (const write of Object.keys(WRITES)) {
      for (const record of [true, false]) {
        const { dir, git, origin, ran, ranFile } = writableRepo()

        nestedRepo(dir, origin, name, ALL_HOOKS, ranFile, record)
        git('config', 'submodule.recurse', 'true')
        assert.equal(await asked(WRITES[write](dir, DOCKER)), null)
        assert.deepEqual(ran(), [], `${write} ${record}`)
      }
    }
  })

  test.each([true, false])("a nested repository's git settings count, also when owned by another user (recorded: %s)", async record => {
    const { dir, origin, program, ran, ranFile } = writableRepo()
    const nested = nestedRepo(dir, origin, 'sub', [], ranFile, record)
    const bin = path.join(dir, '.git', 'git')

    fs.writeFileSync(path.join(nested, '.git', 'info', 'attributes'), '*.txt filter=probe\n')
    gitIn(nested, 'config', 'filter.probe.clean', program)
    fs.writeFileSync(bin, `#!/bin/sh\nGIT_TEST_ASSUME_DIFFERENT_OWNER=1 exec git -c safe.directory='${dir}' "$@"\n`, { mode: 0o755 })

    for (const git of ['git', bin]) {
      assert.deepEqual(await asked(WRITES.commit(dir, DOCKER, git)), { hooks: [], settings: ['filter.probe.clean'] })
    }

    assert.deepEqual(ran(), [])
  })

  test('a push stops at a nested commit that is not on its remote instead of pushing it', async () => {
    const { dir, git, origin, ran, ranFile } = writableRepo()
    const nested = nestedRepo(dir, origin, 'sub', ALL_HOOKS, ranFile)

    gitIn(nested, 'commit', '-q', '--allow-empty', '-m', 'more')
    git('add', 'sub')
    git('commit', '-qm', 'bump')
    git('rm', '-q', '--cached', 'sub') // only older commits record it now
    git('config', 'push.recurseSubmodules', 'on-demand')
    await assert.rejects(WRITES.push(dir, DOCKER), /recurse-submodules/)
    assert.deepEqual(ran(), [])
  })

  test('a push address on this disk is refused until the user lets the repository run its programs', async () => {
    const { dir, git, origin, ranFile, ran } = writableRepo(['pre-push'])
    const remote = path.join(dir, '.git', 'remote.git')

    gitIn(dir, 'clone', '-q', '--bare', `file://${origin}`, remote)
    git('remote', 'set-url', 'origin', remote)
    plantHooks(path.join(remote, 'hooks'), ['pre-receive', 'update', 'post-receive'], ranFile)

    for (const name of ['push', 'commitAndPush']) {
      await assert.rejects(WRITES[name](dir, { ...DOCKER, programs: 'skip' }), /transport 'file' not allowed/)
    }

    await WRITES.createPr(dir, { ...DOCKER, programs: 'skip' })
    assert.deepEqual(ran(), [])
    await WRITES.push(dir, { ...DOCKER, programs: 'run' })
    assert.deepEqual(ran(), ['pre-push', 'pre-receive', 'update', 'post-receive'])
  })

  test('a partial clone counts its transport for every write', async () => {
    const { dir, git, program } = writableRepo()

    git('config', 'core.sshCommand', program)
    git('config', 'remote.origin.uploadpack', program)
    assert.equal(await asked(WRITES.stage(dir, DOCKER)), null)
    git('config', 'remote.origin.promisor', 'true')
    assert.deepEqual(await asked(WRITES.revert(dir, DOCKER)), {
      hooks: [],
      settings: ['core.sshcommand', 'remote.origin.uploadpack']
    })
    assert.equal(fs.readFileSync(path.join(dir, 'tracked.txt'), 'utf8'), 'modified\n')
  })

  test('a repository that cannot be checked is refused with the reason', async () => {
    const { dir, git, ran } = writableRepo(['pre-commit'])

    execFileSync('mkfifo', [path.join(dir, '.git', 'fifo')])
    git('config', 'includeIf.onbranch:other.path', 'fifo')
    await assert.rejects(WRITES.commit(dir, { ...DOCKER, programs: 'skip' }), /could not be checked/)
    assert.deepEqual(ran(), [])
  })

  test('the git gh starts gets the same switches, and none after "run" or on the local backend', async () => {
    const seen = okGh()
    const { dir } = writableRepo()
    const hooksPath = (env: Record<string, string>) => {
      const key = Object.keys(env).find(name => name.startsWith('GIT_CONFIG_KEY_') && env[name] === 'core.hooksPath')

      return key && env[key.replace('KEY', 'VALUE')]
    }

    await WRITES.createPr(dir, DOCKER)
    await WRITES.createPr(dir, { ...DOCKER, programs: 'run' })
    await WRITES.createPr(dir, { backend: 'local' })
    assert.deepEqual(seen.map(hooksPath), [os.devNull, undefined, undefined])
    assert.deepEqual(seen.map(env => env.GIT_ALLOW_PROTOCOL), ['https:http:ssh:git', process.env.GIT_ALLOW_PROTOCOL, process.env.GIT_ALLOW_PROTOCOL])
  })

  test('with a known local backend the repository runs its programs unasked', async () => {
    const { dir, git, program, ran } = writableRepo(['pre-commit'])

    git('config', 'filter.probe.clean', program)
    await WRITES.commit(dir, { backend: 'local' })
    assert.deepEqual(ran().sort(), ['pre-commit', 'program'])
  })

  test.each([undefined, {}, { backend: '' }, { backend: 'Local' }, { backend: 'elsewhere' }])(
    'with %j, not known to be local, every write asks',
    async options => {
      const { dir, git, program, ran } = writableRepo(['pre-commit'])

      git('config', 'filter.probe.clean', program)

      for (const write of Object.values(WRITES)) {
        await assert.rejects(write(dir, options), /review_programs/)
      }

      assert.deepEqual(ran(), [])
    }
  )
})
