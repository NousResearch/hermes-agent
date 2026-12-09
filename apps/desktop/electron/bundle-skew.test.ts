import { execFileSync } from 'node:child_process'
import { mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { dirname, join } from 'node:path'

import { afterAll, describe, expect, it } from 'vitest'

import { createBundleSkewChecker, detectBundleSkew, isFallbackCommit, type RunGit, RUNTIME_PATHS } from './bundle-skew'

const REPO = '/repo'
const STAMP = { commit: 'a'.repeat(40), source: 'ci' }

function gitReturning(stdout: string, code = 0): RunGit {
  return async () => ({ code, stderr: '', stdout })
}

/**
 * A git fake that answers per subcommand, so a test can say "ancestry fails,
 * but the count would have claimed skew" — which is the shape of #92233.
 */
function gitAnswering(answers: Record<string, { code?: number; stderr?: string; stdout?: string }>): {
  calls: string[][]
  git: RunGit
} {
  const calls: string[][] = []

  const git: RunGit = async args => {
    calls.push(args)

    const answer = answers[args[0]] ?? {}

    return {
      code: answer.code ?? 0,
      stderr: answer.stderr ?? '',
      stdout: answer.stdout ?? ''
    }
  }

  return { calls, git }
}

/** Every subcommand succeeds; rev-list reports `count`. */
function gitCounting(count: string): RunGit {
  return gitAnswering({ 'merge-base': { code: 0 }, 'rev-list': { stdout: count } }).git
}

it('coalesces polls, backs off failures, and skips checks while an update owns the checkout', async () => {
  let updating = false
  let now = 0
  let finish: (value: { code: number; stderr: string; stdout: string }) => void
  const calls: string[][] = []

  const git: RunGit = (args, options) => {
    calls.push(args)
    expect(options.timeoutMs).toBeGreaterThan(0)
    expect(options.timeoutMs).toBeLessThanOrEqual(5000)
    expect(options.env?.GIT_NO_LAZY_FETCH).toBe('1')

    return new Promise(resolve => {
      finish = resolve
    })
  }

  const check = createBundleSkewChecker(STAMP, git, { isUpdating: () => updating, now: () => now })
  const quiet = { desktopCommitsBehind: null, outOfSync: false }

  const polls = Array.from({ length: 40 }, () => check(REPO))
  expect(calls).toHaveLength(1)
  finish!({ code: 128, stderr: 'missing tree', stdout: '' })
  expect(await Promise.all(polls)).toEqual(polls.map(() => quiet))
  await check(REPO)
  expect(calls).toHaveLength(1)

  now += 60_000
  const retry = check(REPO)
  expect(calls).toHaveLength(2)
  finish!({ code: 128, stderr: '', stdout: '' })
  await retry

  updating = true
  expect(await check(REPO)).toEqual(quiet)
  expect(calls).toHaveLength(2)
  updating = false
  const refreshed = check(REPO)
  expect(calls).toHaveLength(3) // update invalidates the cached failure
  finish!({ code: 128, stderr: '', stdout: '' })
  await refreshed

  const other = check('/another-checkout')
  expect(calls).toHaveLength(4)
  finish!({ code: 128, stderr: '', stdout: '' })
  await other
})

// Review K132345 P3: main defers the warning on a LIVE marker only (an async
// owner-liveness judgement), so a dead marker Desktop never deletes cannot
// suppress it forever.
it('an asynchronous isUpdating defers only while it answers true', async () => {
  let updating = true
  const check = createBundleSkewChecker(STAMP, gitCounting('2\n'), { isUpdating: async () => updating })

  expect(await check(REPO)).toEqual({ desktopCommitsBehind: null, outOfSync: false })
  updating = false
  expect(await check(REPO)).toEqual({ desktopCommitsBehind: 2, outOfSync: true })
})

describe('isFallbackCommit', () => {
  it('matches the all-zero placeholder at any stamp length', () => {
    expect(isFallbackCommit('0'.repeat(40))).toBe(true)
    expect(isFallbackCommit('0'.repeat(7))).toBe(true)
    expect(isFallbackCommit('a'.repeat(40))).toBe(false)
  })
})

describe('detectBundleSkew', () => {
  it('reports stale when desktop commits landed after the stamp', async () => {
    const result = await detectBundleSkew(STAMP, gitCounting('3\n'), REPO)

    expect(result).toEqual({ desktopCommitsBehind: 3, outOfSync: true })
  })

  it('is quiet when no desktop commits follow the stamp', async () => {
    const result = await detectBundleSkew(STAMP, gitCounting('0\n'), REPO)

    expect(result).toEqual({ desktopCommitsBehind: 0, outOfSync: false })
  })

  it('is quiet without a stamp (dev runs)', async () => {
    expect(await detectBundleSkew(null, gitReturning('9'), REPO)).toEqual({
      desktopCommitsBehind: null,
      outOfSync: false
    })
  })

  it('is quiet on a fallback stamp (non-git build)', async () => {
    const fallback = { commit: '0'.repeat(40), source: 'fallback' }

    expect(await detectBundleSkew(fallback, gitReturning('9'), REPO)).toEqual({
      desktopCommitsBehind: null,
      outOfSync: false
    })
  })

  it('is quiet when git fails (unknown commit, shallow clone, no git)', async () => {
    expect(await detectBundleSkew(STAMP, gitReturning('', 128), REPO)).toEqual({
      desktopCommitsBehind: null,
      outOfSync: false
    })
  })

  it('is quiet when git throws', async () => {
    const git: RunGit = async () => {
      throw new Error('spawn ENOENT')
    }

    expect(await detectBundleSkew(STAMP, git, REPO)).toEqual({
      desktopCommitsBehind: null,
      outOfSync: false
    })
  })

  it('is quiet on unparsable rev-list output', async () => {
    expect(await detectBundleSkew(STAMP, gitCounting('fatal: bad object'), REPO)).toEqual({
      desktopCommitsBehind: null,
      outOfSync: false
    })
  })

  // #92233: a ZIP-fallback update rewrites the tree into a synthetic root, so
  // the stamp commit still RESOLVES but is unreachable from HEAD. `A..HEAD`
  // then counts HEAD's own history instead of measuring skew, and reports a
  // permanent 1 even though apps/desktop is byte-identical. The user gets an
  // "App build out of date" warning that cannot go off, so no remedy clears it.
  it('is quiet when the stamp is not an ancestor of HEAD', async () => {
    const { git } = gitAnswering({
      'merge-base': { code: 1 },
      'rev-list': { stdout: '1\n' }
    })

    expect(await detectBundleSkew(STAMP, git, REPO)).toEqual({
      desktopCommitsBehind: null,
      outOfSync: false
    })
  })

  it('is quiet when git cannot answer the ancestry question at all', async () => {
    const { git } = gitAnswering({
      'merge-base': { code: 128 },
      'rev-list': { stdout: '4\n' }
    })

    expect(await detectBundleSkew(STAMP, git, REPO)).toEqual({
      desktopCommitsBehind: null,
      outOfSync: false
    })
  })

  // Shallow clones, measured against git 2.55 rather than assumed. A stamp
  // commit from BEFORE the graft boundary is not an object the clone has, so
  // `--is-ancestor` exits 128 with "Not a valid object name" — the same
  // unknowable bucket as any other missing commit, not a shallow-specific
  // failure. A stamp INSIDE the shallow graph is answered normally, so
  // `--fetch-depth`-limited CI checkouts do not lose skew detection wholesale;
  // only builds stamped deeper than the checkout goes do.
  it('is quiet on a shallow clone whose stamp predates the graft boundary', async () => {
    const { calls, git } = gitAnswering({
      'merge-base': {
        code: 128,
        stderr: `fatal: Not a valid object name ${STAMP.commit}`
      },
      'rev-list': { stdout: '7\n' }
    })

    expect(await detectBundleSkew(STAMP, git, REPO)).toEqual({
      desktopCommitsBehind: null,
      outOfSync: false
    })
    expect(calls).toHaveLength(1)
  })

  it('still detects skew on a shallow clone when the stamp is in the graph', async () => {
    const { git } = gitAnswering({
      'merge-base': { code: 0 },
      'rev-list': { stdout: '2\n' }
    })

    expect(await detectBundleSkew(STAMP, git, REPO)).toEqual({
      desktopCommitsBehind: 2,
      outOfSync: true
    })
  })

  // #166398: a bundled/light/externally-updated app runs its own packaged
  // payload (or no local runtime), never the coexisting git checkout at
  // ~/.hermes/hermes-agent. Comparing its stamp against that checkout produces
  // a false "App build out of date" banner that reinstalling cannot clear.
  it.each([
    [
      'bundled DMG / AppImage (electron-updater)',
      { ...STAMP, payload: 'bundled' as const, updateMechanism: 'electron-updater' as const }
    ],
    [
      'bundled MSIX (app-installer)',
      { ...STAMP, payload: 'bundled' as const, updateMechanism: 'app-installer' as const }
    ],
    [
      'bundled Store build (microsoft-store)',
      { ...STAMP, payload: 'bundled' as const, updateMechanism: 'microsoft-store' as const }
    ],
    ['bundled external build', { ...STAMP, payload: 'bundled' as const, updateMechanism: 'external' as const }],
    ['bundled payload without updateMechanism', { ...STAMP, payload: 'bundled' as const }],
    ['light remote-only build', { ...STAMP, payload: 'light' as const, updateMechanism: 'electron-updater' as const }],
    [
      'externally managed bootstrap build',
      { ...STAMP, payload: 'bootstrap' as const, updateMechanism: 'external' as const }
    ]
  ])('is quiet without invoking git for %s', async (_label, stamp) => {
    const { calls, git } = gitAnswering({
      'merge-base': { code: 0 },
      'rev-list': { stdout: '4\n' }
    })

    expect(await detectBundleSkew(stamp, git, REPO)).toEqual({
      desktopCommitsBehind: null,
      outOfSync: false
    })
    expect(calls).toHaveLength(0)
  })

  it('still detects skew for a self-managed bootstrap checkout stamp', async () => {
    const stamp = { ...STAMP, payload: 'bootstrap' as const, updateMechanism: 'self' as const }

    expect(await detectBundleSkew(stamp, gitCounting('3\n'), REPO)).toEqual({
      desktopCommitsBehind: 3,
      outOfSync: true
    })
  })
})

it('createBundleSkewChecker skips git and update-marker probes for bundled builds', async () => {
  let updateChecks = 0
  const { calls, git } = gitAnswering({
    'merge-base': { code: 0 },
    'rev-list': { stdout: '4\n' }
  })
  const check = createBundleSkewChecker({ ...STAMP, payload: 'bundled', updateMechanism: 'electron-updater' }, git, {
    isUpdating: () => {
      updateChecks += 1
      return false
    }
  })

  expect(await check(REPO)).toEqual({ desktopCommitsBehind: null, outOfSync: false })
  expect(calls).toHaveLength(0)
  expect(updateChecks).toBe(0)
})

// Real-git integration: proves the pathspec discriminates docs/e2e-only
// commits from runtime commits, and that a disconnected stamp goes quiet, in
// an actual repository rather than against a hand-written fake.
const scratchRepos: string[] = []

afterAll(() => {
  for (const dir of scratchRepos) {
    rmSync(dir, { force: true, recursive: true })
  }
})

function scratchGit(repoRoot: string) {
  return (...args: string[]) =>
    execFileSync('git', ['-c', 'user.email=skew@test', '-c', 'user.name=skew', ...args], {
      cwd: repoRoot,
      stdio: ['ignore', 'pipe', 'pipe']
    })
      .toString()
      .trim()
}

function makeScratchRepo(): { base: string; repoRoot: string } {
  const repoRoot = mkdtempSync(join(tmpdir(), 'bundle-skew-'))
  scratchRepos.push(repoRoot)

  const git = scratchGit(repoRoot)

  git('init', '-q', '-b', 'main')
  git('commit', '-q', '--allow-empty', '-m', 'base')

  return { base: git('rev-parse', 'HEAD'), repoRoot }
}

function writeFiles(repoRoot: string, files: string[]) {
  for (const file of files) {
    const target = join(repoRoot, file)

    mkdirSync(dirname(target), { recursive: true })
    writeFileSync(target, '')
  }
}

function realGitRun(root: string): RunGit {
  return async (args, options) => {
    try {
      const stdout = execFileSync('git', args, {
        cwd: options.cwd || root,
        env: { ...process.env, ...options.env },
        stdio: ['ignore', 'pipe', 'pipe']
      }).toString()

      return { code: 0, stderr: '', stdout }
    } catch (error) {
      const e = error as { status?: number; stderr?: Buffer; stdout?: Buffer }

      return {
        code: e.status ?? 1,
        stderr: e.stderr?.toString() ?? '',
        stdout: e.stdout?.toString() ?? ''
      }
    }
  }
}

describe('detectBundleSkew against a real git repo', () => {
  it('is quiet when only docs and e2e specs changed under apps/desktop', async () => {
    const { base, repoRoot } = makeScratchRepo()
    const git = scratchGit(repoRoot)

    writeFiles(repoRoot, ['apps/desktop/AGENTS.md', 'apps/desktop/e2e/boot.spec.ts'])
    git('add', '.')
    git('commit', '-q', '-m', 'docs and e2e only')

    const result = await detectBundleSkew({ commit: base, source: 'local' }, realGitRun(repoRoot), repoRoot)

    expect(result).toEqual({ desktopCommitsBehind: 0, outOfSync: false })
  })

  it('warns when a renderer file changed under apps/desktop', async () => {
    const { base, repoRoot } = makeScratchRepo()
    const git = scratchGit(repoRoot)

    writeFiles(repoRoot, ['apps/desktop/src/app/new-feature.tsx', 'apps/desktop/README.md'])
    git('add', '.')
    git('commit', '-q', '-m', 'renderer change')

    const result = await detectBundleSkew({ commit: base, source: 'local' }, realGitRun(repoRoot), repoRoot)

    expect(result).toEqual({ desktopCommitsBehind: 1, outOfSync: true })
  })

  // apps/shared/src is compiled into both bundles, so a fix confined to it (a shared gateway client, the
  // JSON-RPC layer) leaves the installed app just as stale as a renderer change does.
  it.each([
    ['apps/shared/src/json-rpc-gateway.ts', { desktopCommitsBehind: 1, outOfSync: true }],
    ['apps/shared/README.md', { desktopCommitsBehind: 0, outOfSync: false }]
  ])('counts a commit that only touched %s as it reaches the bundle', async (file, expected) => {
    const { base, repoRoot } = makeScratchRepo()
    const git = scratchGit(repoRoot)

    writeFiles(repoRoot, [file])
    git('add', '.')
    git('commit', '-q', '-m', 'shared-only change')

    const result = await detectBundleSkew({ commit: base, source: 'local' }, realGitRun(repoRoot), repoRoot)

    expect(result).toEqual(expected)
  })

  // A change and its revert in one update range: `hermes update` reuses the packaged app because
  // its inputs are byte-identical, so a commit count alone would warn until some later desktop
  // change happened to rebuild it.
  it('is quiet when runtime commits since the stamp net to no change', async () => {
    const { repoRoot } = makeScratchRepo()
    const git = scratchGit(repoRoot)

    writeFiles(repoRoot, ['apps/desktop/src/app/shell.tsx'])
    git('add', '.')
    git('commit', '-q', '-m', 'built')
    const stamp = git('rev-parse', 'HEAD')
    writeFileSync(join(repoRoot, 'apps/desktop/src/app/shell.tsx'), 'export const broken = true\n')
    git('commit', '-q', '-am', 'renderer change')
    git('revert', '--no-edit', 'HEAD')

    const runGit = realGitRun(repoRoot)

    expect(await detectBundleSkew({ commit: stamp, source: 'local' }, runGit, repoRoot)).toEqual({
      desktopCommitsBehind: 2,
      outOfSync: false
    })

    writeFiles(repoRoot, ['apps/desktop/src/app/new-feature.tsx'])
    git('add', '.')
    git('commit', '-q', '-m', 'real renderer change')

    expect(await detectBundleSkew({ commit: stamp, source: 'local' }, runGit, repoRoot)).toEqual({
      desktopCommitsBehind: 3,
      outOfSync: true
    })
  })

  // The #92233 install, reproduced: the update rewrote the tree onto a fresh
  // orphan root, so the stamp resolves but is unreachable. Real git answers
  // `rev-list` with a positive count here — ancestry is the only thing that
  // keeps the banner off.
  it('is quiet when the stamp sits on a disconnected root', async () => {
    const { base, repoRoot } = makeScratchRepo()
    const git = scratchGit(repoRoot)

    git('checkout', '-q', '--orphan', 'rewritten')
    writeFiles(repoRoot, ['apps/desktop/src/app/shell.tsx'])
    git('add', '.')
    git('commit', '-q', '-m', 'synthetic root after a ZIP-fallback update')

    const runGit = realGitRun(repoRoot)

    // Precondition: the raw count this function used to trust is nonzero.
    const raw = await runGit(['rev-list', '--count', `${base}..HEAD`, '--', ...RUNTIME_PATHS], { cwd: repoRoot })

    expect(Number.parseInt(raw.stdout.trim(), 10)).toBeGreaterThan(0)

    const result = await detectBundleSkew({ commit: base, source: 'local' }, runGit, repoRoot)

    expect(result).toEqual({ desktopCommitsBehind: null, outOfSync: false })
  })

  it('never lazy-fetches from origin in a treeless partial clone', async () => {
    const { base, repoRoot: origin } = makeScratchRepo()
    const originGit = scratchGit(origin)

    writeFiles(origin, ['apps/desktop/src/app/shell.tsx'])
    originGit('add', '.')
    originGit('commit', '-q', '-m', 'renderer change')
    originGit('config', 'uploadpack.allowFilter', 'true')

    const clone = mkdtempSync(join(tmpdir(), 'bundle-skew-clone-'))
    scratchRepos.push(clone)
    execFileSync('git', ['clone', '-q', '--no-checkout', '--filter=tree:0', `file://${origin}`, clone], {
      stdio: ['ignore', 'pipe', 'pipe']
    })
    const packs = () => readdirSync(join(clone, '.git/objects/pack')).sort()
    const before = packs()

    const result = await detectBundleSkew({ commit: base, source: 'local' }, realGitRun(clone), clone)

    expect(packs()).toEqual(before)
    expect(result).toEqual({ desktopCommitsBehind: null, outOfSync: false })
  })

  // An updated treeless install: the stamp and HEAD were both checked out, the
  // commits between them never were, so their trees are missing and the walk
  // fails. The endpoint diff still answers, offline.
  it.each([
    ['apps/desktop/src/app/new-feature.tsx', { desktopCommitsBehind: null, outOfSync: true }],
    ['apps/desktop/README.md', { desktopCommitsBehind: null, outOfSync: false }]
  ])('answers from the endpoints on a treeless clone when %s changed', async (file, expected) => {
    const { repoRoot: origin } = makeScratchRepo()
    const originGit = scratchGit(origin)

    writeFiles(origin, ['apps/desktop/src/app/shell.tsx'])
    originGit('add', '.')
    originGit('commit', '-q', '-m', 'stamp')
    const stamp = originGit('rev-parse', 'HEAD')
    writeFiles(origin, ['apps/desktop/src/app/between.tsx'])
    originGit('add', '.')
    originGit('commit', '-q', '-m', 'between')
    originGit('rm', '-q', 'apps/desktop/src/app/between.tsx')
    writeFiles(origin, [file])
    originGit('add', '.')
    originGit('commit', '-q', '-m', 'head')
    originGit('config', 'uploadpack.allowFilter', 'true')

    const clone = mkdtempSync(join(tmpdir(), 'bundle-skew-clone-'))
    scratchRepos.push(clone)
    execFileSync('git', ['clone', '-q', '--filter=tree:0', `file://${origin}`, clone], {
      stdio: ['ignore', 'pipe', 'pipe']
    })
    scratchGit(clone)('checkout', '-q', stamp)
    scratchGit(clone)('checkout', '-q', 'main')
    const packs = () => readdirSync(join(clone, '.git/objects/pack')).sort()
    const before = packs()

    const result = await detectBundleSkew({ commit: stamp, source: 'local' }, realGitRun(clone), clone)

    expect(packs()).toEqual(before)
    expect(result).toEqual(expected)
  })

  // #166398 against a real git checkout: a source checkout ahead of the v1.0.0
  // stamp triggers skew for a self-managed bootstrap build, while a bundled
  // build stamped at the exact same commit stays quiet.
  it('stays quiet for a bundled stamp even when a coexisting git checkout is ahead', async () => {
    const { base, repoRoot } = makeScratchRepo()
    const git = scratchGit(repoRoot)

    writeFiles(repoRoot, ['apps/desktop/src/app/post-release.tsx'])
    git('add', '.')
    git('commit', '-q', '-m', 'post-release desktop commit')

    const runGit = realGitRun(repoRoot)

    expect(
      await detectBundleSkew(
        { commit: base, source: 'ci', payload: 'bootstrap', updateMechanism: 'self' },
        runGit,
        repoRoot
      )
    ).toEqual({ desktopCommitsBehind: 1, outOfSync: true })

    expect(
      await detectBundleSkew(
        { commit: base, source: 'ci', payload: 'bundled', updateMechanism: 'electron-updater' },
        runGit,
        repoRoot
      )
    ).toEqual({ desktopCommitsBehind: null, outOfSync: false })
  })
})
