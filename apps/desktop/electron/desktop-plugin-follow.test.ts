import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { pathToFileURL } from 'node:url'

import { afterEach, describe, expect, it } from 'vitest'

import { followRemoteHalf } from './desktop-plugin-follow'
import { installDesktopPluginFromGit } from './desktop-plugin-install'
import {
  adoptDesktopHalf,
  type DesktopHalfMarker,
  PACKAGE_MARKER,
  reconcileDesktopHalvesReport
} from './desktop-plugins-root'

const roots: string[] = []
const AGENT = JSON.stringify(['spark', 'default'])

afterEach(() => {
  for (const root of roots.splice(0)) {
    fs.rmSync(root, { recursive: true, force: true })
  }
})

function mkdtemp(): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-follow-'))
  roots.push(dir)

  return dir
}

const git = (cwd: string, ...args: string[]) => execFileSync('git', args, { cwd, stdio: 'pipe' }).toString().trim()

/** Commit version `n` of the plugin `board` in `folder` of the repository, and return the commit. */
function release(repo: string, n: number, folder = '.'): string {
  const root = path.join(repo, folder)
  fs.mkdirSync(path.join(root, 'desktop'), { recursive: true })
  fs.writeFileSync(path.join(root, 'desktop', 'plugin.js'), `page ${n}\n`)
  fs.writeFileSync(path.join(root, 'plugin.yaml'), `name: board\nversion: ${n}.0.0\n`)
  fs.writeFileSync(path.join(root, '__init__.py'), 'def register(ctx): pass\n')
  git(repo, 'add', '.')
  git(repo, '-c', 'user.email=fixture@example.com', '-c', 'user.name=Fixture', 'commit', '-qm', `v${n}`)

  return git(repo, 'rev-parse', 'HEAD')
}

/** An app that installed version 1 of the page from Git, and a repository that has moved to version 2. */
async function installed(folder = '.', follower?: string, appRoot = mkdtemp()) {
  const repo = mkdtemp()
  git(repo, 'init', '-q')
  const first = release(repo, 1, folder)
  const source = pathToFileURL(repo).href + (folder === '.' ? '' : `#${folder}`)
  expect(await installDesktopPluginFromGit('git', source, appRoot, { sha: first, follower })).toMatchObject({
    ok: true
  })
  const target = path.join(appRoot, 'board')

  return {
    appRoot,
    first,
    follow: (over: Partial<Parameters<typeof followRemoteHalf>[2]>) =>
      followRemoteHalf('git', appRoot, { package: 'board', source, sha: first, follower: AGENT, ...over }),
    marker: () => JSON.parse(fs.readFileSync(path.join(target, PACKAGE_MARKER), 'utf8')) as DesktopHalfMarker,
    page: () => fs.readFileSync(path.join(target, 'plugin.js'), 'utf8').trim(),
    repo,
    second: release(repo, 2, folder),
    target
  }
}

describe('followRemoteHalf', () => {
  it.each(['.', 'plugins/board'])('moves the page to the commit the agent has, and back (%s)', async folder => {
    const app = await installed(folder)

    expect(await app.follow({ sha: app.second })).toEqual({ status: 'updated' })
    expect(app.page()).toBe('page 2')
    expect(app.marker()).toMatchObject({ follows: AGENT, sha: app.second, version: '2.0.0' })
    expect(await app.follow({ sha: app.second })).toEqual({ status: 'current' })
    expect(await app.follow({ sha: app.first })).toEqual({ status: 'updated' })
    expect(app.page()).toBe('page 1')
  }, 60_000)

  it('brings along a page installed before commits were recorded', async () => {
    const app = await installed()
    const { sha: _sha, version: _version, ...old } = app.marker()
    fs.writeFileSync(path.join(app.target, PACKAGE_MARKER), JSON.stringify(old))

    expect(await app.follow({ sha: app.second })).toEqual({ status: 'updated' })
    expect(app.page()).toBe('page 2')
  }, 60_000)

  it('follows one agent: another one on a different version changes nothing', async () => {
    const app = await installed()
    expect(await app.follow({})).toEqual({ status: 'current' })

    expect(await app.follow({ sha: app.second, follower: JSON.stringify(['spark', 'work']) })).toEqual({
      status: 'skipped'
    })
    expect(app.page()).toBe('page 1')
  }, 60_000)

  it('leaves every page alone that it did not install from this repository', async () => {
    const app = await installed()
    const other = mkdtemp()
    git(other, 'init', '-q')
    const foreign = release(other, 9)
    expect(await app.follow({ source: pathToFileURL(other).href, sha: foreign })).toEqual({ status: 'skipped' })

    const from = app.marker()

    for (const marker of [
      { ...from, source: path.join(mkdtemp(), 'plugins', 'board', 'desktop') },
      { ...from, linked: true },
      { ...from, repo: undefined }
    ]) {
      fs.writeFileSync(path.join(app.target, PACKAGE_MARKER), JSON.stringify(marker))
      expect(await app.follow({ sha: app.second })).toEqual({ status: 'skipped' })
    }

    fs.rmSync(path.join(app.target, PACKAGE_MARKER))
    expect(await app.follow({ sha: app.second })).toEqual({ status: 'skipped' })
    fs.rmSync(app.target, { recursive: true })
    expect(await app.follow({ sha: app.second })).toEqual({ status: 'skipped' })
    expect(fs.existsSync(app.target)).toBe(false)
  }, 60_000)

  it('keeps the page and gives the plain reason when the repository cannot be reached', async () => {
    const app = await installed()
    fs.renameSync(app.repo, `${app.repo}-away`)
    roots.push(`${app.repo}-away`)
    const { error, status } = await app.follow({ sha: app.second })

    expect(status).toBe('failed')
    expect(error).not.toContain('\n')
    expect(error).not.toContain('Cloning into')
    expect(app.page()).toBe('page 1')
  }, 60_000)

  it('keeps the page when the commit is on no branch of the repository', async () => {
    const app = await installed()
    // As a commit from somebody's fork: the host can serve it, but no branch or tag holds it.
    git(app.repo, 'config', 'uploadpack.allowAnySHA1InWant', 'true')
    git(app.repo, 'config', 'uploadpack.allowFilter', 'true')
    git(app.repo, 'checkout', '-q', '--detach')
    const stray = release(app.repo, 3)
    git(app.repo, 'checkout', '-q', '-')

    expect(await app.follow({ sha: stray })).toMatchObject({ status: 'failed', error: expect.stringContaining('branch') })
    expect(app.page()).toBe('page 1')
    expect(app.marker().sha).toBe(app.first)
  }, 60_000)
})

describe('a page that follows an agent on another machine, beside a same-named package on this computer', () => {
  /** This computer's own `board`, another build than the repository's, and the app's folder next to it. */
  function localBoard() {
    const home = mkdtemp()
    const pkg = path.join(home, 'plugins', 'board')
    fs.mkdirSync(path.join(pkg, 'desktop'), { recursive: true })
    fs.writeFileSync(path.join(pkg, 'desktop', 'plugin.js'), 'local page\n')
    fs.writeFileSync(path.join(pkg, 'plugin.yaml'), 'name: board\nversion: 0.9.0\n')

    return { appRoot: path.join(home, 'desktop-plugins'), home }
  }

  it('is still the reviewed page after a scan, from the moment it is installed for that agent', async () => {
    const { appRoot, home } = localBoard()
    const app = await installed('.', AGENT, appRoot)

    expect(app.marker()).toMatchObject({ follows: AGENT, sha: app.first })
    expect(await reconcileDesktopHalvesReport(home, appRoot)).toEqual({ published: [], refused: [] })
    expect(app.page()).toBe('page 1')
    // It still moves with its agent, and with nobody else.
    expect(await app.follow({ sha: app.second, follower: JSON.stringify(['spark', 'work']) })).toEqual({
      status: 'skipped'
    })
    expect(await app.follow({ sha: app.second })).toEqual({ status: 'updated' })
    expect(await reconcileDesktopHalvesReport(home, appRoot)).toEqual({ published: [], refused: [] })
    expect(app.page()).toBe('page 2')
  }, 60_000)

  it('is kept once it follows, however it came to', async () => {
    const { appRoot, home } = localBoard()
    const app = await installed('.', undefined, appRoot)
    expect(await app.follow({})).toEqual({ status: 'current' })

    expect((await reconcileDesktopHalvesReport(home, appRoot)).published).toEqual([])
    expect(app.page()).toBe('page 1')
    expect(app.marker()).toMatchObject({ follows: AGENT, sha: app.first })
  }, 60_000)

  it('gives way to "Use vX in the app", and later scans keep that pick', async () => {
    const { appRoot, home } = localBoard()
    const app = await installed('.', AGENT, appRoot)

    expect((await adoptDesktopHalf(home, appRoot, 'default', 'board')).published).toEqual([app.target])
    expect(app.page()).toBe('local page')
    expect(app.marker()).toMatchObject({ version: '0.9.0' })
    expect(app.marker().follows).toBeUndefined()
    expect((await reconcileDesktopHalvesReport(home, appRoot)).published).toEqual([])
    expect(app.page()).toBe('local page')
    expect(await app.follow({ sha: app.second })).toEqual({ status: 'skipped' })
  }, 60_000)

  it('installed alone, for no agent, is replaced by the package as before', async () => {
    const { appRoot, home } = localBoard()
    const app = await installed('.', undefined, appRoot)

    expect(app.marker().follows).toBeUndefined()
    expect((await reconcileDesktopHalvesReport(home, appRoot)).published).toEqual([app.target])
    expect(app.page()).toBe('local page')
  }, 60_000)
})
