import { execFileSync } from 'node:child_process'
import * as fs from 'node:fs'
import * as os from 'node:os'
import * as path from 'node:path'
import { pathToFileURL } from 'node:url'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { type CheckoutStrategyDeps, createCheckoutStrategy } from './checkout'
import { CheckoutPrefetch, PREFETCH_REF } from './checkout-prefetch'

let base: string
let clone: string
let installed: string
let target: string
let enabled: boolean

let env: NodeJS.ProcessEnv

// Lazy fetch off: a probe must not download what the code under test failed to.
const git = (cwd: string, ...args: string[]): string =>
  execFileSync('git', args, { cwd, encoding: 'utf8', env: { ...env, GIT_NO_LAZY_FETCH: '1' }, stdio: 'pipe' }).trim()

const missing = (): string[] =>
  git(clone, 'rev-list', '--objects', '--no-walk', '--missing=print', target)
    .split('\n')
    .filter(line => line.startsWith('?'))

const prefetcher = (): CheckoutPrefetch =>
  new CheckoutPrefetch({
    isEnabled: () => enabled,
    resolveGitBinary: async () => 'git',
    environment: async () => env,
    log: vi.fn()
  })

const offer = () => ({ supported: true, updateAvailable: true, targetSha: target })

/** An installer-shaped checkout (blobless clone) one release behind its origin. */
beforeEach(() => {
  enabled = true
  base = fs.mkdtempSync(path.join(os.tmpdir(), 'checkout-prefetch-'))
  // The developer's own git config (hooks, signing) stays out of the fixture.
  env = { ...process.env, GIT_CONFIG_GLOBAL: path.join(base, 'gitconfig'), GIT_CONFIG_NOSYSTEM: '1' }
  fs.writeFileSync(env.GIT_CONFIG_GLOBAL!, '')
  const origin = path.join(base, 'origin')
  clone = path.join(base, 'clone')
  fs.mkdirSync(origin)
  git(origin, 'init', '-q', '-b', 'main')

  for (const [key, value] of [
    ['user.email', 'test@example.invalid'],
    ['user.name', 'Test'],
    ['uploadpack.allowFilter', 'true'],
    ['uploadpack.allowAnySHA1InWant', 'true']
  ]) {
    git(origin, 'config', key!, value!)
  }

  for (const release of ['one', 'two']) {
    fs.writeFileSync(path.join(origin, 'app.txt'), `${release}\n`)
    fs.writeFileSync(path.join(origin, 'lib.txt'), `lib ${release}\n`)
    git(origin, 'add', '.')
    git(origin, 'commit', '-qm', release)

    if (release === 'one') {
      execFileSync('git', ['clone', '-q', '--filter=blob:none', pathToFileURL(origin).href, clone], { env })
    }
  }

  installed = git(clone, 'rev-parse', 'HEAD')
  target = git(origin, 'rev-parse', 'HEAD')
})

afterEach(() => fs.rmSync(base, { recursive: true, force: true, maxRetries: 5 }))

it('downloads everything the update will check out and leaves the installed tree alone', async () => {
  const before = [git(clone, 'for-each-ref', '--exclude=refs/hermes'), git(clone, 'status', '--porcelain')]
  const prefetch = prefetcher()

  prefetch.observe(clone, offer())
  await prefetch.waitForIdle()

  expect(missing()).toEqual([])
  expect(git(clone, 'rev-parse', PREFETCH_REF)).toBe(target)
  expect(git(clone, 'rev-parse', 'HEAD')).toBe(installed)
  expect([git(clone, 'for-each-ref', '--exclude=refs/hermes'), git(clone, 'status', '--porcelain')]).toEqual(before)
  expect(fs.existsSync(path.join(clone, '.git', 'FETCH_HEAD'))).toBe(false)

  // The point of it: with the remote gone, the move to the new release still works.
  git(clone, 'remote', 'set-url', 'origin', pathToFileURL(path.join(base, 'gone')).href)
  git(clone, 'checkout', '-q', '--detach', target)
  expect(fs.readFileSync(path.join(clone, 'app.txt'), 'utf8').trim()).toBe('two')
})

it('downloads nothing when background updates are turned off or no update is offered', async () => {
  const prefetch = prefetcher()

  prefetch.observe(clone, { ...offer(), updateAvailable: false })
  enabled = false
  prefetch.observe(clone, offer())
  await prefetch.waitForIdle()

  expect(() => git(clone, 'rev-parse', '--verify', '-q', PREFETCH_REF)).toThrow()
})

it('starts from a check, and an update stops it before touching the checkout', async () => {
  const order: string[] = []

  const deps = {
    hermesHome: base,
    isWindows: process.platform === 'win32',
    defaultUpdateBranch: 'main',
    resolveUpdateRoot: () => clone,
    readSourceUpdate: async () => {
      order.push('check')

      return { ...offer(), error: order.length > 1 ? 'check-failed' : undefined }
    },
    prefetch: {
      observe: () => void order.push('observe'),
      cancel: async () => void order.push('cancel'),
      resume: () => void order.push('resume')
    }
  } as unknown as CheckoutStrategyDeps

  const strategy = createCheckoutStrategy(deps)
  await strategy.check()
  expect(order).toEqual(['check', 'observe'])

  order.length = 0
  order.push('apply')
  expect((await strategy.apply()).ok).toBe(false)
  expect(order).toEqual(['apply', 'cancel', 'check', 'observe', 'resume'])
})

it('downloads nothing between an update starting and that update giving up', async () => {
  const prefetch = prefetcher()

  await prefetch.cancel()
  prefetch.observe(clone, offer())
  await prefetch.waitForIdle()
  expect(missing()).not.toEqual([])

  prefetch.resume()
  prefetch.observe(clone, offer())
  await prefetch.waitForIdle()
  expect(missing()).toEqual([])
})
