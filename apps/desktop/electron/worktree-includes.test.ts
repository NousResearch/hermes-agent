import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { test } from 'vitest'

import { addWorktree, previewWorktreeIncludes } from './git-worktree-ops'
import {
  INCLUDE_WALK_LIMIT,
  includeIsSensitive,
  planWorktreeIncludes,
  type WorktreeIncludeItem
} from './worktree-includes'

const git = (cwd: string, ...args: string[]) =>
  execFileSync('git', ['-c', 'user.email=t@t', '-c', 'user.name=t', ...args], {
    cwd,
    encoding: 'utf8'
  })

const casesPath = path.resolve(__dirname, '../../../tests/fixtures/worktree_include_cases.json')

test('sensitive names match the CLI planner fixture', () => {
  const cases = JSON.parse(fs.readFileSync(casesPath, 'utf8'))

  assert.deepEqual(
    cases.sensitive.filter((c: string) => !includeIsSensitive(c)),
    []
  )
  assert.deepEqual(
    cases.not_sensitive.filter((c: string) => includeIsSensitive(c)),
    []
  )
})

test('addWorktree places allowed inputs once and never traversal, escapes, tracked files or unapproved secrets', async () => {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'wt-includes-')))
  const repo = path.join(base, 'repo')
  fs.mkdirSync(repo)
  git(repo, 'init', '-q', '-b', 'main')
  fs.writeFileSync(path.join(repo, 'settings.json'), '{"tracked": true}\n')
  fs.writeFileSync(path.join(repo, '.gitignore'), 'local.cfg\n.env\ncache/\nleak.txt\n')
  git(repo, 'add', '.')
  git(repo, 'commit', '-q', '-m', 'init')
  fs.writeFileSync(path.join(repo, 'settings.json'), '{"local edit": true}\n')
  fs.writeFileSync(path.join(repo, 'local.cfg'), 'x=1\n')
  fs.writeFileSync(path.join(repo, '.env'), 'TOKEN=synthetic\n')
  fs.mkdirSync(path.join(repo, 'cache'))
  fs.writeFileSync(path.join(repo, 'cache', 'blob'), 'b')
  fs.writeFileSync(path.join(base, 'outside.txt'), 'outside')
  fs.symlinkSync(path.join(base, 'outside.txt'), path.join(repo, 'leak.txt'))
  fs.writeFileSync(
    path.join(repo, '.worktreeinclude'),
    'local.cfg\nlocal.cfg\n.env\ncache\nsettings.json\n../outside.txt\nleak.txt\nfixtures/required.db\n?fixtures/optional.db\n'
  )

  const first = await addWorktree(repo, { name: 'a' }, 'git', 0)
  const wt = first.path
  const byPath = Object.fromEntries(first.includes.map(i => [`${i.path}:${i.action}`, i.reason]))

  assert.equal(fs.readFileSync(path.join(wt, 'local.cfg'), 'utf8'), 'x=1\n')
  assert.equal(byPath['local.cfg:copy'], '')
  assert.equal(byPath['local.cfg:skip'], 'duplicate') // listed twice, placed once
  assert.ok(fs.lstatSync(path.join(wt, 'cache')).isSymbolicLink())
  assert.equal(fs.readFileSync(path.join(wt, 'settings.json'), 'utf8'), '{"tracked": true}\n')
  assert.equal(byPath['settings.json:skip'], 'exists')
  assert.equal(byPath['../outside.txt:skip'], 'outside-repo')
  assert.equal(byPath['leak.txt:skip'], 'outside-repo')
  assert.ok(!fs.existsSync(path.join(wt, 'leak.txt')))
  assert.equal(byPath['.env:review'], 'needs-approval')
  assert.ok(!fs.existsSync(path.join(wt, '.env')))
  assert.equal(byPath['fixtures/required.db:missing'], 'absent-in-main-checkout')
  assert.equal(byPath['fixtures/optional.db:skip'], 'optional-absent')

  const second = await addWorktree(repo, { approveSensitive: ['.env'], name: 'b' }, 'git', 0)

  assert.equal(fs.readFileSync(path.join(second.path, '.env'), 'utf8'), 'TOKEN=synthetic\n')
  assert.ok(second.includes.some(i => i.path === '.env' && i.action === 'copy' && i.sensitive))
  fs.rmSync(base, { force: true, recursive: true })
})

test('preview lists candidates before creation: tracked paths skipped, secrets held for approval, nothing written', async () => {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'wt-preview-')))
  const repo = path.join(base, 'repo')
  fs.mkdirSync(repo)
  git(repo, 'init', '-q', '-b', 'main')
  fs.mkdirSync(path.join(repo, 'conf'))
  fs.writeFileSync(path.join(repo, 'conf', 'settings.json'), '{}\n')
  fs.writeFileSync(path.join(repo, '.gitignore'), 'local.cfg\n.env\ncache/\n')
  git(repo, 'add', '.')
  git(repo, 'commit', '-q', '-m', 'init')
  fs.writeFileSync(path.join(repo, 'local.cfg'), 'x=1\n')
  fs.writeFileSync(path.join(repo, '.env'), 'TOKEN=synthetic\n')
  fs.mkdirSync(path.join(repo, 'cache'))
  fs.writeFileSync(path.join(repo, '.worktreeinclude'), 'local.cfg\n.env\ncache\nconf\nconf/settings.json\n../x\nneeded.db\n?maybe.db\n')

  const before = fs.readdirSync(repo).sort()
  const plan = await previewWorktreeIncludes(repo, 'git')
  const byPath = Object.fromEntries(plan.map(i => [i.path, `${i.action}:${i.reason}`]))

  assert.deepEqual(byPath, {
    '../x': 'skip:outside-repo',
    '.env': 'review:needs-approval',
    cache: 'link:',
    conf: 'skip:tracked',
    'conf/settings.json': 'skip:tracked',
    'local.cfg': 'copy:',
    'maybe.db': 'skip:optional-absent',
    'needed.db': 'missing:absent-in-main-checkout'
  })
  assert.deepEqual(fs.readdirSync(repo).sort(), before)
  assert.ok(!fs.existsSync(path.join(repo, '.worktrees')))
  fs.rmSync(base, { force: true, recursive: true })
})

test('a linked folder or an in-repo alias never reaches an unchecked credential-like file', () => {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'wt-nested-')))
  const repo = path.join(base, 'repo')
  const wt = path.join(base, 'wt')
  fs.mkdirSync(path.join(repo, 'config'), { recursive: true })
  fs.mkdirSync(path.join(repo, 'cache'))
  fs.mkdirSync(wt)
  fs.writeFileSync(path.join(repo, 'config', '.env'), 'TOKEN=synthetic\n')
  fs.writeFileSync(path.join(repo, 'config', 'app.json'), '{}\n')
  fs.writeFileSync(path.join(repo, 'notes.txt'), 'n\n')
  fs.symlinkSync('config', path.join(repo, 'cfg'))
  fs.symlinkSync('config/.env', path.join(repo, 'local.cfg'))
  fs.writeFileSync(path.join(repo, '.worktreeinclude'), 'config\ncfg\nconfig/.env\nlocal.cfg\ncache\nnotes.txt\n')

  const actions = (approve: string[]) =>
    Object.fromEntries(planWorktreeIncludes(repo, wt, approve).map(i => [i.path, i.action]))

  const held = actions([])
  assert.equal(held['config/.env'], 'review')
  for (const exposed of ['config', 'cfg', 'local.cfg']) {
    assert.ok(!['copy', 'link'].includes(held[exposed]), `${exposed} exposes config/.env: ${held[exposed]}`)
  }
  assert.deepEqual([held.cache, held['notes.txt']], ['link', 'copy']) // safe inputs keep flowing
  const ok = actions(['config/.env', 'local.cfg'])
  assert.deepEqual([ok.config, ok.cfg, ok['local.cfg']], ['link', 'link', 'copy'])
  fs.rmSync(base, { force: true, recursive: true })
})

test('a symlink nested inside a linked folder (or chained through another) never reaches an unchecked secret', () => {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'wt-deep-')))
  const repo = path.join(base, 'repo')
  const wt = path.join(base, 'wt')
  for (const dir of ['config', 'assets/deep', 'hop', 'tools', 'cache', 'vendor/pkg']) {
    fs.mkdirSync(path.join(repo, dir), { recursive: true })
  }
  fs.mkdirSync(wt)
  fs.writeFileSync(path.join(repo, 'config', '.env'), 'TOKEN=synthetic\n')
  fs.symlinkSync('../../config/.env', path.join(repo, 'assets', 'deep', 'env-link'))
  fs.symlinkSync('../config', path.join(repo, 'hop', 'conf'))
  fs.symlinkSync('../hop', path.join(repo, 'tools', 'via')) // tools -> hop -> config/.env
  fs.symlinkSync('../../cache', path.join(repo, 'vendor', 'pkg', 'c')) // safe nested link
  fs.writeFileSync(path.join(repo, '.worktreeinclude'), 'config/.env\nassets\ntools\nvendor\n')

  const plan = (approve: string[], limit?: number) =>
    Object.fromEntries(planWorktreeIncludes(repo, wt, approve, limit).map(i => [i.path, i]))

  const held = plan([])
  for (const exposed of ['assets', 'tools']) {
    assert.equal(held[exposed].action, 'review', `${exposed}: ${held[exposed].action}`)
    assert.deepEqual(held[exposed].exposes, ['config/.env'])
  }
  assert.equal(held.vendor.action, 'link') // safe nested links keep flowing
  assert.deepEqual(
    Object.fromEntries(Object.entries(plan(['config/.env'])).map(([p, i]) => [p, i.action])),
    { assets: 'link', 'config/.env': 'copy', tools: 'link', vendor: 'link' }
  )
  // Bounded: a folder too large to check is held (fail closed) only while a secret is unchecked.
  assert.equal(plan([], 1).vendor.action, 'review')
  assert.equal(plan(['config/.env'], 1).vendor.action, 'link')
  fs.rmSync(base, { force: true, recursive: true })
})

test('preview judges tracked paths against the selected base, not the main checkout', async () => {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'wt-base-')))
  const repo = path.join(base, 'repo')
  fs.mkdirSync(repo)
  git(repo, 'init', '-q', '-b', 'main')
  fs.writeFileSync(path.join(repo, 'README'), 'r\n')
  git(repo, 'add', '.')
  git(repo, 'commit', '-q', '-m', 'init')
  git(repo, 'branch', 'clean-base')
  fs.writeFileSync(path.join(repo, '.env'), 'TOKEN=synthetic\n')
  git(repo, 'add', '-f', '.env')
  git(repo, 'commit', '-q', '-m', 'track env on main only')
  fs.writeFileSync(path.join(repo, '.worktreeinclude'), '.env\n')

  const onMain = await previewWorktreeIncludes(repo, 'git')
  const onClean = await previewWorktreeIncludes(repo, 'git', 'clean-base')

  assert.equal(onMain.find(i => i.path === '.env')?.reason, 'tracked')
  assert.equal(onClean.find(i => i.path === '.env')?.action, 'review') // the user can approve it there
  fs.rmSync(base, { force: true, recursive: true })
})

test('preview never holds a folder back on a tracked secret it shows no checkbox for', async () => {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'wt-tracked-hold-')))
  const repo = path.join(base, 'repo')
  fs.mkdirSync(path.join(repo, 'big'), { recursive: true })
  git(repo, 'init', '-q', '-b', 'main')
  fs.writeFileSync(path.join(repo, '.env'), 'TOKEN=synthetic\n')
  fs.writeFileSync(path.join(repo, '.gitignore'), 'big/\n.env.local\n')
  git(repo, 'add', '-f', '.env', '.gitignore')
  git(repo, 'commit', '-q', '-m', 'track .env')
  // Too large to check: held only while a credential-like entry the dialog shows stays unchecked.
  for (let i = 0; i <= INCLUDE_WALK_LIMIT; i++) {
    fs.writeFileSync(path.join(repo, 'big', `f${i}`), '')
  }
  fs.writeFileSync(path.join(repo, '.worktreeinclude'), '.env\nbig\n')

  const tracked = Object.fromEntries((await previewWorktreeIncludes(repo, 'git')).map(i => [i.path, i]))
  assert.equal(tracked['.env'].reason, 'tracked')
  assert.equal(tracked.big.action, 'link')
  assert.equal(tracked.big.exposes, undefined)

  fs.writeFileSync(path.join(repo, '.env.local'), 'TOKEN=synthetic\n')
  fs.writeFileSync(path.join(repo, '.worktreeinclude'), '.env\n.env.local\nbig\n')
  const untracked = Object.fromEntries((await previewWorktreeIncludes(repo, 'git')).map(i => [i.path, i]))
  assert.equal(untracked['.env.local'].action, 'review') // untracked secrets keep their box
  assert.deepEqual([untracked.big.action, untracked.big.exposes], ['review', ['.env.local']])
  fs.rmSync(base, { force: true, recursive: true })
})

test('a checked secret folder shows the nested secret it still waits on; overlapping entries never report a failed copy', async () => {
  const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), 'wt-folder-hold-')))
  const repo = path.join(base, 'repo')
  fs.mkdirSync(path.join(repo, '.aws'), { recursive: true })
  fs.mkdirSync(path.join(repo, 'config'))
  git(repo, 'init', '-q', '-b', 'main')
  fs.writeFileSync(path.join(repo, '.gitignore'), '.aws/\nconfig/\n')
  git(repo, 'add', '.gitignore')
  git(repo, 'commit', '-q', '-m', 'init')
  fs.writeFileSync(path.join(repo, '.aws', 'credentials'), 'synthetic\n')
  fs.writeFileSync(path.join(repo, '.aws', 'config'), 'region=x\n')
  fs.writeFileSync(path.join(repo, 'config', 'app.json'), '{}\n')
  fs.writeFileSync(path.join(repo, '.worktreeinclude'), '.aws/credentials\n.aws\nconfig\nconfig/app.json\n')

  // The preview names the dependency on the folder's own (still checkable) row.
  const preview = Object.fromEntries((await previewWorktreeIncludes(repo, 'git', 'main')).map(i => [i.path, i]))
  assert.deepEqual([preview['.aws'].action, preview['.aws'].reason], ['review', 'needs-approval'])
  assert.deepEqual(preview['.aws'].exposes, ['.aws/credentials'])
  assert.equal(preview['.aws/credentials'].exposes, undefined)
  assert.deepEqual([preview.config.action, preview['config/app.json'].reason], ['link', 'inside-linked'])

  const create = async (name: string, approve: string[]) => {
    const made = await addWorktree(repo, { approveSensitive: approve, name }, 'git', 0)
    const plan = Object.fromEntries((made.includes ?? []).map((i: { path: string }) => [i.path, i]))

    return { dir: made.path, plan }
  }

  // Checking only the folder never places the nested secret it reaches.
  const folderOnly = await create('folder-only', ['.aws'])
  assert.deepEqual(
    [folderOnly.plan['.aws'].action, folderOnly.plan['.aws'].reason, folderOnly.plan['.aws'].exposes],
    ['review', 'exposes-unapproved', ['.aws/credentials']]
  )
  assert.equal(fs.existsSync(path.join(folderOnly.dir, '.aws')), false)

  // Both checked: the folder link carries the file; nothing reports a failed copy.
  const both = await create('both', ['.aws', '.aws/credentials'])
  assert.equal(both.plan['.aws'].action, 'link')
  assert.deepEqual([both.plan['.aws/credentials'].action, both.plan['.aws/credentials'].reason], ['skip', 'inside-linked'])
  assert.deepEqual(Object.values(both.plan).filter(i => i.reason === 'failed'), [])
  assert.equal(fs.readFileSync(path.join(both.dir, '.aws', 'credentials'), 'utf8'), 'synthetic\n')
  assert.equal(fs.readFileSync(path.join(both.dir, 'config', 'app.json'), 'utf8'), '{}\n')
  fs.rmSync(base, { force: true, recursive: true })
})

test('one folder listed as `cache` and `cache/` is planned and placed once in either order; its nested secret stays held', async () => {
  for (const [label, listing] of [
    ['bare-first', 'cache\ncache/\ncache/.env\n'],
    ['slash-first', 'cache/\ncache\ncache/.env\n']
  ] as const) {
    const base = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), `wt-alias-${label}-`)))
    const repo = path.join(base, 'repo')
    fs.mkdirSync(path.join(repo, 'cache'), { recursive: true })
    git(repo, 'init', '-q', '-b', 'main')
    fs.writeFileSync(path.join(repo, '.gitignore'), 'cache/\n')
    git(repo, 'add', '.gitignore')
    git(repo, 'commit', '-q', '-m', 'init')
    fs.writeFileSync(path.join(repo, 'cache', 'blob'), 'b')
    fs.writeFileSync(path.join(repo, 'cache', '.env'), 'TOKEN=synthetic\n')
    fs.writeFileSync(path.join(repo, '.worktreeinclude'), listing)
    const [first, second] = listing.split('\n')

    const create = async (name: string, approveSensitive: string[] = []) => {
      const made = await addWorktree(repo, { approveSensitive, name }, 'git', 0)

      return { dir: made.path, items: (made.includes ?? []) as WorktreeIncludeItem[] }
    }

    // Nested secret unchecked: the one folder row waits on it, the other spelling is a duplicate.
    const held = await create(`${label}-held`)
    const heldBy = Object.fromEntries(held.items.map(i => [i.path, i]))
    assert.deepEqual([heldBy[first].action, heldBy[first].exposes], ['review', ['cache/.env']], label)
    assert.equal(heldBy[second].reason, 'duplicate', label)
    assert.equal(heldBy['cache/.env'].reason, 'needs-approval', label)
    assert.equal(fs.existsSync(path.join(held.dir, 'cache')), false, label)

    // Approving the folder by the other spelling grants nothing extra.
    const other = await create(`${label}-other`, [second])
    assert.equal(fs.existsSync(path.join(other.dir, 'cache')), false, label)

    // Nested secret checked: the folder is placed exactly once, by the first spelling.
    const ok = await create(`${label}-ok`, ['cache/.env'])
    assert.deepEqual(ok.items.filter(i => i.action === 'link' || i.action === 'copy').map(i => i.path), [first], label)
    assert.deepEqual(ok.items.filter(i => i.reason === 'inside-linked').map(i => i.path), ['cache/.env'], label)
    assert.equal(fs.readFileSync(path.join(ok.dir, 'cache', 'blob'), 'utf8'), 'b', label)
    assert.deepEqual(fs.readdirSync(path.join(repo, 'cache')).sort(), ['.env', 'blob'], label)
    assert.equal(fs.readFileSync(path.join(repo, 'cache', 'blob'), 'utf8'), 'b', label)
    fs.rmSync(base, { force: true, recursive: true })
  }
})
