import { execFileSync } from 'node:child_process'
import { randomBytes } from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath, pathToFileURL } from 'node:url'

import { afterEach, describe, expect, it } from 'vitest'

import {
  desktopPluginFolderName,
  detectPluginComponents,
  findDesktopEntry,
  installDesktopPluginFromGit,
  probePluginRepo,
  resolvePluginGitUrl,
  resolveSubdirWithin
} from './desktop-plugin-install'
import {
  claimDesktopHalf,
  PACKAGE_MARKER,
  reconcileDesktopHalvesReport,
  reconcileUnifiedDesktopHalves
} from './desktop-plugins-root'

const here = path.dirname(fileURLToPath(import.meta.url))

function mkdtemp(prefix: string) {
  return fs.mkdtempSync(path.join(os.tmpdir(), prefix))
}

describe('resolvePluginGitUrl', () => {
  it('maps owner/repo shorthand to github git url', () => {
    expect(resolvePluginGitUrl('NousResearch/hermes-example-plugins')).toEqual({
      gitUrl: 'https://github.com/NousResearch/hermes-example-plugins.git',
      subdir: null
    })
  })

  it('supports monorepo subdir shorthand', () => {
    expect(resolvePluginGitUrl('owner/repo/plugins/foo')).toEqual({
      gitUrl: 'https://github.com/owner/repo.git',
      subdir: 'plugins/foo'
    })
  })

  it('supports hash subdir fragment', () => {
    expect(resolvePluginGitUrl('https://github.com/o/r.git#nested/plugin')).toEqual({
      gitUrl: 'https://github.com/o/r.git',
      subdir: 'nested/plugin'
    })
  })
})

describe('desktopPluginFolderName', () => {
  it('uses the repo name for a root-level plugin, not the clone path', () => {
    expect(desktopPluginFolderName('https://github.com/o/my-plugin.git', null)).toBe('my-plugin')
  })

  it('uses the last meaningful subdir, not a generic desktop folder', () => {
    expect(desktopPluginFolderName('https://github.com/o/monorepo.git', 'plugins/alerts/desktop')).toBe('alerts')
  })
})

describe('resolveSubdirWithin', () => {
  it('rejects path traversal', () => {
    const root = mkdtemp('hermes-plugin-root-')

    expect(() => resolveSubdirWithin(root, '../escape')).toThrow(/escapes/)
  })
})

describe('findDesktopEntry', () => {
  it('finds root plugin.js', () => {
    const root = mkdtemp('hermes-plugin-detect-')
    fs.mkdirSync(path.join(root, 'desktop'), { recursive: true })
    fs.writeFileSync(path.join(root, 'plugin.js'), 'export default {}')

    expect(findDesktopEntry(root)).toEqual({ entryFile: path.join(root, 'plugin.js'), sourceSubdir: '.' })
  })

  it('finds desktop/plugin.js', () => {
    const root = mkdtemp('hermes-plugin-detect-')
    fs.mkdirSync(path.join(root, 'desktop'), { recursive: true })
    fs.writeFileSync(path.join(root, 'desktop', 'plugin.js'), 'export default {}')

    expect(findDesktopEntry(root)).toEqual({
      entryFile: path.join(root, 'desktop', 'plugin.js'),
      sourceSubdir: 'desktop'
    })
  })
})

describe('detectPluginComponents', () => {
  const roots: string[] = []

  afterEach(() => {
    for (const root of roots.splice(0)) {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  it('detects a manifest-only package — dashboard backend, no __init__.py', async () => {
    const root = mkdtemp('hermes-plugin-manifest-only-')
    roots.push(root)
    fs.writeFileSync(path.join(root, 'plugin.yaml'), 'name: bulletin\n')
    fs.mkdirSync(path.join(root, 'dashboard'), { recursive: true })
    fs.writeFileSync(path.join(root, 'dashboard', 'manifest.json'), '{"name":"bulletin","api":"plugin_api.py"}\n')
    fs.mkdirSync(path.join(root, 'desktop'), { recursive: true })
    fs.writeFileSync(path.join(root, 'desktop', 'plugin.js'), 'export default { id: "bulletin" }')

    // Catalog plugins that ship a dashboard API but no register(ctx) are still packages: the
    // install plan must run the agent half, or the desktop half lands alone and ctx.rest 404s.
    await expect(detectPluginComponents(root)).resolves.toMatchObject({
      agent: true,
      desktop: true,
      agentName: 'bulletin'
    })
  })

  it('detects agent-only layout', async () => {
    const root = mkdtemp('hermes-plugin-agent-')
    roots.push(root)
    fs.writeFileSync(path.join(root, 'plugin.yaml'), 'name: hello-agent\n')
    fs.writeFileSync(path.join(root, '__init__.py'), 'def register(ctx): pass\n')

    await expect(detectPluginComponents(root)).resolves.toMatchObject({
      agent: true,
      desktop: false,
      agentName: 'hello-agent'
    })
  })

  it('detects dual layout', async () => {
    const root = mkdtemp('hermes-plugin-dual-')
    roots.push(root)
    fs.mkdirSync(path.join(root, 'desktop'), { recursive: true })
    fs.writeFileSync(path.join(root, 'plugin.yaml'), 'name: dual\n')
    fs.writeFileSync(path.join(root, '__init__.py'), 'def register(ctx): pass\n')
    fs.writeFileSync(path.join(root, 'desktop', 'plugin.js'), 'export default { id: "dual-ui" }')

    await expect(detectPluginComponents(root)).resolves.toMatchObject({
      agent: true,
      desktop: true,
      agentName: 'dual',
      desktopName: 'desktop'
    })
  })
})

interface DetectionCase {
  name: string
  root: string
  files: Record<string, string>
  expect: { agent: boolean; desktop: boolean; agent_name: null | string }
}

// Shared with the gateway's detector (tests/hermes_cli/test_plugins_cmd_inspect.py).
const DETECTION_CASES = (
  JSON.parse(
    fs.readFileSync(
      path.resolve(here, '..', '..', '..', 'tests', 'fixtures', 'plugin_component_detection.json'),
      'utf8'
    )
  ) as { cases: DetectionCase[] }
).cases

describe('detectPluginComponents on the shared detection cases', () => {
  const roots: string[] = []

  afterEach(() => {
    for (const root of roots.splice(0)) {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  it.each(DETECTION_CASES)('$name', async ({ root, files, expect: expected }) => {
    const parent = mkdtemp('hermes-detect-')
    roots.push(parent)
    const pluginRoot = path.join(parent, root)
    fs.mkdirSync(pluginRoot)

    for (const [rel, text] of Object.entries(files)) {
      fs.mkdirSync(path.dirname(path.join(pluginRoot, rel)), { recursive: true })
      fs.writeFileSync(path.join(pluginRoot, rel), text)
    }

    const detected = await detectPluginComponents(pluginRoot)

    expect({ agent: detected.agent, desktop: detected.desktop, agent_name: detected.agentName }).toEqual(expected)
  })
})

describe('probePluginRepo', () => {
  const roots: string[] = []

  afterEach(() => {
    for (const root of roots.splice(0)) {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  it('probes a monorepo subdirectory through the sparse partial clone', async () => {
    const repo = mkdtemp('hermes-plugin-monorepo-')
    roots.push(repo)
    const git = (...args: string[]) => execFileSync('git', args, { cwd: repo, stdio: 'pipe' })
    const plugin = path.join(repo, 'integrations', 'hermes')
    fs.mkdirSync(plugin, { recursive: true })
    fs.writeFileSync(path.join(plugin, 'plugin.yaml'), 'name: nested-agent\n')
    fs.writeFileSync(path.join(plugin, '__init__.py'), 'def register(ctx): pass\n')
    fs.writeFileSync(path.join(repo, 'unrelated.bin'), 'x'.repeat(4096))
    git('init', '-q')
    git('config', 'uploadpack.allowFilter', 'true')
    git('add', '.')
    git('-c', 'user.email=fixture@example.com', '-c', 'user.name=Fixture', 'commit', '-qm', 'init')

    const result = await probePluginRepo('git', `${pathToFileURL(repo).href}#integrations/hermes`)

    expect(result).toMatchObject({ ok: true, agent: true, agentName: 'nested-agent' })
  })

  it('reads a catalog pick at its pin when the plugin folder lives only on another branch', async () => {
    // A catalog pin on a side branch: the default branch never had the folder, the install checks out the pin.
    const repo = mkdtemp('hermes-plugin-pinned-')
    roots.push(repo)
    const git = (...args: string[]) => execFileSync('git', args, { cwd: repo, stdio: 'pipe' }).toString().trim()
    const ident = ['-c', 'user.email=fixture@example.com', '-c', 'user.name=Fixture']
    git('init', '-q', '-b', 'main')
    git('config', 'uploadpack.allowFilter', 'true')
    fs.writeFileSync(path.join(repo, 'README.md'), 'no plugin here\n')
    git('add', '.')
    git(...ident, 'commit', '-qm', 'main')
    git('checkout', '-q', '-b', 'hermes')
    const plugin = path.join(repo, '.hermes-plugin')
    fs.mkdirSync(plugin)
    fs.writeFileSync(path.join(plugin, 'plugin.yaml'), 'name: pinned-agent\n')
    fs.writeFileSync(path.join(plugin, '__init__.py'), 'def register(ctx): pass\n')
    git('add', '.')
    git(...ident, 'commit', '-qm', 'plugin')
    const pin = git('rev-parse', 'HEAD')
    git('checkout', '-q', 'main')
    const identifier = `${pathToFileURL(repo).href}#.hermes-plugin`

    expect(await probePluginRepo('git', identifier)).toMatchObject({
      ok: false,
      error: "Plugin subdirectory '.hermes-plugin' does not exist in the repository."
    })
    expect(await probePluginRepo('git', identifier, { ref: pin.toUpperCase() })).toMatchObject({
      ok: true,
      agent: true,
      agentName: 'pinned-agent',
      sha: pin
    })
    expect(await probePluginRepo('git', identifier, { ref: 'main' })).toMatchObject({ ok: false })
  }, 30_000)
})

describe('installDesktopPluginFromGit', () => {
  const roots: string[] = []

  afterEach(() => {
    for (const root of roots.splice(0)) {
      fs.rmSync(root, { recursive: true, force: true })
    }
  })

  /** A git repo whose root is one plugin: `desktop/plugin.js` plus, when
   *  `agentName` is given, the agent half that makes it a unified package. */
  function pluginRepo(agentName: null | string, desktopFiles: Record<string, string> = {}): string {
    const repo = mkdtemp('hermes-plugin-install-')
    roots.push(repo)
    const git = (...args: string[]) => execFileSync('git', args, { cwd: repo, stdio: 'pipe' })

    fs.mkdirSync(path.join(repo, 'desktop'), { recursive: true })
    fs.writeFileSync(path.join(repo, 'desktop', 'plugin.js'), 'export function register() {}\n')

    for (const [name, text] of Object.entries(desktopFiles)) {
      fs.writeFileSync(path.join(repo, 'desktop', name), text)
    }

    if (agentName) {
      fs.writeFileSync(path.join(repo, 'plugin.yaml'), `name: ${agentName}\n`)
      fs.writeFileSync(path.join(repo, '__init__.py'), 'def register(ctx): pass\n')
    }

    git('init', '-q')
    git('add', '.')
    git('-c', 'user.email=fixture@example.com', '-c', 'user.name=Fixture', 'commit', '-qm', 'init')

    return repo
  }

  it.skipIf(process.platform === 'win32')(
    'remote force reports ownership change and protects linked local checkouts until explicitly overridden',
    async () => {
      const repo = pluginRepo('media')
      const home = mkdtemp('hermes-owner-home-')
      roots.push(home)
      const root = path.join(home, 'desktop-plugins')
      const checkout = path.join(home, 'checkout')
      fs.mkdirSync(path.join(checkout, 'desktop'), { recursive: true })
      fs.writeFileSync(path.join(checkout, 'desktop', 'plugin.js'), 'linked')
      fs.mkdirSync(path.join(home, 'plugins'), { recursive: true })
      fs.symlinkSync(checkout, path.join(home, 'plugins', 'media'))
      await reconcileUnifiedDesktopHalves(home, root)
      const sha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repo }).toString().trim()
      const options = { force: true, sha, backend: 'vps' }
      expect(await installDesktopPluginFromGit('git', pathToFileURL(repo).href, root, options)).toMatchObject({
        ok: false,
        ownerConflict: true
      })
      expect(fs.readFileSync(path.join(root, 'media', 'plugin.js'), 'utf8')).toBe('linked')
      expect(
        await installDesktopPluginFromGit('git', pathToFileURL(repo).href, root, { ...options, overrideLinked: true })
      ).toMatchObject({
        ok: true,
        ownerChanged: { from: { kind: 'local', home }, to: { kind: 'remote', backend: 'vps', sha } }
      })
      expect(JSON.parse(fs.readFileSync(path.join(root, 'media', PACKAGE_MARKER), 'utf8')).owner).toEqual({
        kind: 'remote',
        backend: 'vps',
        sha
      })
    }
  )

  it('an explicit remote update takes a non-linked local copy and survives local removal', async () => {
    const repo = pluginRepo('media')
    const home = mkdtemp('hermes-local-owner-')
    roots.push(home)
    const root = path.join(home, 'desktop-plugins')
    const local = path.join(home, 'plugins', 'media')
    fs.mkdirSync(path.join(local, 'desktop'), { recursive: true })
    fs.writeFileSync(path.join(local, 'desktop', 'plugin.js'), 'local')
    await reconcileUnifiedDesktopHalves(home, root)
    expect(fs.readFileSync(path.join(root, 'media', 'plugin.js'), 'utf8')).toBe('local')
    const sha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repo }).toString().trim()
    expect(await installDesktopPluginFromGit('git', pathToFileURL(repo).href, root, { force: true, sha, backend: 'vps' })).toMatchObject({
      ok: true, ownerChanged: { from: { kind: 'local', home }, to: { kind: 'remote', backend: 'vps', sha } }
    })
    fs.rmSync(local, { recursive: true })
    await reconcileUnifiedDesktopHalves(home, root)
    expect(JSON.parse(fs.readFileSync(path.join(root, 'media', PACKAGE_MARKER), 'utf8')).owner).toEqual({ kind: 'remote', backend: 'vps', sha })
    expect(fs.readFileSync(path.join(root, 'media', 'plugin.js'), 'utf8')).toBe('export function register() {}\n')
  })

  it('stamps the checked-out unified package commit and catalog name', async () => {
    const repo = pluginRepo('media')
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)
    const sha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repo }).toString().trim()

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot, {
      sha,
      catalogName: 'catalog-media'
    })

    expect(result.ok).toBe(true)
    const marker = JSON.parse(fs.readFileSync(path.join(appRoot, result.pluginName!, PACKAGE_MARKER), 'utf8'))
    expect(marker).toMatchObject({ package: 'media', sha, catalogName: 'catalog-media' })
  })

  it('preserves a remote install across local reconciliation and reports the conflict', async () => {
    const repo = pluginRepo('media')
    const home = mkdtemp('hermes-plugin-home-')
    roots.push(home)
    const appRoot = path.join(home, 'desktop-plugins')
    const sha = execFileSync('git', ['rev-parse', 'HEAD'], { cwd: repo }).toString().trim()
    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot, { sha })
    expect(result.ok).toBe(true)
    const markerPath = path.join(appRoot, 'media', PACKAGE_MARKER)
    expect(JSON.parse(fs.readFileSync(markerPath, 'utf8')).sha).toBe(sha)

    const local = path.join(home, 'plugins', 'media')
    fs.mkdirSync(path.join(local, 'desktop'), { recursive: true })
    fs.writeFileSync(path.join(local, 'desktop', 'plugin.js'), 'local copy')
    fs.writeFileSync(
      path.join(local, '.hermes-catalog.json'),
      JSON.stringify({ catalog_name: 'media', repo: 'https://example.com/local', sha: 'b'.repeat(40) })
    )

    for (let i = 0; i < 2; i++) {
      const report = await reconcileDesktopHalvesReport(home, appRoot)
      expect(report.conflicts).toMatchObject([
        {
          name: 'media',
          owner: { kind: 'remote', backend: 'legacy', sha },
          localSource: path.join(local, 'desktop'),
          linked: false
        }
      ])
      expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('export function register() {}\n')
      expect(JSON.parse(fs.readFileSync(markerPath, 'utf8')).sha).toBe(sha)
    }
  })

  it('installs the commit the dialog reviewed after the branch moved, and refuses one the source lacks', async () => {
    const repo = pluginRepo(null, { 'panel.js': 'reviewed\n' })
    const git = (...args: string[]) => execFileSync('git', args, { cwd: repo, stdio: 'pipe' }).toString().trim()
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)
    const probe = await probePluginRepo('git', pathToFileURL(repo).href)
    expect(probe.sha).toBe(git('rev-parse', 'HEAD'))
    fs.writeFileSync(path.join(repo, 'desktop', 'panel.js'), 'moved\n')
    git('-c', 'user.email=fixture@example.com', '-c', 'user.name=Fixture', 'commit', '-qam', 'moved')

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot, { sha: probe.sha })

    expect(result).toMatchObject({ ok: true })
    expect(fs.readFileSync(path.join(appRoot, result.pluginName!, 'panel.js'), 'utf8')).toBe('reviewed\n')

    const refused = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot, {
      force: true,
      sha: 'f'.repeat(40)
    })

    expect(refused).toMatchObject({ ok: false, sourceMoved: true })
    expect(refused.error).toContain('the source may have changed since you reviewed it')
    expect(fs.readFileSync(path.join(appRoot, result.pluginName!, 'panel.js'), 'utf8')).toBe('reviewed\n')
  })

  it('installs a reviewed catalog pin that names an annotated tag at the commit it points at', async () => {
    const repo = pluginRepo(null, { 'panel.js': 'reviewed\n' })
    const git = (...args: string[]) => execFileSync('git', args, { cwd: repo, stdio: 'pipe' }).toString().trim()
    const ident = ['-c', 'user.email=fixture@example.com', '-c', 'user.name=Fixture']
    git(...ident, 'tag', '-a', 'v1.0', '-m', 'v1.0')
    fs.writeFileSync(path.join(repo, 'desktop', 'panel.js'), 'moved\n')
    git(...ident, 'commit', '-qam', 'moved')
    const tagObject = git('rev-parse', 'v1.0')
    expect(tagObject).not.toBe(git('rev-parse', 'v1.0^{commit}'))
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot, { sha: tagObject })

    expect(result).toMatchObject({ ok: true })
    expect(fs.readFileSync(path.join(appRoot, result.pluginName!, 'panel.js'), 'utf8')).toBe('reviewed\n')
  })

  it.each([
    [
      'a symlinked file inside it',
      (repo: string) => fs.symlinkSync('/etc/hostname', path.join(repo, 'desktop', 'leak.txt'))
    ],
    [
      'a symlinked desktop folder',
      (repo: string, outside: string) => {
        fs.renameSync(path.join(repo, 'desktop'), path.join(outside, 'desktop'))
        fs.symlinkSync(path.join(outside, 'desktop'), path.join(repo, 'desktop'))
      }
    ]
  ])('refuses a desktop tree with %s and publishes nothing', async (_label, link) => {
    // A symlink in the copied tree would publish whatever it points at on this machine as plugin files.
    const repo = pluginRepo(null)
    const outside = mkdtemp('hermes-plugin-outside-')
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(outside, appRoot)
    link(repo, outside)
    execFileSync('git', ['add', '-A'], { cwd: repo, stdio: 'pipe' })
    execFileSync('git', ['-c', 'user.email=f@example.com', '-c', 'user.name=F', 'commit', '-qm', 'link'], {
      cwd: repo,
      stdio: 'pipe'
    })

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)

    expect(result.ok).toBe(false)
    expect(result.error).toContain('symbolic link')
    expect(fs.readdirSync(appRoot)).toEqual([])
  })

  it('keeps the installed plugin when a forced reinstall refuses the new tree', async () => {
    const repo = pluginRepo(null, { 'panel.js': 'working\n' })
    const git = (...args: string[]) => execFileSync('git', args, { cwd: repo, stdio: 'pipe' })
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)
    const installed = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)
    expect(installed).toMatchObject({ ok: true })
    fs.symlinkSync('/etc/hostname', path.join(repo, 'desktop', 'leak.txt'))
    git('add', '-A')
    git('-c', 'user.email=f@example.com', '-c', 'user.name=F', 'commit', '-qm', 'link')

    const refused = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot, { force: true })

    expect(refused.ok).toBe(false)
    expect(refused.error).toContain('symbolic link')
    expect(fs.readdirSync(appRoot)).toEqual([installed.pluginName])
    expect(fs.readFileSync(path.join(appRoot, installed.pluginName!, 'panel.js'), 'utf8')).toBe('working\n')
    expect(fs.existsSync(path.join(appRoot, installed.pluginName!, 'plugin.js'))).toBe(true)

    // A plain replacement tree still replaces it.
    fs.rmSync(path.join(repo, 'desktop', 'leak.txt'))
    fs.writeFileSync(path.join(repo, 'desktop', 'panel.js'), 'replaced\n')
    git('add', '-A')
    git('-c', 'user.email=f@example.com', '-c', 'user.name=F', 'commit', '-qm', 'plain')
    expect(await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot, { force: true })).toMatchObject({
      ok: true
    })
    expect(fs.readdirSync(appRoot)).toEqual([installed.pluginName])
    expect(fs.readFileSync(path.join(appRoot, installed.pluginName!, 'panel.js'), 'utf8')).toBe('replaced\n')
  })

  it("leaves the clone's .git out of a root-layout half and out of its size cap", async () => {
    // 36 MB of incompressible payload is under the 64 MB cap; counted twice (files + packed .git) it is over.
    const repo = mkdtemp('hermes-plugin-install-')
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(repo, appRoot)
    const git = (...args: string[]) => execFileSync('git', args, { cwd: repo, stdio: 'pipe' })
    fs.writeFileSync(path.join(repo, 'plugin.js'), 'export function register() {}\n')
    fs.writeFileSync(path.join(repo, 'asset.bin'), randomBytes(36 * 1024 * 1024))
    git('init', '-q')
    git('add', '.')
    git('-c', 'user.email=fixture@example.com', '-c', 'user.name=Fixture', 'commit', '-qm', 'init')

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)

    expect(result).toMatchObject({ ok: true })
    expect(fs.readdirSync(path.join(appRoot, result.pluginName!)).sort()).toEqual(['asset.bin', 'plugin.js'])
  }, 60_000)

  it.each(['..', 'C:..', 'a/b', 'nul .js', 'C:foo', '.hidden', 'gizmo.', 'x'.repeat(129)])(
    'refuses a package named %s on a forced install and deletes nothing',
    async name => {
      // The folder name comes from the package's manifest: `..` would make a forced install replace
      // the Hermes home that holds desktop-plugins/.
      const repo = pluginRepo(name)
      const home = mkdtemp('hermes-home-')
      roots.push(home)
      const appRoot = path.join(home, 'desktop-plugins')
      fs.mkdirSync(appRoot)
      fs.writeFileSync(path.join(home, 'config.yaml'), 'keep\n')

      const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot, { force: true })

      expect(fs.readFileSync(path.join(home, 'config.yaml'), 'utf8')).toBe('keep\n')
      expect(result.ok).toBe(false)
      expect(result.error).toContain('is not a desktop plugin folder name')
      expect(fs.readdirSync(appRoot)).toEqual([])
    }
  )

  it('refuses a plugin.json name with a long inner run of spaces without stalling', async () => {
    // Stripping the trailing run must stay linear: this name is repository-controlled, and the
    // check runs synchronously in the main process. A quadratic strip takes about 30 s here.
    const repo = pluginRepo(null)
    fs.writeFileSync(path.join(repo, 'plugin.json'), JSON.stringify({ name: 'a' + ' '.repeat(200_000) + 'b' }))
    execFileSync('git', ['add', '-A'], { cwd: repo, stdio: 'pipe' })
    execFileSync('git', ['-c', 'user.email=f@example.com', '-c', 'user.name=F', 'commit', '-qm', 'manifest'], {
      cwd: repo,
      stdio: 'pipe'
    })
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)

    expect(result.ok).toBe(false)
    expect(result.error).toContain('is not a desktop plugin folder name')
    expect(fs.readdirSync(appRoot)).toEqual([])
  }, 10_000)

  it('names the package marker after the folder when a plugin.json name has outer spaces', async () => {
    // The folder name is trimmed; a marker naming the untrimmed package would not pair with that folder.
    const repo = pluginRepo(null)
    fs.writeFileSync(path.join(repo, 'plugin.json'), JSON.stringify({ name: ' spaced ' }))
    execFileSync('git', ['add', '-A'], { cwd: repo, stdio: 'pipe' })
    execFileSync('git', ['-c', 'user.email=f@example.com', '-c', 'user.name=F', 'commit', '-qm', 'manifest'], {
      cwd: repo,
      stdio: 'pipe'
    })
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)

    expect(result).toMatchObject({ ok: true, pluginName: 'spaced' })
    const marker = JSON.parse(fs.readFileSync(path.join(appRoot, 'spaced', PACKAGE_MARKER), 'utf8'))
    expect(marker.package).toBe('spaced')
  })

  it.each([
    // 79 code points (the 128 cap counts code points, as Python's len() does), 129 UTF-16 units, 229 UTF-8 bytes.
    [
      'a non-BMP name over 128 UTF-16 units',
      '\u{1F600}'.repeat(50) + 'x'.repeat(29),
      '\u{1F600}'.repeat(50) + 'x'.repeat(29)
    ],
    // Trimmed like Python's str.strip(): U+FEFF is kept, U+0085 and U+001C are stripped.
    ['a BOM-prefixed name', '\ufeffgizmo', '\ufeffgizmo'],
    ['a name wrapped in NEL and U+001C', '\x85gizmo\x1c', 'gizmo']
  ])('installs %s under the folder the agent side picks', async (_label, name, folder) => {
    const repo = pluginRepo(null)
    fs.writeFileSync(path.join(repo, 'plugin.json'), JSON.stringify({ name }))
    execFileSync('git', ['add', '-A'], { cwd: repo, stdio: 'pipe' })
    execFileSync('git', ['-c', 'user.email=f@example.com', '-c', 'user.name=F', 'commit', '-qm', 'manifest'], {
      cwd: repo,
      stdio: 'pipe'
    })
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)

    expect(result).toMatchObject({ ok: true, pluginName: folder })
    expect(fs.readdirSync(appRoot)).toEqual([folder])
    const marker = JSON.parse(fs.readFileSync(path.join(appRoot, folder, PACKAGE_MARKER), 'utf8'))
    expect(marker.package).toBe(folder)
  })

  it('stamps the package marker on a unified package half and names the folder after the agent package', async () => {
    // Without the marker the Plugins page has no evidence that this copy is the
    // agent row's desktop half: the row sits on "copying…" while the copy shows
    // up as a second, default-enabled standalone row, and reconcile refuses to
    // re-copy the folder ever again.
    const repo = pluginRepo('hermes-talk')
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)

    expect(result).toMatchObject({ ok: true, pluginName: 'hermes-talk' })
    const marker = JSON.parse(fs.readFileSync(path.join(appRoot, 'hermes-talk', PACKAGE_MARKER), 'utf8'))
    expect(marker.package).toBe('hermes-talk')
    expect(marker.repo).toBe(pathToFileURL(repo).href)
  })

  it('keeps a git-installed unified half when no local agent package exists', async () => {
    // Remote backends (and a Desktop-only install) never have
    // plugins/<name>/desktop locally. The marker used to name the temp clone,
    // which this function deletes, so the next reconcile ghost-pruned the half.
    const repo = pluginRepo('hermes-talk')
    const home = mkdtemp('hermes-plugin-home-')
    roots.push(home)
    const appRoot = path.join(home, 'desktop-plugins')

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)

    expect(result).toMatchObject({ ok: true, pluginName: 'hermes-talk' })
    const published = path.join(appRoot, 'hermes-talk')
    const marker = JSON.parse(fs.readFileSync(path.join(published, PACKAGE_MARKER), 'utf8'))
    expect(marker.source).toBe(published)
    expect(fs.existsSync(path.join(marker.source, 'plugin.js'))).toBe(true)

    const touched = await reconcileUnifiedDesktopHalves(home, appRoot)

    expect(fs.existsSync(path.join(published, 'plugin.js'))).toBe(true)
    expect(touched).not.toContain(published)
  })

  it('lets an explicit local claim replace the git-installed half', async () => {
    const repo = pluginRepo('hermes-talk')
    const home = mkdtemp('hermes-plugin-home-')
    roots.push(home)
    const appRoot = path.join(home, 'desktop-plugins')

    await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)

    const packageDesktop = path.join(home, 'plugins', 'hermes-talk', 'desktop')
    fs.mkdirSync(packageDesktop, { recursive: true })
    fs.writeFileSync(path.join(packageDesktop, 'plugin.js'), 'from the agent package\n')

    await claimDesktopHalf(home, appRoot, 'hermes-talk')

    expect(fs.readFileSync(path.join(appRoot, 'hermes-talk', 'plugin.js'), 'utf8')).toBe('from the agent package\n')
    const marker = JSON.parse(fs.readFileSync(path.join(appRoot, 'hermes-talk', PACKAGE_MARKER), 'utf8'))
    expect(marker.source).toBe(packageDesktop)
  })

  it('leaves a desktop-only repo unmarked so it stays a standalone plugin', async () => {
    const repo = pluginRepo(null)
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)

    expect(result.ok).toBe(true)
    expect(fs.existsSync(path.join(appRoot, String(result.pluginName), 'plugin.js'))).toBe(true)
    expect(fs.existsSync(path.join(appRoot, String(result.pluginName), PACKAGE_MARKER))).toBe(false)
  })

  it('drops a package marker a desktop-only repo ships, so it cannot pose as another package', async () => {
    // The marker is what pairs a desktop half with an agent package (and lets
    // it render that package's tool media); only this app may write it.
    const forged = JSON.stringify({ package: 'meshy-ish', source: '/elsewhere' })
    const repo = pluginRepo(null, { [PACKAGE_MARKER]: forged })
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)

    const result = await installDesktopPluginFromGit('git', pathToFileURL(repo).href, appRoot)

    expect(result.ok).toBe(true)
    expect(fs.existsSync(path.join(appRoot, String(result.pluginName), 'plugin.js'))).toBe(true)
    expect(fs.existsSync(path.join(appRoot, String(result.pluginName), PACKAGE_MARKER))).toBe(false)
  })

  it('returns git-unavailable without spawning git when gitBin is null', async () => {
    const repo = pluginRepo(null)
    const appRoot = mkdtemp('hermes-plugin-root-')
    roots.push(appRoot)

    const probed = await probePluginRepo(null, pathToFileURL(repo).href)

    expect(probed).toMatchObject({ ok: false, error: 'git is not available', agent: false, desktop: false })

    const installed = await installDesktopPluginFromGit(null, pathToFileURL(repo).href, appRoot)

    expect(installed).toMatchObject({ ok: false, error: 'git is not available' })
  })
})
