import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

import { afterEach, describe, expect, it, vi } from 'vitest'

import {
  adoptDesktopHalf,
  materializeDesktopHalf,
  migrateProfileScopedDesktopPlugins,
  PACKAGE_MARKER,
  reconcileDesktopHalvesReport,
  reconcileUnifiedDesktopHalves
} from './desktop-plugins-root'

const homes: string[] = []

function makeHome(): string {
  const home = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-dp-root-'))
  homes.push(home)

  return home
}

function write(file: string, text: string) {
  fs.mkdirSync(path.dirname(file), { recursive: true })
  fs.writeFileSync(file, text)
}

/** Whether this host's temporary folder ignores case: create `X`, look for `x`. */
function caseInsensitiveTmp(): boolean {
  const probe = fs.mkdtempSync(path.join(os.tmpdir(), 'hermes-dp-case-'))

  try {
    fs.mkdirSync(path.join(probe, 'Desktop'))

    return fs.existsSync(path.join(probe, 'desktop'))
  } finally {
    fs.rmSync(probe, { force: true, recursive: true })
  }
}

afterEach(() => {
  for (const home of homes.splice(0)) {
    fs.rmSync(home, { force: true, recursive: true })
  }
})

describe('migrateProfileScopedDesktopPlugins', () => {
  it('lifts per-profile desktop plugins into the app root so they survive a profile switch', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'profiles', 'workbot', 'desktop-plugins', 'hello', 'plugin.js'), 'export default {}')
    fs.mkdirSync(appRoot, { recursive: true })

    const moved = await migrateProfileScopedDesktopPlugins(home, appRoot)

    expect(moved).toEqual([path.join(appRoot, 'hello')])
    expect(fs.existsSync(path.join(appRoot, 'hello', 'plugin.js'))).toBe(true)
    expect(fs.existsSync(path.join(home, 'profiles', 'workbot', 'desktop-plugins'))).toBe(false)
  })

  it('never overwrites a plugin already installed at the app root', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(appRoot, 'hello', 'plugin.js'), 'root copy')
    const scoped = path.join(home, 'profiles', 'workbot', 'desktop-plugins', 'hello', 'plugin.js')
    write(scoped, 'profile copy')

    expect(await migrateProfileScopedDesktopPlugins(home, appRoot)).toEqual([])
    expect(fs.readFileSync(path.join(appRoot, 'hello', 'plugin.js'), 'utf8')).toBe('root copy')
    expect(fs.existsSync(scoped)).toBe(true)
  })
})

describe('reconcileUnifiedDesktopHalves', () => {
  it('copies each unified package desktop half into the app root ONCE across all profiles, stamping the package marker', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'plugins', 'media', 'plugin.yaml'), 'name: media')
    write(path.join(home, 'plugins', 'media', 'desktop', 'plugin.js'), 'default home copy')
    // Same package installed in a second profile — must not produce a second row.
    write(path.join(home, 'profiles', 'workbot', 'plugins', 'media', 'desktop', 'plugin.js'), 'profile copy')
    // Agent-only package: nothing to copy.
    write(path.join(home, 'profiles', 'workbot', 'plugins', 'snap', 'plugin.yaml'), 'name: snap')

    const touched = await reconcileUnifiedDesktopHalves(home, appRoot)

    expect(touched).toEqual([path.join(appRoot, 'media')])
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('default home copy')
    const marker = JSON.parse(fs.readFileSync(path.join(appRoot, 'media', PACKAGE_MARKER), 'utf8'))
    expect(marker.package).toBe('media')
    expect(marker.repo).toBeUndefined()
    expect(fs.existsSync(path.join(appRoot, 'snap'))).toBe(false)

    // Idempotent: a second pass with nothing changed touches nothing.
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
  })

  it('re-copies when the source half changes, and removes the copy when the package is uninstalled', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    const source = path.join(home, 'plugins', 'media', 'desktop', 'plugin.js')
    write(source, 'v1')
    await reconcileUnifiedDesktopHalves(home, appRoot)

    // Update: bump mtime forward and change content.
    write(source, 'v2')
    const future = new Date(Date.now() + 60_000)
    fs.utimesSync(source, future, future)
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('v2')

    // Uninstall: the package folder goes away → so does the app-root copy.
    fs.rmSync(path.join(home, 'plugins', 'media'), { force: true, recursive: true })
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
    expect(fs.existsSync(path.join(appRoot, 'media'))).toBe(false)
  })

  it.skipIf(process.platform === 'win32')(
    'materializes a SYMLINKED dev package and re-syncs on any byte change, even with an older mtime',
    async () => {
      // `ln -s ~/src/my-plugin ~/.hermes/plugins/` is how a plugin is developed in
      // place; the Python loader follows it, but the reconcile skipped the link
      // (Dirent.isDirectory() is false for a symlink) — the desktop half never loaded.
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const checkout = path.join(home, 'src', 'media')
      const source = path.join(checkout, 'desktop', 'plugin.js')
      write(source, 'v1')
      fs.mkdirSync(path.join(home, 'plugins'), { recursive: true })
      fs.symlinkSync(checkout, path.join(home, 'plugins', 'media'))

      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
      expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('v1')
      const marker = JSON.parse(fs.readFileSync(path.join(appRoot, 'media', PACKAGE_MARKER), 'utf8'))
      expect(marker).toMatchObject({
        linked: true,
        package: 'media',
        source: path.join(home, 'plugins', 'media', 'desktop')
      })
      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])

      // An edit that lands an OLDER mtime (git stash pop, cp -p) still re-syncs.
      write(source, 'v2')
      const past = new Date(Date.now() - 3_600_000)
      fs.utimesSync(source, past, past)
      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
      expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('v2')
    }
  )

  it('re-syncs an installed (non-linked) package on any byte change, whatever the clock says', async () => {
    // A timestamp gate misses a `cp -p` / `git stash pop` / restore that lands the same or an
    // older mtime on changed content, and the copy would stay stale silently.
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    const source = path.join(home, 'plugins', 'media', 'desktop', 'plugin.js')
    write(source, 'v1')
    await reconcileUnifiedDesktopHalves(home, appRoot)
    const marker = JSON.parse(fs.readFileSync(path.join(appRoot, 'media', PACKAGE_MARKER), 'utf8'))
    expect(marker.linked).toBeUndefined()

    write(source, 'v2')
    const past = new Date(Date.now() - 3_600_000)
    fs.utimesSync(source, past, past)
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('v2')

    write(source, 'v3')

    const recorded = new Date(
      JSON.parse(fs.readFileSync(path.join(appRoot, 'media', PACKAGE_MARKER), 'utf8')).sourceMtimeMs
    )

    fs.utimesSync(source, recorded, recorded)
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('v3')
  })

  it('skips an installed package whose bytes match, even with a newer mtime', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    const source = path.join(home, 'plugins', 'media', 'desktop', 'plugin.js')
    write(source, 'v1')
    await reconcileUnifiedDesktopHalves(home, appRoot)
    const markerBefore = fs.readFileSync(path.join(appRoot, 'media', PACKAGE_MARKER), 'utf8')

    const future = new Date(Date.now() + 3_600_000)
    fs.utimesSync(source, future, future)
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
    expect(fs.readFileSync(path.join(appRoot, 'media', PACKAGE_MARKER), 'utf8')).toBe(markerBefore)
  })

  it('keeps a copy that also holds a file the plugin saved beside its code', async () => {
    // Counting the saved file as a difference deleted it, replaced plugin.js and so reloaded the
    // plugin, which saved it again: an endless reload for a plugin that saves on a timer.
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    const source = path.join(home, 'plugins', 'media', 'desktop', 'plugin.js')
    write(source, 'v1')
    await reconcileUnifiedDesktopHalves(home, appRoot)
    const saved = path.join(appRoot, 'media', 'status-cache.json')
    write(saved, '{}')

    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
    expect(fs.readFileSync(saved, 'utf8')).toBe('{}')

    // A changed half is still installed.
    write(source, 'v2')
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('v2')
  })

  it.each(['1.0.0', '1.1.0'])(
    'installs an update that changes only a stylesheet or chunk (version %s)',
    async version => {
      // plugin.js keeps its bytes (a git pull leaves an unchanged file alone); the copy must still
      // take the new chunk and stylesheet, and never name a version whose files it does not hold.
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const pkg = path.join(home, 'plugins', 'media')
      write(path.join(pkg, 'plugin.yaml'), 'name: media\nversion: 1.0.0\n')
      write(path.join(pkg, 'desktop', 'plugin.js'), "import './chunk.js'; export default {}")
      write(path.join(pkg, 'desktop', 'chunk.js'), 'export const v = 1')
      write(path.join(pkg, 'desktop', 'assets', 'app.css'), 'body{color:red}')
      await reconcileUnifiedDesktopHalves(home, appRoot)

      write(path.join(pkg, 'plugin.yaml'), `name: media\nversion: ${version}\n`)
      write(path.join(pkg, 'desktop', 'chunk.js'), 'export const v = 2')
      write(path.join(pkg, 'desktop', 'assets', 'app.css'), 'body{color:#00f}')

      const copy = path.join(appRoot, 'media')
      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([copy])
      expect(fs.readFileSync(path.join(copy, 'chunk.js'), 'utf8')).toBe('export const v = 2')
      expect(fs.readFileSync(path.join(copy, 'assets', 'app.css'), 'utf8')).toBe('body{color:#00f}')
      expect(JSON.parse(fs.readFileSync(path.join(copy, PACKAGE_MARKER), 'utf8')).version).toBe(version)
    }
  )

  it('installs a same-size rewrite that keeps its mtime, whatever the marker claims', async () => {
    // No clock decides: a marker stamped as verified after the source's last change (a network share's
    // clock behind the client, a host clock stepped back) must not hide a same-size, mtime-preserving rewrite.
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    const source = path.join(home, 'plugins', 'media', 'desktop', 'plugin.js')
    write(source, "export default 'AAAA'")
    // A whole-millisecond mtime, so `utimesSync` can put it back exactly.
    const kept = new Date(Date.now() - 10_000)
    fs.utimesSync(source, kept, kept)
    await reconcileUnifiedDesktopHalves(home, appRoot)
    const markerFile = path.join(appRoot, 'media', PACKAGE_MARKER)
    const marker = JSON.parse(fs.readFileSync(markerFile, 'utf8'))
    fs.writeFileSync(markerFile, JSON.stringify({ ...marker, sourceTreeVerifiedAtMs: Date.now() + 60_000 }))

    write(source, "export default 'CCCC'")
    fs.utimesSync(source, kept, kept)

    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe("export default 'CCCC'")
  })

  it('repairs an installed copy whose entry point went missing', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'plugins', 'media', 'desktop', 'plugin.js'), 'v1')
    await reconcileUnifiedDesktopHalves(home, appRoot)
    fs.rmSync(path.join(appRoot, 'media', 'plugin.js'))

    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('v1')
  })

  it('repairs a corrupt marker timestamp without re-copying matching bytes', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'plugins', 'media', 'desktop', 'plugin.js'), 'v1')
    await reconcileUnifiedDesktopHalves(home, appRoot)
    const markerFile = path.join(appRoot, 'media', PACKAGE_MARKER)
    const marker = JSON.parse(fs.readFileSync(markerFile, 'utf8'))
    fs.writeFileSync(markerFile, JSON.stringify({ ...marker, sourceMtimeMs: null }))

    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
    expect(typeof JSON.parse(fs.readFileSync(markerFile, 'utf8')).sourceMtimeMs).toBe('number')
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('v1')
  })

  it.skipIf(process.platform === 'win32' || process.getuid?.() === 0)(
    'skips a package the app cannot read and still materializes its siblings',
    async () => {
      // #111804: one unreadable plugin folder rejected the whole reconcile, so the
      // desktop-plugins root never resolved and no desktop plugin loaded.
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const denied = path.join(home, 'plugins', 'denied', 'desktop', 'plugin.js')
      write(denied, 'x')
      write(path.join(home, 'plugins', 'good', 'desktop', 'plugin.js'), 'y')
      fs.chmodSync(denied, 0)
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

      try {
        expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'good')])
        expect(warn).toHaveBeenCalled()
      } finally {
        warn.mockRestore()
        fs.chmodSync(denied, 0o600)
      }
    }
  )

  it.skipIf(process.platform === 'win32' || process.getuid?.() === 0)(
    'keeps (and warns about) the desktop half of a package folder it can no longer read',
    async () => {
      // A source the app cannot stat (Windows ACL EPERM, mode-000 folder) is not
      // an uninstall: the ghost-prune loop must not rm the materialized half.
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const denied = path.join(home, 'plugins', 'denied')
      write(path.join(denied, 'desktop', 'plugin.js'), 'x')
      await reconcileUnifiedDesktopHalves(home, appRoot)
      expect(fs.existsSync(path.join(appRoot, 'denied'))).toBe(true)
      fs.chmodSync(denied, 0)
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

      try {
        expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
        expect(fs.existsSync(path.join(appRoot, 'denied'))).toBe(true)
        expect(warn).toHaveBeenCalled()
      } finally {
        warn.mockRestore()
        fs.chmodSync(denied, 0o700)
      }
    }
  )

  it('stamps the package origin (catalog sidecar, else git remote) so "Install here" can reinstall the agent half', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'plugins', 'cat', 'desktop', 'plugin.js'), 'x')
    write(
      path.join(home, 'plugins', 'cat', '.hermes-catalog.json'),
      JSON.stringify({ catalog_name: 'cat', repo: 'https://github.com/o/cat.git', sha: 'deadbeef' })
    )
    write(path.join(home, 'plugins', 'raw', 'desktop', 'plugin.js'), 'y')
    write(
      path.join(home, 'plugins', 'raw', '.git', 'config'),
      '[core]\n\tbare = false\n[remote "origin"]\n\turl = file:///srv/raw.git\n\tfetch = +refs/heads/*:refs/remotes/origin/*\n'
    )

    await reconcileUnifiedDesktopHalves(home, appRoot)

    const cat = JSON.parse(fs.readFileSync(path.join(appRoot, 'cat', PACKAGE_MARKER), 'utf8'))
    expect(cat).toMatchObject({ catalogName: 'cat', repo: 'https://github.com/o/cat.git', sha: 'deadbeef' })
    const raw = JSON.parse(fs.readFileSync(path.join(appRoot, 'raw', PACKAGE_MARKER), 'utf8'))
    expect(raw.repo).toBe('file:///srv/raw.git')
  })

  it('preserves #subdir from catalog sidecars and .install-metadata.json, repairing stale markers in place', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'plugins', 'monocat', 'desktop', 'plugin.js'), 'a')
    write(
      path.join(home, 'plugins', 'monocat', '.hermes-catalog.json'),
      JSON.stringify({ catalog_name: 'monocat', repo: 'https://github.com/o/mono', subdir: 'monocat', sha: 'aaa' })
    )
    write(path.join(home, 'plugins', 'legacycat', 'desktop', 'plugin.js'), 'b')
    write(
      path.join(home, 'plugins', 'legacycat', '.hermes-catalog.json'),
      JSON.stringify({ catalog_name: 'legacycat', repo: 'https://github.com/o/mono', sha: 'bbb' })
    )
    write(path.join(home, 'plugins', 'rawsub', 'desktop', 'plugin.js'), 'c')
    write(
      path.join(home, 'plugins', '.install-metadata.json'),
      JSON.stringify({
        legacycat: { source: 'https://github.com/o/mono#legacycat', revision: 'bbb' },
        rawsub: { source: 'https://github.com/o/mono#plugins/rawsub', revision: 'ccc' }
      })
    )

    await reconcileUnifiedDesktopHalves(home, appRoot)

    expect(JSON.parse(fs.readFileSync(path.join(appRoot, 'monocat', PACKAGE_MARKER), 'utf8'))).toMatchObject({
      catalogName: 'monocat',
      repo: 'https://github.com/o/mono#monocat',
      sha: 'aaa'
    })
    expect(JSON.parse(fs.readFileSync(path.join(appRoot, 'legacycat', PACKAGE_MARKER), 'utf8'))).toMatchObject({
      catalogName: 'legacycat',
      repo: 'https://github.com/o/mono#legacycat',
      sha: 'bbb'
    })
    expect(JSON.parse(fs.readFileSync(path.join(appRoot, 'rawsub', PACKAGE_MARKER), 'utf8'))).toMatchObject({
      repo: 'https://github.com/o/mono#plugins/rawsub',
      sha: 'ccc'
    })

    // A stale marker stamped by an older build without `#subdir` is repaired in place without recopying.
    const markerFile = path.join(appRoot, 'monocat', PACKAGE_MARKER)
    const stale = JSON.parse(fs.readFileSync(markerFile, 'utf8'))
    fs.writeFileSync(markerFile, JSON.stringify({ ...stale, repo: 'https://github.com/o/mono' }))
    await reconcileUnifiedDesktopHalves(home, appRoot)
    expect(JSON.parse(fs.readFileSync(markerFile, 'utf8')).repo).toBe('https://github.com/o/mono#monocat')
  })

  it('copies a root-layout package (plugin.js at the package root) as the installers publish it, minus .git and __pycache__', async () => {
    // plugin.yaml + __init__.py + a ROOT plugin.js: the probe reports both halves, so a local-backend
    // install puts the agent half down alone and counts on this pass for the desktop one.
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    const pkg = path.join(home, 'plugins', 'radar')
    write(path.join(pkg, 'plugin.yaml'), 'name: radar')
    write(path.join(pkg, '__init__.py'), 'def register(ctx):\n    pass\n')
    write(path.join(pkg, 'plugin.js'), 'root entry')
    write(path.join(pkg, 'panel.js'), 'asset')
    write(path.join(pkg, '__pycache__', 'x.pyc'), 'pyc')
    write(path.join(pkg, '.git', 'config'), '[remote "origin"]\n\turl = https://github.com/o/radar\n')
    // A root entry beside a link would publish whatever the link names: refused, never copied.
    const leaky = path.join(home, 'plugins', 'leaky')
    write(path.join(leaky, 'plugin.js'), 'x')
    write(path.join(home, 'secret'), 's')
    fs.symlinkSync(path.join(home, 'secret'), path.join(leaky, 'secret'))
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

    try {
      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'radar')])
    } finally {
      warn.mockRestore()
    }

    expect(fs.readFileSync(path.join(appRoot, 'radar', 'plugin.js'), 'utf8')).toBe('root entry')
    expect(fs.readFileSync(path.join(appRoot, 'radar', 'panel.js'), 'utf8')).toBe('asset')
    expect(fs.existsSync(path.join(appRoot, 'radar', '.git'))).toBe(false)
    expect(fs.existsSync(path.join(appRoot, 'radar', '__pycache__'))).toBe(false)
    expect(fs.existsSync(path.join(appRoot, 'leaky'))).toBe(false)
    const marker = JSON.parse(fs.readFileSync(path.join(appRoot, 'radar', PACKAGE_MARKER), 'utf8'))
    expect(marker).toMatchObject({ package: 'radar', source: pkg, repo: 'https://github.com/o/radar' })
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])

    fs.rmSync(path.join(pkg, 'plugin.js'))
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'radar')])
    expect(fs.existsSync(path.join(appRoot, 'radar'))).toBe(false)
  })

  it.skipIf(process.platform === 'win32')(
    'publishes a real copy of a LINKED root-layout checkout, keeps its marker out of the checkout, and prunes it with the link',
    async () => {
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const checkout = path.join(home, 'src', 'radar')
      write(path.join(checkout, 'plugin.yaml'), 'name: radar')
      write(path.join(checkout, 'plugin.js'), 'root entry')
      fs.mkdirSync(path.join(home, 'plugins'), { recursive: true })
      const link = path.join(home, 'plugins', 'radar')
      fs.symlinkSync(checkout, link)
      const target = path.join(appRoot, 'radar')

      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([target])
      expect(fs.lstatSync(target).isSymbolicLink()).toBe(false)
      expect(fs.readFileSync(path.join(target, 'plugin.js'), 'utf8')).toBe('root entry')
      expect(JSON.parse(fs.readFileSync(path.join(target, PACKAGE_MARKER), 'utf8'))).toMatchObject({
        linked: true,
        package: 'radar',
        source: link
      })
      expect(fs.existsSync(path.join(checkout, PACKAGE_MARKER))).toBe(false)
      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])

      fs.unlinkSync(link)
      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([target])
      expect(fs.existsSync(target)).toBe(false)
      expect(fs.readdirSync(checkout).sort()).toEqual(['plugin.js', 'plugin.yaml'])
    }
  )

  it.skipIf(process.platform === 'win32')(
    'replaces an earlier copy that kept the checkout link, and drops it once the package link is gone',
    async () => {
      // What a pass that copied the link itself left: <appRoot>/radar -> the checkout, marker inside it.
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const checkout = path.join(home, 'src', 'radar')
      const link = path.join(home, 'plugins', 'radar')
      const target = path.join(appRoot, 'radar')
      write(path.join(checkout, 'plugin.js'), 'root entry')
      const ghost = { linked: true, package: 'radar', source: link, sourceMtimeMs: Date.now() + 60_000 }
      write(path.join(checkout, PACKAGE_MARKER), JSON.stringify(ghost))
      fs.mkdirSync(path.join(home, 'plugins'), { recursive: true })
      fs.mkdirSync(appRoot, { recursive: true })
      fs.symlinkSync(checkout, link)
      fs.symlinkSync(checkout, target)

      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([target])
      expect(fs.lstatSync(target).isSymbolicLink()).toBe(false)
      expect(fs.readFileSync(path.join(target, 'plugin.js'), 'utf8')).toBe('root entry')

      // The same leftover once the package link is gone: the link in the app root goes, the checkout stays.
      fs.rmSync(target, { force: true, recursive: true })
      fs.symlinkSync(checkout, target)
      fs.unlinkSync(link)
      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([target])
      expect(fs.existsSync(target)).toBe(false)
      expect(fs.readFileSync(path.join(checkout, 'plugin.js'), 'utf8')).toBe('root entry')
    }
  )

  it.skipIf(process.platform === 'win32')('never stamps a marker into a plugin the user linked into the app root', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    const own = path.join(home, 'src', 'pkg')
    write(path.join(own, 'plugin.js'), 'same')
    write(path.join(home, 'plugins', 'pkg', 'desktop', 'plugin.js'), 'same')
    fs.mkdirSync(appRoot, { recursive: true })
    fs.symlinkSync(own, path.join(appRoot, 'pkg'))

    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
    expect(fs.existsSync(path.join(own, PACKAGE_MARKER))).toBe(false)
    expect(fs.lstatSync(path.join(appRoot, 'pkg')).isSymbolicLink()).toBe(true)
  })

  it('never overwrites a standalone plugin the user installed under the same name', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(appRoot, 'media', 'plugin.js'), 'user standalone')
    write(path.join(home, 'plugins', 'media', 'desktop', 'plugin.js'), 'package half')

    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('user standalone')
  })

  it('adopts an unmarked copy of its own half that a pre-marker install left behind', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    // What `installDesktopPluginFromGit` used to publish: the package's half,
    // byte for byte, with no marker. The page showed it as a second, enabled
    // row while the agent row waited on "copying…".
    write(path.join(home, 'plugins', 'media', 'desktop', 'plugin.js'), 'package half')
    write(path.join(appRoot, 'media', 'plugin.js'), 'package half')

    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])

    const marker = JSON.parse(fs.readFileSync(path.join(appRoot, 'media', PACKAGE_MARKER), 'utf8'))
    expect(marker.package).toBe('media')
    // Adoption is a stamp, not a copy: the folder's own files are untouched and
    // the next pass has nothing left to do.
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('package half')
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
  })

  it('replaces an interrupted marker-less copy, stamps it, and converges on retry', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'plugins', 'media', 'desktop', 'plugin.js'), 'package half')
    // A failed pre-marker copy has files but no entry point and is not a
    // standalone plugin the user can run.
    write(path.join(appRoot, 'media', 'partial.js'), 'interrupted copy')

    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('package half')
    expect(fs.existsSync(path.join(appRoot, 'media', 'partial.js'))).toBe(false)
    expect(fs.existsSync(path.join(appRoot, 'media', PACKAGE_MARKER))).toBe(true)
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
  })

  it('stamps the package version, and keeps the copy the user picked from another agent on later passes', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'plugins', 'xpanel', 'plugin.yaml'), 'name: xpanel\nversion: 1.0.0\n')
    write(path.join(home, 'plugins', 'xpanel', 'desktop', 'plugin.js'), 'v1')
    write(path.join(home, 'profiles', 'work', 'plugins', 'xpanel', 'plugin.yaml'), 'name: xpanel\nversion: "2.0.0"\n')
    write(path.join(home, 'profiles', 'work', 'plugins', 'xpanel', 'desktop', 'plugin.js'), 'v2')
    const marker = () => JSON.parse(fs.readFileSync(path.join(appRoot, 'xpanel', PACKAGE_MARKER), 'utf8'))

    await reconcileUnifiedDesktopHalves(home, appRoot)
    expect(fs.readFileSync(path.join(appRoot, 'xpanel', 'plugin.js'), 'utf8')).toBe('v1')
    expect(marker().version).toBe('1.0.0')

    expect((await adoptDesktopHalf(home, appRoot, 'work', 'xpanel')).published).toEqual([path.join(appRoot, 'xpanel')])
    expect(marker().version).toBe('2.0.0')

    // The default home still has v1, but the next passes follow the copy the user picked.
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
    expect(fs.readFileSync(path.join(appRoot, 'xpanel', 'plugin.js'), 'utf8')).toBe('v2')

    // Uninstalled from work: the copy falls back to the first home that still has the package.
    fs.rmSync(path.join(home, 'profiles', 'work', 'plugins', 'xpanel'), { force: true, recursive: true })
    await reconcileUnifiedDesktopHalves(home, appRoot)
    expect(fs.readFileSync(path.join(appRoot, 'xpanel', 'plugin.js'), 'utf8')).toBe('v1')

    // A launched profile's home is never a source, and neither is a path.
    await expect(adoptDesktopHalf(home, appRoot, 'work', 'xpanel', name => name === 'work')).rejects.toThrow()
    await expect(adoptDesktopHalf(home, appRoot, '..', 'xpanel')).rejects.toThrow()
  })

  it('runs the new JS after an update that kept plugin.js mtime, never the old copy under the new version', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    const source = path.join(home, 'plugins', 'xpanel', 'desktop', 'plugin.js')
    write(path.join(home, 'plugins', 'xpanel', 'plugin.yaml'), 'name: xpanel\nversion: 1.0.0\n')
    write(source, 'v1')
    await reconcileUnifiedDesktopHalves(home, appRoot)
    const kept = fs.statSync(source).mtime

    // An archive extracted with its own timestamps, `cp -p` or a same-tick rewrite.
    write(path.join(home, 'plugins', 'xpanel', 'plugin.yaml'), 'name: xpanel\nversion: 2.0.0\n')
    write(source, 'v2')
    fs.utimesSync(source, kept, kept)

    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'xpanel')])
    expect(fs.readFileSync(path.join(appRoot, 'xpanel', 'plugin.js'), 'utf8')).toBe('v2')
    expect(JSON.parse(fs.readFileSync(path.join(appRoot, 'xpanel', PACKAGE_MARKER), 'utf8')).version).toBe('2.0.0')
  })

  it('stamps the version a manifest declares as written, from any manifest the inventory reads', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'plugins', 'xpanel', 'plugin.yaml'), 'name: xpanel\nversion: 1.10 # bare\n')
    write(path.join(home, 'plugins', 'xpanel', 'desktop', 'plugin.js'), 'x')
    write(path.join(home, 'plugins', 'ypanel', 'plugin.yml'), 'name: ypanel\nversion: 0.9\n')
    write(path.join(home, 'plugins', 'ypanel', 'desktop', 'plugin.js'), 'y')
    const version = (name: string) =>
      JSON.parse(fs.readFileSync(path.join(appRoot, name, PACKAGE_MARKER), 'utf8')).version

    await reconcileUnifiedDesktopHalves(home, appRoot)
    // `declared_version` (the agent row's reader) says the same: never a mismatch with itself.
    expect(version('xpanel')).toBe('1.10')
    expect(version('ypanel')).toBe('0.9')
  })

  it.skipIf(process.platform === 'win32')(
    'keeps the copy the user picked when its update is refused, and names the refusal',
    async () => {
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const work = path.join(home, 'profiles', 'work', 'plugins', 'xpanel')
      write(path.join(home, 'plugins', 'xpanel', 'desktop', 'plugin.js'), 'v1')
      write(path.join(work, 'desktop', 'plugin.js'), 'v2')
      await adoptDesktopHalf(home, appRoot, 'work', 'xpanel')

      // work's package updates to a half the plain-tree check refuses (a link inside it).
      write(path.join(work, 'desktop', 'plugin.js'), 'v2.1')
      fs.utimesSync(path.join(work, 'desktop', 'plugin.js'), new Date(), new Date(Date.now() + 60_000))
      fs.symlinkSync(home, path.join(work, 'desktop', 'escape'))
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

      try {
        const report = await reconcileDesktopHalvesReport(home, appRoot)

        expect(report.refused.map(entry => entry.name)).toEqual(['xpanel'])
      } finally {
        warn.mockRestore()
      }

      // Not default's v1: the app never switches copies by itself.
      expect(fs.readFileSync(path.join(appRoot, 'xpanel', 'plugin.js'), 'utf8')).toBe('v2')
    }
  )

  it('overlapping passes publish a half once, from the first home that has it', async () => {
    // Every window's disk poll and the Plugins page each run a pass through IPC,
    // so passes overlap at boot. Unserialized, both copied, one rename hit the
    // other's fresh folder (ENOTEMPTY) and that pass then took the profile's
    // same-named package instead of the default home's.
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'plugins', 'media', 'desktop', 'plugin.js'), 'default home copy')
    write(path.join(home, 'profiles', 'workbot', 'plugins', 'media', 'desktop', 'plugin.js'), 'profile copy')
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)
    let passes: string[][]

    try {
      passes = await Promise.all([1, 2, 3].map(() => reconcileUnifiedDesktopHalves(home, appRoot)))
      expect(warn).not.toHaveBeenCalled()
    } finally {
      warn.mockRestore()
    }

    expect(passes.flat()).toEqual([path.join(appRoot, 'media')])
    expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('default home copy')
    expect(fs.readdirSync(appRoot)).toEqual(['media'])
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
  })

  it('cleans up failed staging copies without exposing a marker-less target', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    const packageDir = path.join(home, 'plugins', 'media')
    write(path.join(packageDir, 'desktop', 'plugin.js'), 'package half')

    // Simulate a copy that dies partway: the destination already holds a marker-less
    // partial tree when the failure surfaces. A direct copy into the final target would
    // leave that half-tree behind; the staged copy must never let it reach `<appRoot>/media`.
    const copy = vi.spyOn(fs.promises, 'cp').mockImplementationOnce(async (_src, dest) => {
      write(path.join(String(dest), 'plugin.js'), 'partial')
      throw new Error('disk full')
    })

    await expect(materializeDesktopHalf(packageDir, appRoot)).rejects.toThrow('disk full')

    copy.mockRestore()
    expect(fs.existsSync(path.join(appRoot, 'media'))).toBe(false)
    expect(fs.readdirSync(appRoot)).toEqual([])
  })
})

describe('desktop tree publication', () => {
  it.skipIf(process.platform === 'win32')(
    'refuses an installed combined package whose desktop half links elsewhere in the package',
    async () => {
      // The Desktop install modal lands a combined package through the agent install, then publishes its
      // desktop half from plugins/<name>/desktop via this reconcile, not through the git installer.
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const pkg = path.join(home, 'plugins', 'media')
      write(path.join(pkg, 'plugin.yaml'), 'name: media\n')
      write(path.join(pkg, 'assets', 'asset.txt'), 'package file')
      write(path.join(pkg, 'desktop', 'plugin.js'), 'export default {}')
      fs.symlinkSync('../assets/asset.txt', path.join(pkg, 'desktop', 'asset.txt'))
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

      try {
        expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
        expect(warn.mock.calls.flat().join(' ')).toContain('symbolic link (asset.txt)')
      } finally {
        warn.mockRestore()
      }

      // Nothing published and nothing staged.
      expect(fs.existsSync(appRoot) ? fs.readdirSync(appRoot) : []).toEqual([])
    }
  )

  it.skipIf(process.platform === 'win32')('refuses an installed package whose desktop folder is a link', async () => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    write(path.join(home, 'elsewhere', 'plugin.js'), 'export default {}')
    fs.mkdirSync(path.join(home, 'plugins', 'media'), { recursive: true })
    fs.symlinkSync(path.join(home, 'elsewhere'), path.join(home, 'plugins', 'media', 'desktop'))

    await expect(materializeDesktopHalf(path.join(home, 'plugins', 'media'), appRoot)).rejects.toThrow(
      'folder is a symbolic link'
    )
    expect(fs.existsSync(path.join(appRoot, 'media'))).toBe(false)
  })

  it.skipIf(process.platform === 'win32')(
    'publishes a desktop folder whose on-disk name differs only in case',
    async () => {
      // macOS and Windows find `desktop/plugin.js` in a folder named `Desktop/`, and their realpath
      // returns the on-disk spelling. Stand that in on any filesystem: realpath answers `Desktop`.
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const pkg = path.join(home, 'plugins', 'media')
      write(path.join(pkg, 'desktop', 'plugin.js'), 'export default {}')
      write(path.join(pkg, 'Desktop', 'plugin.js'), 'export default {}')
      const realpath = fs.promises.realpath

      const spy = vi
        .spyOn(fs.promises, 'realpath')
        .mockImplementation(async p =>
          realpath(String(p) === path.join(pkg, 'desktop') ? path.join(pkg, 'Desktop') : p)
        )

      try {
        expect(await materializeDesktopHalf(pkg, appRoot)).toBe(path.join(appRoot, 'media'))
      } finally {
        spy.mockRestore()
      }

      expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('export default {}')
    }
  )

  // The stand-in above runs everywhere; this one runs where the temporary folder really ignores case
  // (macOS APFS and Windows NTFS by default), with `Desktop/` the only spelling on disk.
  it.runIf(caseInsensitiveTmp())(
    'publishes a Desktop/ folder that a case-insensitive volume finds as desktop/',
    async () => {
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const pkg = path.join(home, 'plugins', 'media')
      write(path.join(pkg, 'Desktop', 'plugin.js'), 'export default {}')

      await expect(reconcileDesktopHalvesReport(home, appRoot)).resolves.toEqual({
        published: [path.join(appRoot, 'media')],
        refused: []
      })
      expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('export default {}')
    }
  )

  it.skipIf(process.platform === 'win32')(
    'still publishes a development checkout the user linked in, links inside it included',
    async () => {
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const checkout = path.join(home, 'src', 'media')
      write(path.join(checkout, 'desktop', 'plugin.js'), 'export default {}')
      write(path.join(checkout, 'assets', 'asset.txt'), 'checkout file')
      fs.symlinkSync('../assets/asset.txt', path.join(checkout, 'desktop', 'asset.txt'))
      fs.mkdirSync(path.join(home, 'plugins'), { recursive: true })
      fs.symlinkSync(checkout, path.join(home, 'plugins', 'media'))

      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
      expect(fs.readFileSync(path.join(appRoot, 'media', 'asset.txt'), 'utf8')).toBe('checkout file')
    }
  )

  it.skipIf(process.platform === 'win32')(
    'a linked checkout that repoints plugin.js at another build is re-copied',
    async () => {
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const checkout = path.join(home, 'src', 'media')
      write(path.join(checkout, 'builds', 'a.js'), 'export default "a"')
      write(path.join(checkout, 'builds', 'b.js'), 'export default "b"')
      fs.mkdirSync(path.join(checkout, 'desktop'), { recursive: true })
      fs.symlinkSync('../builds/a.js', path.join(checkout, 'desktop', 'plugin.js'))
      fs.mkdirSync(path.join(home, 'plugins'), { recursive: true })
      fs.symlinkSync(checkout, path.join(home, 'plugins', 'media'))
      await reconcileUnifiedDesktopHalves(home, appRoot)
      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])

      fs.rmSync(path.join(checkout, 'desktop', 'plugin.js'))
      fs.symlinkSync('../builds/b.js', path.join(checkout, 'desktop', 'plugin.js'))

      expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])
      expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('export default "b"')
    }
  )

  it.skipIf(process.platform === 'win32').each([
    ['dangling', 'missing.js'],
    ['looping', 'lnk']
  ])('keeps a linked checkout whose %s link did not change', async (_case, linkText) => {
    const home = makeHome()
    const appRoot = path.join(home, 'desktop-plugins')
    const checkout = path.join(home, 'src', 'media')
    write(path.join(checkout, 'desktop', 'plugin.js'), 'export default {}')
    fs.symlinkSync(linkText, path.join(checkout, 'desktop', 'lnk'))
    fs.mkdirSync(path.join(home, 'plugins'), { recursive: true })
    fs.symlinkSync(checkout, path.join(home, 'plugins', 'media'))
    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([path.join(appRoot, 'media')])

    expect(await reconcileUnifiedDesktopHalves(home, appRoot)).toEqual([])
  })

  it.skipIf(process.platform === 'win32')(
    'reports an installed package whose source and copy hold the same dangling link as refused, every pass',
    async () => {
      // An installed half is held to the plain-tree rule, so a link in it never makes the copy current.
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      write(path.join(home, 'plugins', 'media', 'desktop', 'plugin.js'), 'v1')
      await reconcileUnifiedDesktopHalves(home, appRoot)
      fs.symlinkSync('missing.js', path.join(home, 'plugins', 'media', 'desktop', 'lnk'))
      fs.symlinkSync('missing.js', path.join(appRoot, 'media', 'lnk'))
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

      try {
        for (const _pass of [1, 2]) {
          const report = await reconcileDesktopHalvesReport(home, appRoot)
          expect(report.refused.map(entry => entry.name)).toEqual(['media'])
        }
      } finally {
        warn.mockRestore()
      }

      expect(fs.readFileSync(path.join(appRoot, 'media', 'plugin.js'), 'utf8')).toBe('v1')
    }
  )

  it.skipIf(process.platform === 'win32')(
    'names each refused package and its reason beside the halves it did publish',
    async () => {
      // The install dialog reads this to report a refused desktop half as failed, not installed.
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const pkg = path.join(home, 'plugins', 'media')
      write(path.join(pkg, 'assets', 'asset.txt'), 'package file')
      write(path.join(pkg, 'desktop', 'plugin.js'), 'export default {}')
      fs.symlinkSync('../assets/asset.txt', path.join(pkg, 'desktop', 'asset.txt'))
      write(path.join(home, 'plugins', 'good', 'desktop', 'plugin.js'), 'export default {}')
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

      try {
        expect(await reconcileDesktopHalvesReport(home, appRoot)).toEqual({
          published: [path.join(appRoot, 'good')],
          refused: [
            {
              name: 'media',
              profile: 'default',
              reason: 'The desktop plugin contains a symbolic link (asset.txt); it is not installed.'
            }
          ]
        })
      } finally {
        warn.mockRestore()
      }
    }
  )

  it.skipIf(process.platform === 'win32')(
    'does not report a refusal once another profile published the same package',
    async () => {
      const home = makeHome()
      const appRoot = path.join(home, 'desktop-plugins')
      const pkg = path.join(home, 'plugins', 'media')
      write(path.join(pkg, 'assets', 'asset.txt'), 'package file')
      write(path.join(pkg, 'desktop', 'plugin.js'), 'export default {}')
      fs.symlinkSync('../assets/asset.txt', path.join(pkg, 'desktop', 'asset.txt'))
      write(path.join(home, 'profiles', 'workbot', 'plugins', 'media', 'desktop', 'plugin.js'), 'profile copy')
      const warn = vi.spyOn(console, 'warn').mockImplementation(() => undefined)

      try {
        expect(await reconcileDesktopHalvesReport(home, appRoot)).toEqual({
          published: [path.join(appRoot, 'media')],
          refused: []
        })
      } finally {
        warn.mockRestore()
      }
    }
  )
})
