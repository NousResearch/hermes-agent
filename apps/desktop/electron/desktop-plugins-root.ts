// The standalone desktop-plugin root (`<HERMES_HOME>/desktop-plugins`) and the
// one-time migrations that make it the ONLY place desktop code loads from.
//
// A desktop plugin extends THIS APP — panes, palette commands, themes — not an
// agent. Profiles are agents; anything discovered through a profile's folder
// appeared and disappeared with the active profile, which read as "my plugin
// vanished" every time the user switched. Bundled plugins never had that
// problem (they ship in the app), which hid the bug for disk installs.
//
// Two profile-shaped sources are lifted into the app root:
//   1. `profiles/<name>/desktop-plugins/<id>` — earlier builds scoped the
//      standalone root per profile.
//   2. `plugins/<name>/desktop/plugin.js` (default home AND every profile) —
//      the desktop half of a unified agent+desktop package. The agent half
//      stays where it is (it runs in that profile's gateway); the desktop half
//      is COPIED out as `<root>/<name>/` with a `.hermes-package.json` marker
//      so the UI can pair it back to the agent row and re-copy on update.
import fs from 'node:fs'
import path from 'node:path'

import { INSTALL_ORIGIN, PACKAGE_MARKER } from '../../shared/src/desktop-plugin-files'

export { INSTALL_ORIGIN, PACKAGE_MARKER }

export const DESKTOP_PLUGINS_DIR = 'desktop-plugins'

export type DesktopHalfOwner = { kind: 'local'; home: string } | { kind: 'remote'; backend: string; sha?: string }

export interface DesktopHalfMarker {
  owner?: DesktopHalfOwner
  /** Agent package folder name (the `plugins/<name>` key). */
  package: string
  /** Where the half was copied from — refreshed whenever that source changes. */
  source: string
  /** mtimeMs of the source `plugin.js` at copy time; a newer source re-copies. */
  sourceMtimeMs: number
  /** The package folder is a symlink (a dev checkout linked into `plugins/`):
   *  the copy re-syncs on ANY byte difference and the renderer watches the
   *  source, so saving the checkout hot-reloads the pane. */
  linked?: boolean
  /** Where the PACKAGE came from, so "Install here" can install its agent half
   *  into another profile: the catalog sidecar's repo/sha, else the git remote. */
  repo?: string
  sha?: string
  catalogName?: string
}

/** Provenance of an installed agent package: catalog sidecar first, then the
 *  git remote. Undefined for a folder that was copied in by hand. */
async function packageOrigin(packageDir: string): Promise<Pick<DesktopHalfMarker, 'catalogName' | 'repo' | 'sha'>> {
  try {
    const sidecar = JSON.parse(await fs.promises.readFile(path.join(packageDir, '.hermes-catalog.json'), 'utf8')) as {
      catalog_name?: string
      repo?: string
      sha?: string
    }

    if (sidecar.repo) {
      return { catalogName: sidecar.catalog_name, repo: sidecar.repo, sha: sidecar.sha }
    }
  } catch {
    // No sidecar — not a catalog install.
  }

  try {
    const config = await fs.promises.readFile(path.join(packageDir, '.git', 'config'), 'utf8')
    const match = /\[remote "origin"\][^[]*?url\s*=\s*(\S+)/.exec(config)

    if (match) {
      return { repo: match[1] }
    }
  } catch {
    // Not a git checkout.
  }

  return {}
}

const rootWriters = new Map<string, Promise<unknown>>()

/** Run `task` once every earlier writer of the same app root has settled.
 *  Every writer of `<root>` (each window's 5 s disk poll and its Plugins page,
 *  the install/uninstall IPC) runs in this one main process, and each one
 *  decides "copy or keep" before it publishes with rm + rename. Two passes
 *  that overlap both copy, one `rename` lands on the other's fresh folder
 *  (ENOTEMPTY), and that pass then skips the package, so a same-named package
 *  in a later profile overwrote the default home's copy. */
export function withDesktopPluginsRoot<T>(root: string, task: () => Promise<T>): Promise<T> {
  const key = path.resolve(root)
  const run = (rootWriters.get(key) ?? Promise.resolve()).then(task, task)
  const settled = run.catch(() => undefined)

  rootWriters.set(key, settled)
  void settled.then(() => {
    if (rootWriters.get(key) === settled) {
      rootWriters.delete(key)
    }
  })

  return run
}

export async function ensureDir(dir: string): Promise<string> {
  try {
    await fs.promises.mkdir(dir, { recursive: true })
  } catch {
    // Best-effort create; return the path regardless so a reveal action can
    // still surface a real openPath error and the scanner can retry later.
  }

  return dir
}

async function listDirs(dir: string, followLinks = false): Promise<string[]> {
  try {
    const entries = await fs.promises.readdir(dir, { withFileTypes: true })

    // `Dirent.isDirectory()` is false for a symlink. A package root follows
    // links to directories: `ln -s ~/src/my-plugin ~/.hermes/plugins/` is how a
    // plugin is developed in place, and the Python loader already follows it.
    const linkedDir = async (name: string) => {
      try {
        return (await fs.promises.stat(path.join(dir, name))).isDirectory()
      } catch {
        return false
      }
    }

    const names: string[] = []

    for (const entry of entries) {
      if (entry.isDirectory() || (followLinks && entry.isSymbolicLink() && (await linkedDir(entry.name)))) {
        names.push(entry.name)
      }
    }

    return names
  } catch {
    return []
  }
}

/** True for a profile whose backend a plugin's launcher runs (a sandbox). Its
 *  home is writable from inside the sandbox, so nothing in it may become code
 *  in this app's renderer. */
export type LaunchedProfilePredicate = (profile: string) => boolean

const NOT_LAUNCHED: LaunchedProfilePredicate = () => false

/** Every hermes home the app knows about locally: the default plus each
 *  profile, minus the homes of launched profiles. */
export async function localHomes(
  hermesHome: string,
  isLaunched: LaunchedProfilePredicate = NOT_LAUNCHED
): Promise<string[]> {
  const profiles = (await listDirs(path.join(hermesHome, 'profiles'))).filter(name => !isLaunched(name.toLowerCase()))

  return [
    ...(isLaunched('default') ? [] : [hermesHome]),
    ...profiles.map(name => path.join(hermesHome, 'profiles', name))
  ]
}

/** Move every `profiles/<name>/desktop-plugins/<id>` folder into the app-level
 *  root. A plugin already present at the root wins (folders are keyed by plugin
 *  id, so a duplicate is the same plugin installed twice); the profile copy is
 *  left in place for the user to delete rather than destroyed. Emptied profile
 *  roots are removed so the migration is a no-op on the next launch. */
export function migrateProfileScopedDesktopPlugins(
  hermesHome: string,
  appRoot: string,
  isLaunched: LaunchedProfilePredicate = NOT_LAUNCHED
): Promise<string[]> {
  return withDesktopPluginsRoot(appRoot, () => migrateProfileScoped(hermesHome, appRoot, isLaunched))
}

async function migrateProfileScoped(
  hermesHome: string,
  appRoot: string,
  isLaunched: LaunchedProfilePredicate
): Promise<string[]> {
  const moved: string[] = []

  for (const profile of await listDirs(path.join(hermesHome, 'profiles'))) {
    // A sandbox can write its own profile folder; never lift code out of it.
    if (isLaunched(profile.toLowerCase())) {
      continue
    }

    const scopedRoot = path.join(hermesHome, 'profiles', profile, DESKTOP_PLUGINS_DIR)

    for (const entry of await listDirs(scopedRoot)) {
      const from = path.join(scopedRoot, entry)
      const to = path.join(appRoot, entry)

      if (fs.existsSync(to)) {
        continue
      }

      try {
        await fs.promises.rename(from, to)
        moved.push(to)
      } catch {
        // Cross-device or permission failure: leave the folder; the user can
        // still reach it through the profile directory.
      }
    }

    try {
      if ((await fs.promises.readdir(scopedRoot)).length === 0) {
        await fs.promises.rmdir(scopedRoot)
      }
    } catch {
      // Not empty or already gone — either is fine.
    }
  }

  return moved
}

export async function readDesktopHalfMarker(dir: string, homes: string[] = []): Promise<DesktopHalfMarker | null> {
  try {
    const raw = await fs.promises.readFile(path.join(dir, PACKAGE_MARKER), 'utf8')
    const parsed = JSON.parse(raw) as Partial<DesktopHalfMarker>

    if (!parsed.package || !parsed.source) {
      return null
    }

    if (!parsed.owner) {
      if (path.resolve(parsed.source) === path.resolve(dir)) {
        parsed.owner = { kind: 'remote', backend: 'legacy', ...(parsed.sha ? { sha: parsed.sha } : {}) }
      } else {
        const home = homes.find(h => {
          const root = path.resolve(h, 'plugins', parsed.package!)
          const source = path.resolve(parsed.source!)

          return source === root || source.startsWith(root + path.sep)
        })

        parsed.owner = { kind: 'local', home: home ?? '' }
      }
    }

    return parsed as DesktopHalfMarker
  } catch {
    return null
  }
}

/** Same bytes on both paths. Unreadable either side answers `false` — a
 *  comparison we cannot make is never evidence of a match. */
async function sameFile(a: string, b: string): Promise<boolean> {
  try {
    const [left, right] = await Promise.all([fs.promises.readFile(a), fs.promises.readFile(b)])

    return left.equals(right)
  } catch {
    return false
  }
}

/** Write the marker into a desktop-half folder. The one place that serializes
 *  it, so the git installer and this reconcile cannot drift. */
export async function writeDesktopHalfMarker(dir: string, marker: DesktopHalfMarker): Promise<void> {
  await fs.promises.writeFile(path.join(dir, PACKAGE_MARKER), JSON.stringify(marker, null, 2) + '\n')
}

/** The catalog entry a standalone plugin was installed from (`INSTALL_ORIGIN`). */
export interface InstallOrigin {
  catalogName: string
  repo: string
  /** The commit checked out. */
  sha: string
  /** The catalog pin it satisfies when that is not `sha` itself (an annotated tag's object). */
  pin?: string
}

/** Write (or, with no catalog entry, drop) a standalone plugin's install origin. A repository may ship
 *  a file of that name to pose as a catalog entry, so it never survives an install. A file already
 *  there goes first, so a link of that name is never written through. */
export async function writeInstallOrigin(dir: string, origin: InstallOrigin | null): Promise<void> {
  const file = path.join(dir, INSTALL_ORIGIN)

  await fs.promises.rm(file, { force: true })

  if (origin) {
    await fs.promises.writeFile(file, JSON.stringify(origin, null, 2) + '\n', { flag: 'wx' })
  }
}

/** *target* is a plain standalone folder whose `plugin.js` is byte for byte the one *sourceDir* would
 *  publish: an install of that same tree by a build that recorded no origin, which a catalog install
 *  adopts in place instead of asking for Force (that would replace the folder and what it keeps). */
export async function isAdoptableStandalone(target: string, sourceDir: string): Promise<boolean> {
  return (
    !(await isLink(target)) &&
    !(await fs.promises.lstat(path.join(target, PACKAGE_MARKER)).then(
      () => true,
      () => false
    )) &&
    (await sameFile(path.join(target, 'plugin.js'), path.join(sourceDir, 'plugin.js')))
  )
}

/** Where a package's desktop plugin lives, in the order every installer and
 *  the install probe read it (the gateway's `desktop_source` and
 *  `detect_components` agree): the package root when a `plugin.js` sits there,
 *  else its `desktop/` folder. */
const DESKTOP_SOURCE_DIRS = ['.', 'desktop'] as const

/** The folder that is `packageDir`'s desktop plugin, or `null`. */
export function desktopHalfSource(packageDir: string): null | string {
  for (const subdir of DESKTOP_SOURCE_DIRS) {
    try {
      if (fs.statSync(path.join(packageDir, subdir, 'plugin.js')).isFile()) {
        return path.join(packageDir, subdir)
      }
    } catch {
      // Not this layout.
    }
  }

  return null
}

/** `desktopHalfSource` with the entry's stat. A candidate the app may not stat
 *  ends the search: falling through to the other layout would copy a half the
 *  installer would not have picked. */
async function desktopHalfEntry(
  packageDir: string,
  packageName: string
): Promise<null | { sourceDir: string; stat: fs.Stats }> {
  for (const subdir of DESKTOP_SOURCE_DIRS) {
    const sourceDir = path.join(packageDir, subdir)

    try {
      const stat = await fs.promises.stat(path.join(sourceDir, 'plugin.js'))

      if (stat.isFile()) {
        return { sourceDir, stat }
      }
    } catch (error) {
      if (!isMissing(error)) {
        console.warn(`[desktop-plugins] cannot read ${packageName}: ${String(error)}`)

        return null
      }
    }
  }

  return null
}

/** A root-layout half publishes the package root, never its clone's `.git` or
 *  the agent half's `__pycache__` (the gateway's `ROOT_LAYOUT_SKIP`). */
const ROOT_LAYOUT_SKIP = new Set(['.git', '__pycache__'])

export const rootLayoutFilter = (src: string) => !ROOT_LAYOUT_SKIP.has(path.basename(src))

/** Copy one unified package's desktop half into the app root as
 *  `<appRoot>/<packageName>/`, stamping the marker: its `desktop/` folder, or
 *  the package root (minus `ROOT_LAYOUT_SKIP`) when `plugin.js` sits at the root, as the
 *  installers publish a root-layout repository. Skips when the root copy is
 *  already current for this source; replaces it when the source is newer.
 *  Returns the target path when a copy (or an adoption) happened. */
export async function materializeDesktopHalf(
  packageDir: string,
  appRoot: string,
  packageName = path.basename(packageDir),
  options: { claim?: boolean; homes?: string[] } = {}
): Promise<null | string> {
  assertPackageName(packageName)
  const home = path.dirname(path.dirname(packageDir))
  const found = await desktopHalfEntry(packageDir, packageName)

  if (!found) {
    return null
  }

  const { sourceDir, stat } = found
  const entry = path.join(sourceDir, 'plugin.js')
  const rootLayout = sourceDir === path.join(packageDir, '.')

  const target = path.join(appRoot, packageName)
  const existing = await readDesktopHalfMarker(target, options.homes ?? [home])

  if (
    !options.claim &&
    existing?.owner &&
    (existing.owner.kind === 'remote' ||
      (existing.owner.home && path.resolve(existing.owner.home) !== path.resolve(home)))
  ) {
    return null
  }

  const linked = (await fs.promises.lstat(packageDir)).isSymbolicLink()
  // A link at `<appRoot>/<name>` is never a copy this pass may keep or stamp: a marker-less one is
  // the user's own linked plugin, and one carrying a marker is an earlier copy of a linked checkout
  // that kept the link instead of the files, whose marker sits inside that checkout.
  const targetIsLink = await isLink(target)

  if (targetIsLink && !existing) {
    return null
  }

  const marker: DesktopHalfMarker = {
    package: packageName,
    owner: { kind: 'local', home },
    source: sourceDir,
    sourceMtimeMs: stat.mtimeMs,
    ...(linked ? { linked } : {}),
    ...(await packageOrigin(packageDir))
  }

  if (fs.existsSync(target)) {
    if (!existing) {
      // A marker-less folder carrying the entry point is either a standalone
      // plugin the user installed on purpose (never touch it) or a desktop half
      // this app copied out before it stamped markers — `installDesktopPluginFromGit`
      // published without one, which left the Plugins page waiting on "copying…"
      // beside a second, already-enabled row, forever, because this function
      // then refused the folder on every pass.
      //
      // Identical entry points tell the two apart: our own copy of this
      // package's half still matches it byte for byte, so adopting it is a
      // no-op on disk — stamp the marker in place and the row pairs, with the
      // opt-in posture a marker implies. Anything that differs is the user's
      // and is left exactly as it was (#112450). A marker-less folder with no
      // entry point is an interrupted copy (the marker is written last) and is
      // replaced as before.
      if (fs.existsSync(path.join(target, 'plugin.js'))) {
        if (await sameFile(path.join(target, 'plugin.js'), entry)) {
          await writeDesktopHalfMarker(target, marker)

          return target
        }

        return null
      }
    }

    // An installed package re-copies when its source is newer. A linked dev
    // checkout compares bytes: mtime alone misses a `cp -p` / `git stash pop`
    // that lands an older timestamp, and the copy would stay stale silently.
    if (
      existing &&
      (!options.claim || (existing.owner?.kind === 'local' && existing.owner.home === home)) &&
      !targetIsLink &&
      existing.source === sourceDir &&
      Boolean(existing.linked) === linked &&
      (linked ? await sameFile(path.join(target, 'plugin.js'), entry) : existing.sourceMtimeMs >= stat.mtimeMs)
    ) {
      return null
    }
  }

  // A package folder symlinked in by hand is the user's own development checkout and its desktop/
  // folder is copied as it stands. An installed package is checked like a fresh clone (a link inside
  // it publishes host files), and so is a root-layout half, linked or not: it publishes the whole
  // package root, agent payload included.
  await publishDesktopTree(
    { dir: sourceDir, plainWithin: linked && !rootLayout ? null : packageDir },
    target,
    staged => writeDesktopHalfMarker(staged, marker),
    rootLayout ? rootLayoutFilter : undefined
  )

  return target
}

/** The whole published folder (the Webapp's host-side install applies the same cap); the loader reads
 *  at most a 16 MB `plugin.js` from it. */
const DESKTOP_TREE_MAX_BYTES = 64 * 1024 * 1024

/** What `publishDesktopTree` copies. `plainWithin` names the clone or installed package the tree must
 *  stay inside as plain files and folders; `null` only for a development checkout the user linked in. */
export interface DesktopTreeSource {
  dir: string
  plainWithin: null | string
}

/** Refuse a desktop tree that reaches outside its package or is too big to copy. A symlink anywhere on
 *  the way to it, or inside it, would publish whatever it points at on this machine (or a dangling link
 *  into a deleted clone) as part of the plugin, so the tree must be plain files and folders. */
async function assertPlainDesktopTree(
  root: string,
  sourceDir: string,
  filter: (src: string) => boolean = () => true
): Promise<void> {
  // Each folder from `root` down to `sourceDir` must be a real folder. Checked per folder, not by
  // comparing realpaths: a case-insensitive filesystem resolves `desktop` to an on-disk `Desktop`.
  let walked = root

  for (const part of path.relative(root, sourceDir).split(path.sep).filter(Boolean)) {
    walked = path.join(walked, part)

    if ((await fs.promises.lstat(walked)).isSymbolicLink()) {
      throw new Error('The desktop plugin folder is a symbolic link; it is not installed.')
    }
  }

  let total = 0
  const pending = [sourceDir]

  while (pending.length > 0) {
    const dir = pending.pop()!

    for (const entry of await fs.promises.readdir(dir, { withFileTypes: true })) {
      const full = path.join(dir, entry.name)

      // What the copy leaves out (a root-layout half's `.git`, `__pycache__`) is not published.
      if (!filter(full)) {
        continue
      }

      if (entry.isSymbolicLink()) {
        throw new Error(
          `The desktop plugin contains a symbolic link (${path.relative(sourceDir, full)}); it is not installed.`
        )
      }

      if (entry.isDirectory()) {
        pending.push(full)
      } else {
        total += (await fs.promises.lstat(full)).size

        if (total > DESKTOP_TREE_MAX_BYTES) {
          throw new Error(`The desktop plugin is larger than ${DESKTOP_TREE_MAX_BYTES / (1024 * 1024)} MB.`)
        }
      }
    }
  }
}

/** Copy `source.dir` to `target` through a staging sibling (`<parent>/.<name>.staging-*`)
 *  and rename the finished tree into place. Every route that publishes a desktop tree (git install,
 *  package reconcile) comes through here, so the plain-tree check runs once for all of them, before
 *  anything is staged. `finalize` runs on the staged tree before publication, so a marker is never
 *  missing from a published folder.
 *  Directory replacement is not atomic on every platform Electron supports, but
 *  the complete copy exists before the old one is removed, so a failure leaves
 *  either the old folder or none — never a partial, marker-less one that a
 *  later pass would mistake for a manual install (#112450). */
export async function publishDesktopTree(
  source: DesktopTreeSource,
  target: string,
  finalize?: (staged: string) => Promise<void>,
  filter?: (src: string) => boolean
): Promise<void> {
  if (source.plainWithin !== null) {
    await assertPlainDesktopTree(source.plainWithin, source.dir, filter)
  }

  const parent = path.dirname(target)
  const name = path.basename(target)

  await fs.promises.mkdir(parent, { recursive: true })
  const stagingRoot = await fs.promises.mkdtemp(path.join(parent, `.${name}.staging-`))
  const staged = path.join(stagingRoot, name)

  try {
    // From the resolved folder: `cp` keeps a source that is itself a link (a dev checkout linked into
    // `plugins/`) as a link, so the published "copy" was the checkout and the marker landed in it.
    await fs.promises.cp(await fs.promises.realpath(source.dir), staged, { filter, force: true, recursive: true })
    await finalize?.(staged)
    // rename() refuses to replace a non-empty directory, so the old copy goes first.
    await fs.promises.rm(target, { force: true, recursive: true })
    await fs.promises.rename(staged, target)
  } finally {
    await fs.promises.rm(stagingRoot, { force: true, recursive: true })
  }
}

async function isLink(target: string): Promise<boolean> {
  try {
    return (await fs.promises.lstat(target)).isSymbolicLink()
  } catch {
    return false
  }
}

function isMissing(error: unknown): boolean {
  const code = (error as NodeJS.ErrnoException | null)?.code

  return code === 'ENOENT' || code === 'ENOTDIR'
}

/** `true` only when the package's `desktop/plugin.js` is genuinely gone. A
 *  source the app is not ALLOWED to stat (Windows ACL EPERM, a mode-000 folder)
 *  is not an uninstall — pruning its root copy would silently drop the pane. */
async function sourceGone(name: string, entry: string): Promise<boolean> {
  try {
    await fs.promises.stat(entry)

    return false
  } catch (error) {
    if (isMissing(error)) {
      return true
    }

    console.warn(`[desktop-plugins] keeping desktop half of unreadable package ${name}: ${String(error)}`)

    return false
  }
}

/** Walk every local home's `plugins/` root and materialize each package's
 *  desktop half. First home wins for a name that appears in several profiles
 *  (the default home is first). Also drops root copies whose source package
 *  is gone — an uninstalled agent package must not leave a ghost pane.
 *  Launched profiles' homes are skipped: a sandbox could otherwise write a
 *  `plugin.js` there and have it copied into this app's renderer. */
export async function reconcileUnifiedDesktopHalves(
  hermesHome: string,
  appRoot: string,
  isLaunched: LaunchedProfilePredicate = NOT_LAUNCHED
): Promise<string[]> {
  return (await reconcileDesktopHalvesReport(hermesHome, appRoot, isLaunched)).published
}

/** A package whose desktop half this pass did not publish, and why (the plain-tree check, an unreadable folder). */
export interface RefusedDesktopHalf {
  name: string
  reason: string
}

/** `published`: the root copies written or pruned. `refused`: packages whose desktop half was not published. */
export interface DesktopReconcileReport {
  published: string[]
  refused: RefusedDesktopHalf[]
  conflicts: { name: string; owner: DesktopHalfOwner; localSource: string; linked: boolean }[]
  unknownOwners: string[]
}

/** `reconcileUnifiedDesktopHalves`, also naming each package it refused, so an install that just put one
 *  down can report its desktop half as failed instead of done. */
export function reconcileDesktopHalvesReport(
  hermesHome: string,
  appRoot: string,
  isLaunched: LaunchedProfilePredicate = NOT_LAUNCHED
): Promise<DesktopReconcileReport> {
  return withDesktopPluginsRoot(appRoot, () => reconcilePass(hermesHome, appRoot, isLaunched))
}

function assertPackageName(name: string): void {
  if (
    !name ||
    name.startsWith('.') ||
    name.endsWith('.') ||
    /[/\\:]/.test(name) ||
    [...name].some(char => char.charCodeAt(0) < 32) ||
    name.trim() !== name ||
    [...name].length > 128
  ) {
    throw new Error(`Invalid desktop package name: ${name}`)
  }
}

export function claimDesktopHalf(
  hermesHome: string,
  appRoot: string,
  name: string,
  isLaunched: LaunchedProfilePredicate = NOT_LAUNCHED
): Promise<DesktopReconcileReport> {
  return withDesktopPluginsRoot(appRoot, async () => {
    assertPackageName(name)

    const homes = await localHomes(hermesHome, isLaunched)

    for (const home of homes) {
      const pkg = path.join(home, 'plugins', name)

      if (desktopHalfSource(pkg)) {
        const published = await materializeDesktopHalf(pkg, appRoot, name, { claim: true, homes })
        const report = await reconcilePass(hermesHome, appRoot, isLaunched)
        const owner = (await readDesktopHalfMarker(path.join(appRoot, name), homes))?.owner

        if (owner?.kind !== 'local' || owner.home !== home) {
          report.refused.push({ name, reason: 'Desktop half ownership could not be claimed from the local package.' })
        }

        if (published) {
          report.published.unshift(published)
        }

        return report
      }
    }

    const report = await reconcilePass(hermesHome, appRoot, isLaunched)
    report.refused.push({ name, reason: 'No local desktop half source was found.' })

    return report
  })
}

export function releaseDesktopHalf(
  hermesHome: string,
  appRoot: string,
  name: string,
  owner: DesktopHalfOwner,
  isLaunched: LaunchedProfilePredicate = NOT_LAUNCHED
): Promise<DesktopReconcileReport> {
  return withDesktopPluginsRoot(appRoot, async () => {
    assertPackageName(name)
    const dir = path.join(appRoot, name)
    const marker = await readDesktopHalfMarker(dir, await localHomes(hermesHome, isLaunched))
    const current = marker?.owner

    const matches =
      current?.kind === 'local' && owner.kind === 'local'
        ? current.home === owner.home
        : current?.kind === 'remote' &&
          owner.kind === 'remote' &&
          (current.backend === 'legacy' || current.backend === owner.backend)

    if (!matches) {
      return { published: [], refused: [], conflicts: [], unknownOwners: [] }
    }

    await fs.promises.rm(dir, { force: true, recursive: true })
    const report = await reconcilePass(hermesHome, appRoot, isLaunched)

    if (!report.published.includes(dir)) {
      report.published.unshift(dir)
    }

    return report
  })
}

async function reconcilePass(
  hermesHome: string,
  appRoot: string,
  isLaunched: LaunchedProfilePredicate
): Promise<DesktopReconcileReport> {
  const touched: string[] = []
  const refused: RefusedDesktopHalf[] = []
  const seen = new Set<string>()
  const conflicts: DesktopReconcileReport['conflicts'] = []
  const unknownOwners: string[] = []
  const homes = await localHomes(hermesHome, isLaunched)

  for (const home of homes) {
    const pluginsRoot = path.join(home, 'plugins')

    for (const name of await listDirs(pluginsRoot, true)) {
      if (seen.has(name)) {
        continue
      }

      let result: null | string

      try {
        const packageDir = path.join(pluginsRoot, name)
        const source = desktopHalfSource(packageDir)
        const marker = await readDesktopHalfMarker(path.join(appRoot, name), homes)

        if (marker?.owner?.kind === 'local' && !marker.owner.home && !unknownOwners.includes(name)) {
          unknownOwners.push(name)
        }

        if (
          source &&
          marker?.owner?.kind === 'remote' &&
          !(await sameFile(path.join(source, 'plugin.js'), path.join(appRoot, name, 'plugin.js')))
        ) {
          conflicts.push({
            name,
            owner: marker.owner,
            localSource: source,
            linked: (await fs.promises.lstat(packageDir)).isSymbolicLink()
          })
        }

        result = await materializeDesktopHalf(packageDir, appRoot, name, { homes })
      } catch (error) {
        // One package the app cannot read (Windows ACL EPERM on lstat/copy, a
        // mode-000 folder) must not reject the whole reconcile — the root would
        // never resolve and EVERY desktop plugin would silently stop loading.
        // A desktop half refused by the plain-tree check lands here too.
        console.warn(`[desktop-plugins] skipping package ${name}: ${String(error)}`)
        refused.push({ name, reason: error instanceof Error ? error.message : String(error) })

        continue
      }

      if (result || desktopHalfSource(path.join(pluginsRoot, name))) {
        seen.add(name)
      }

      if (result) {
        touched.push(result)
      }
    }
  }

  // Links count too: a marker read through one is an earlier copy of a linked checkout that kept the
  // link, and `rm` drops only the link, never the folder it points at.
  for (const name of await listDirs(appRoot, true)) {
    const dir = path.join(appRoot, name)
    const marker = await readDesktopHalfMarker(dir, homes)

    if (marker?.owner?.kind === 'local' && !marker.owner.home && !unknownOwners.includes(name)) {
      unknownOwners.push(name)
    }

    if (marker && marker.owner?.kind !== 'remote' && (await sourceGone(name, path.join(marker.source, 'plugin.js')))) {
      await fs.promises.rm(dir, { force: true, recursive: true })
      touched.push(dir)
    }
  }

  // A same-named package in a later home that did publish owns the root copy; its refused twin is moot.
  return { published: touched, refused: refused.filter(entry => !seen.has(entry.name)), conflicts, unknownOwners }
}
