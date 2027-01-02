// IPC surface for local filesystem operations the renderer's project/file
// surfaces use: directory reads, reveal/open in the OS file manager, plugin
// roots + git installs, rename/write/trash, and the plugin SDK's folder-scoped
// file door. Extracted from main.ts; path hardening, HERMES_HOME resolution,
// and the git binary stay injected.
import fs from 'node:fs'
import path from 'node:path'

import { app, BrowserWindow, dialog, ipcMain, shell } from 'electron'

import { PLUGIN_CATALOG_NAME_RE } from '../../shared/src/desktop-plugin-files'

import { realSaveTarget, writeTextFileSafe } from './atomic-text-write'
import { platformDefaultHermesHome } from './data-paths'
import {
  adoptDesktopHalf,
  DESKTOP_PLUGINS_DIR,
  ensureDir,
  migrateProfileScopedDesktopPlugins,
  reconcileDesktopHalvesReport,
  reconcileUnifiedDesktopHalves
} from './desktop-plugins-root'
import { DESKTOP_PROFILE_NAME_RE } from './desktop-profile'
import { readDirForIpc } from './fs-read-dir'
import { gitRootForIpc } from './git-root'
import { sensitiveFileBlockReason } from './hardening'
import { registerPluginFilesIpc } from './plugin-files-ipc'
import { renameTargetTaken } from './plugin-files-ops'

export interface FsIpcDeps {
  hermesHome: string
  /** A profile a plugin's launcher runs: its home never feeds the plugin root. */
  isLaunchedProfile: (profile: string) => boolean
  readActiveDesktopProfile: () => null | string
  expandUserPath: (value: string) => string
  resolveRequestedPathForIpc: (value: string, options: { baseDir?: string; purpose: string }) => string
  directoryExists: (value: string) => boolean | Promise<boolean>
  resolveGitBinary: () => Promise<string | null>
  /** Ready the Git this build carries, if any; false when there is none to run. */
  unpackGit?: () => Promise<boolean>
}

export function registerFsIpc({
  hermesHome,
  isLaunchedProfile,
  readActiveDesktopProfile,
  expandUserPath,
  resolveRequestedPathForIpc,
  directoryExists,
  resolveGitBinary,
  unpackGit
}: FsIpcDeps) {
  ipcMain.handle('hermes:fs:readDir', async (_event, dirPath) => readDirForIpc(dirPath))

  // `ctx.files`: a plugin's own data folder plus folders the user grants it.
  // The legacy `~/.hermes` stays protected beside the resolved and default homes.
  registerPluginFilesIpc({
    ipcMain,
    dialog,
    windowFor: event => BrowserWindow.fromWebContents(event.sender),
    // App windows only: preview guests and webviews never hear about grants.
    broadcastChange: change => {
      for (const window of BrowserWindow.getAllWindows()) {
        if (window.isDestroyed() || window.webContents.isDestroyed()) {
          continue
        }

        window.webContents.send('hermes:pluginFiles:changed', change)
      }
    },
    userDataDir: () => app.getPath('userData'),
    hermesHomes: () => [
      hermesHome,
      platformDefaultHermesHome(app.getPath('home')),
      path.join(app.getPath('home'), '.hermes')
    ],
    trashItem: target => shell.trashItem(target)
  })

  ipcMain.handle('hermes:fs:gitRoot', async (_event, startPath) => gitRootForIpc(startPath))

  // Reveal a path in the OS file manager (Finder / Explorer / Files).
  // `showItemInFolder` silently no-ops on a missing item, and a remote
  // backend's paths are missing here by construction — answer `false` so
  // the renderer can say so instead of reporting a click that showed nothing.
  ipcMain.handle('hermes:fs:reveal', async (_event, targetPath) => {
    const target = String(targetPath || '').trim()

    if (!target) {
      return false
    }

    try {
      // Existence is checked on the tilde-expanded path — the one the file
      // manager is shown — so `~/…` from the renderer is not a false miss.
      const local = expandUserPath(target)

      if (!fs.existsSync(local)) {
        return false
      }

      shell.showItemInFolder(local)

      return true
    } catch {
      return false
    }
  })

  // Whether `target` (relative paths resolved against `baseDir`) is an existing
  // file or folder, by that exact path. Terminal file links ask this on hover,
  // so it never reads content and never looks anywhere else for the name.
  ipcMain.handle('hermes:fs:pathKind', async (_event, target, baseDir) => {
    const raw = String(target || '').trim()

    if (!raw) {
      return null
    }

    try {
      const expanded = expandUserPath(raw)
      const base = baseDir ? expandUserPath(String(baseDir).trim()) : ''

      // A relative path with no known directory has no answer (never Electron's own cwd).
      if (!path.isAbsolute(expanded) && !path.isAbsolute(base)) {
        return null
      }

      let resolved = resolveRequestedPathForIpc(expanded, { baseDir: base || undefined, purpose: 'Path check' })

      // A hover never reaches another machine: a Windows share path stays plain text.
      if (process.platform === 'win32' && /^[\\/]{2}/.test(resolved)) {
        return null
      }

      // `link/..` is the parent of the link's target, not the link's own folder:
      // let the filesystem walk `..` segments instead of path.resolve.
      if (/(?:^|[\\/])\.\.(?:[\\/]|$)/.test(expanded)) {
        resolved = await fs.promises.realpath(path.isAbsolute(expanded) ? expanded : `${base}${path.sep}${expanded}`)
      }

      const stat = await fs.promises.stat(resolved)

      return stat.isDirectory() || stat.isFile()
        ? { kind: stat.isDirectory() ? 'directory' : 'file', path: resolved }
        : null
    } catch {
      return null
    }
  })

  // Open a DIRECTORY in the OS file manager, creating it first if needed. Unlike
  // `reveal` (which selects an existing item and silently no-ops on a missing
  // path — the "Open plugins folder" Windows bug), this is for the plugins door,
  // which often doesn't exist on first use. `shell.openPath` returns '' on
  // success or an error string; both mkdir + openPath failures are surfaced.
  ipcMain.handle('hermes:fs:openDir', async (_event, dirPath) => {
    const dir = String(dirPath || '').trim()

    if (!dir) {
      return { ok: false, error: 'no path' }
    }

    try {
      await fs.promises.mkdir(dir, { recursive: true })
      const error = await shell.openPath(path.normalize(dir))

      return error ? { ok: false, error } : { ok: true }
    } catch (error) {
      return { ok: false, error: error instanceof Error ? error.message : String(error) }
    }
  })

  // The LOCAL Desktop runtime-plugin root: `<HERMES_HOME>/desktop-plugins`,
  // resolved from the main-process HERMES_HOME (see resolveHermesHome) — NOT from
  // the connected backend. A remote backend reports its own `hermes_home` over
  // the gateway, which is a path on the REMOTE box; deriving the plugin dir from
  // it yields `undefined/desktop-plugins` (or a non-existent remote path) and the
  // on-disk plugin door silently breaks (#66899). Electron owns this resolution
  // so it stays valid in every connection mode. Created on demand, like openDir.
  // Profile-scoped roots (agent plugins, logs) live under profiles/<name>/ for a
  // named Desktop profile — they belong to THAT agent. 'default'/unset pins the
  // global root. The owner is renderer-supplied (in remote mode it comes from
  // the remote backend's session record), so only a profile NAME may reach the
  // join: anything else would escape profiles/ and be created + revealed.
  async function localPluginsRoot(dirName: string, owner?: unknown): Promise<string> {
    const named = typeof owner === 'string' ? owner.trim() : ''

    const profile =
      named && (named === 'default' || DESKTOP_PROFILE_NAME_RE.test(named)) ? named : readActiveDesktopProfile()

    const base = profile && profile !== 'default' ? path.join(hermesHome, 'profiles', profile) : hermesHome

    return ensureDir(path.join(base, dirName))
  }

  // The standalone desktop-plugin root is APP-level, never profile-scoped: a
  // desktop plugin extends this app, not an agent, so it must stay installed
  // and loaded whichever profile / gateway / machine the window is pointed at.
  // Earlier builds scoped it per profile; anything left in those folders is
  // moved up once so it does not silently vanish on a profile switch.
  async function desktopPluginsRoot(): Promise<string> {
    const root = await ensureDir(path.join(hermesHome, DESKTOP_PLUGINS_DIR))
    await migrateProfileScopedDesktopPlugins(hermesHome, root, isLaunchedProfile)
    await reconcileUnifiedDesktopHalves(hermesHome, root, isLaunchedProfile)

    return root
  }

  ipcMain.handle('hermes:fs:desktopPluginsRoot', async () => desktopPluginsRoot())

  // Re-run the unified-half reconcile on demand (after an agent-plugin install /
  // update / uninstall through the gateway) so the app-level copy tracks the
  // package without waiting for the next root resolution. Answers which
  // packages' halves it refused too, so the install dialog can say so.
  ipcMain.handle('hermes:fs:reconcileDesktopPlugins', async () => {
    const root = await ensureDir(path.join(hermesHome, DESKTOP_PLUGINS_DIR))

    return reconcileDesktopHalvesReport(hermesHome, root, isLaunchedProfile)
  })

  // "Use vX in the app": make the app's one copy of a package the desktop half from that agent's
  // installed package. The user's explicit pick; later reconciles keep following it.
  ipcMain.handle('hermes:fs:adoptDesktopHalf', async (_event, payload) => {
    const root = await ensureDir(path.join(hermesHome, DESKTOP_PLUGINS_DIR))

    return adoptDesktopHalf(
      hermesHome,
      root,
      String(payload?.profile ?? ''),
      String(payload?.name ?? ''),
      isLaunchedProfile
    )
  })

  // The LOCAL logs root (`<HERMES_HOME>/logs`, profile-aware) — the error
  // card's "Open Logs" action reveals agent.log/gateway.log without the user
  // knowing where HERMES_HOME lives. Same Electron-local resolution as the
  // plugin roots: valid in every connection mode, created on demand. The
  // caller names the profile that OWNS the failing session: a pooled backend
  // serves many profile homes, and the active Desktop profile is the launch
  // one, not the one whose agent.log holds the failure (#119080).
  ipcMain.handle('hermes:fs:logsRoot', async (_event, profile) => localPluginsRoot('logs', profile))

  ipcMain.handle('hermes:plugin:probe', async (_event, payload) => {
    const identifier = String(payload?.identifier || payload?.repo || '').trim()

    if (!identifier) {
      return { ok: false, error: 'identifier is required', agent: false, desktop: false, warnings: [] }
    }

    const { installedGit, probePluginRepo } = await import('./desktop-plugin-install')

    const probe = async () =>
      probePluginRepo(await installedGit(await resolveGitBinary()), identifier, {
        ref: typeof payload?.ref === 'string' ? payload.ref : undefined
      })

    const result = await probe()

    // Only for a source that cannot be read without Git: unpacking it can take minutes.
    return result.unavailable && (await unpackGit?.()) ? probe() : result
  })

  ipcMain.handle('hermes:plugin:installDesktop', async (_event, payload) => {
    const identifier = String(payload?.identifier || payload?.repo || '').trim()

    if (!identifier) {
      return { ok: false, error: 'identifier is required' }
    }

    const catalogName = typeof payload?.catalogName === 'string' ? payload.catalogName.trim() : ''
    const { installDesktopPluginFromGit, installedGit } = await import('./desktop-plugin-install')

    return installDesktopPluginFromGit(await installedGit(await resolveGitBinary()), identifier, await desktopPluginsRoot(), {
      force: Boolean(payload?.force),
      sha: typeof payload?.sha === 'string' ? payload.sha : undefined,
      // Recorded on disk as the plugin's catalog entry: only a name the catalog could carry.
      catalogName: PLUGIN_CATALOG_NAME_RE.test(catalogName) ? catalogName : undefined
    })
  })

  // Hermes on another machine says which commit of a plugin it has: this app's copy of the page follows it.
  ipcMain.handle('hermes:plugin:followDesktopHalf', async (_event, payload) => {
    const [name, source, sha, follower] = [payload?.package, payload?.source, payload?.sha, payload?.follower].map(
      value => (typeof value === 'string' ? value.trim() : '')
    )

    if (!name || !source || !sha || !follower) {
      return { status: 'skipped' }
    }

    const { installedGit } = await import('./desktop-plugin-install')
    const { followRemoteHalf } = await import('./desktop-plugin-follow')

    return followRemoteHalf(await installedGit(await resolveGitBinary()), path.join(hermesHome, DESKTOP_PLUGINS_DIR), {
      package: name,
      source,
      sha,
      follower
    })
  })

  // Uninstall a standalone desktop plugin by FOLDER NAME under the app-level
  // root. The renderer never passes a path; containment is re-checked inside.
  ipcMain.handle('hermes:plugin:removeDesktop', async (_event, payload) => {
    const { removeDesktopPlugin } = await import('./desktop-plugin-remove')

    return removeDesktopPlugin(path.join(hermesHome, DESKTOP_PLUGINS_DIR), payload?.name)
  })

  // Rename a file/folder in place. The renderer passes the existing path + a new
  // base name; the destination is resolved in the SAME parent dir so a rename can
  // never move the item elsewhere or traverse out. Rejects on a name collision.
  ipcMain.handle('hermes:fs:rename', async (_event, targetPath, newName) => {
    const src = String(targetPath || '').trim()
    const name = String(newName || '').trim()

    if (!src || !name || name === '.' || name === '..' || name.includes('/') || name.includes('\\')) {
      throw new Error('Invalid rename')
    }

    const dst = path.join(path.dirname(src), name)

    if (dst === src) {
      return { path: dst }
    }

    if (await renameTargetTaken(src, dst)) {
      throw new Error(`"${name}" already exists`)
    }

    await fs.promises.rename(src, dst)

    return { path: dst }
  })

  // Write a small UTF-8 text file (e.g. a project's IDEA.md at creation). The path
  // is hardened (resolveRequestedPathForIpc) and the parent must already exist —
  // this never creates directory trees or escapes the allowed roots, and content
  // is size-capped so it can't be abused as a bulk-write primitive.
  ipcMain.handle('hermes:fs:writeText', async (_event, filePath, content) => {
    const raw = String(filePath || '').trim()

    if (!raw) {
      throw new Error('Invalid path')
    }

    const text = String(content ?? '')

    if (Buffer.byteLength(text, 'utf8') > 8 * 1024 * 1024) {
      throw new Error('Content too large')
    }

    const resolved = resolveRequestedPathForIpc(expandUserPath(raw), { purpose: 'Write text file' })

    if (!(await directoryExists(path.dirname(resolved)))) {
      throw new Error('Parent directory does not exist')
    }

    // Staged in a temp file first, so a save onto a full disk keeps the old text
    // instead of emptying the file; then written in place, so hard links, ACLs
    // and xattrs survive. A symlink keeps its link; the real file is written.
    const target = await realSaveTarget(resolved)
    // The same names file reads refuse, on the name as asked for and on the file it lands on:
    // a link's target, or a new file's place under the real parent folder.
    const parent = await fs.promises.realpath(path.dirname(target)).catch(() => null)
    const landing = parent ? path.join(parent, path.basename(target)) : target
    const blocked = sensitiveFileBlockReason(resolved) ?? sensitiveFileBlockReason(landing)

    if (blocked) {
      throw Object.assign(new Error(`Write text file blocked for sensitive file: ${blocked}`), {
        code: 'sensitive-file'
      })
    }

    const existing = await fs.promises.stat(target).catch(() => null)

    if (existing && !existing.isFile()) {
      throw new Error(existing.isDirectory() ? 'Path points to a directory' : 'Only regular files can be written')
    }

    await writeTextFileSafe(target, text)

    return { path: resolved }
  })

  // Move a file/folder to the OS trash (recoverable) — the VS Code "Delete"
  // default. `shell.trashItem` routes to Finder/Explorer/Files trash per platform.
  ipcMain.handle('hermes:fs:trash', async (_event, targetPath) => {
    const target = String(targetPath || '').trim()

    if (!target) {
      throw new Error('Invalid delete')
    }

    await shell.trashItem(target)

    return true
  })
}
