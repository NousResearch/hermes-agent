/**
 * Profile share: export/import a profile as a portable bundle.
 *
 * The archive is the CLI's own `hermes profile export` tar.gz (config, skills,
 * SOUL.md, cron — credentials always excluded), plus one desktop-only file at
 * the root: `desktop.json`, the appearance/interface overlay (skin + mode,
 * any user-theme definitions the skin needs, the profile rail color, and the
 * layout tree). A CLI import of the same archive simply carries the file
 * along; the desktop import applies it so the receiving user gets the whole
 * look — theme, layout, skills — as a ready-to-use profile.
 *
 * An export is streamed from the machine that owns the profile and saved on this
 * one (`hermesDesktop.profile.downloadArchive`), so no gateway sees a path picked
 * here. An import still names a path the backend reads, which needs a backend on
 * this machine.
 */

import { isLayoutNode, normalize } from '@/components/pane-shell/tree/model'
import { $layoutTree, markActivePreset, persistTree } from '@/components/pane-shell/tree/store'
import { getApiRequestConnection, importProfileArchive } from '@/hermes'
import { translateNow } from '@/i18n'
import { UnsupportedProfileExportRouteError } from '@/lib/browser-profile'
import { dropBrowserProfilePrefs } from '@/lib/browser-profile-prefs'
import { BrowserApiError } from '@/lib/browser-transport'
import { exportedSkin, modePref, skinPref, type ThemeMode } from '@/themes/context'
import { BUILTIN_THEMES } from '@/themes/presets'
import type { DesktopTheme } from '@/themes/types'
import { $userThemes, installUserTheme, resolveTheme } from '@/themes/user-themes'
import type { ProfileDesktopOverlay } from '@/types/hermes'

import { dismissNotification, notify, notifyError } from './notifications'
import {
  $activeGatewayProfile,
  $profileColors,
  freshSessionServed,
  normalizeProfileKey,
  refreshActiveProfile,
  selectProfile,
  setProfileColor
} from './profile'

/** Filename of the overlay inside the archive (profile root). */
export const DESKTOP_OVERLAY_FILENAME = 'desktop.json'

const OVERLAY_VERSION = 1

/**
 * Snapshot the desktop appearance/interface for `profile` into the overlay.
 * The layout tree is global (one window layout, not per-profile) — it rides
 * along so the receiver can opt into the sender's whole interface.
 */
export function buildDesktopOverlay(profile: string, connectionId?: null | string): ProfileDesktopOverlay {
  const key = normalizeProfileKey(profile)
  const skin = exportedSkin(key, connectionId)
  const mode = modePref.resolve(key)

  // Bundle the full definition of any non-built-in theme the skin points at,
  // so the receiver's picker can resolve it. Built-ins resolve by name.
  const themes: Record<string, unknown> = {}
  const userTheme = BUILTIN_THEMES[skin] ? undefined : $userThemes.get()[skin]

  if (userTheme) {
    themes[userTheme.name] = userTheme
  }

  return {
    version: OVERLAY_VERSION,
    skin,
    mode,
    ...(Object.keys(themes).length ? { themes } : {}),
    profileColor: $profileColors.get()[key] ?? null,
    layoutTree: $layoutTree.get()
  }
}

const isThemeMode = (value: unknown): value is ThemeMode => value === 'light' || value === 'dark' || value === 'system'

/**
 * Apply an imported overlay: install bundled themes, assign the new profile's
 * skin + mode + rail color, and (when present) adopt the sender's layout tree.
 * Every step is independent and best-effort — a malformed half never blocks
 * the rest, and a missing overlay is a plain CLI-exported archive (no-op).
 */
export function applyDesktopOverlay(profile: string, overlay: null | ProfileDesktopOverlay | undefined): void {
  if (!overlay || typeof overlay !== 'object') {
    return
  }

  const key = normalizeProfileKey(profile)

  // 1. Bundled theme definitions. installUserTheme validates shape and refuses
  //    built-in collisions; a bad entry just doesn't install.
  for (const theme of Object.values(overlay.themes ?? {})) {
    try {
      installUserTheme(theme as DesktopTheme)
    } catch {
      // Invalid/colliding theme — the skin assignment below falls back.
    }
  }

  // 2. Appearance assignment for the new profile. Only assign a skin that
  //    actually resolves so the pref never points at nothing.
  if (typeof overlay.skin === 'string' && resolveTheme(overlay.skin)) {
    skinPref.assign(key, overlay.skin)
  }

  if (isThemeMode(overlay.mode)) {
    modePref.assign(key, overlay.mode)
  }

  // 3. Rail color.
  if (typeof overlay.profileColor === 'string' && overlay.profileColor) {
    setProfileColor(key, overlay.profileColor)
  }

  // 4. Layout tree — global by design (one window layout). Normalize through
  //    the same canonicalizer the boot load uses; a null result means the
  //    tree was junk, so the current layout stays.
  if (overlay.layoutTree != null && isLayoutNode(overlay.layoutTree)) {
    const tree = normalize(overlay.layoutTree)

    if (tree) {
      $layoutTree.set(tree)
      persistTree()
      markActivePreset('custom')
    }
  }
}

interface ImportedProfile {
  /** Settings the import did not keep. */
  leftOut: string[]
  name: string
}

/** Import an archive and apply its desktop overlay. */
export async function importProfileBundle(archive: string, name?: string): Promise<ImportedProfile> {
  const result = await importProfileArchive(archive, name)
  // An import never lands on a live profile's name, so a folder or startup profile stored under
  // it was left by a profile deleted before delete dropped them.
  dropBrowserProfilePrefs(result.name)
  applyDesktopOverlay(result.name, result.desktop)

  return { leftOut: result.left_out ?? [], name: result.name }
}

/** The profile the export pickers should default to — the active one. */
export function activeProfileKey(): string {
  return normalizeProfileKey($activeGatewayProfile.get())
}

// ── Dialog-driven flows ──────────────────────────────────────────────────────
// One store function per user verb (⌘K row, rail button, and any future menu
// item all funnel here). Toasts via the shared notification store; strings via
// translateNow so the flows stay callable from non-React surfaces.

const ARCHIVE_FILTERS = [{ extensions: ['tar.gz', 'tgz'], name: 'Hermes profile' }]

// Older gateways without `/api/profiles/{name}/export/download` answer 405
// (from the SPA GET catch-all), a bare 404 Not Found, or an HTML SPA fallback.
// A 404 carrying a profile- or connection-specific detail is a real error.
function isUnsupportedDownloadRouteError(error: unknown): boolean {
  if (error instanceof UnsupportedProfileExportRouteError) {
    return true
  }

  if (!(error instanceof BrowserApiError)) {
    return false
  }

  if (error.status === 405) {
    return true
  }

  if (error.status !== 404) {
    return false
  }

  try {
    const parsed = JSON.parse(error.body) as { detail?: unknown }

    return typeof parsed.detail === 'string' && parsed.detail.trim().toLowerCase() === 'not found'
  } catch {
    return true
  }
}

/** Save an archive of `profile` (default: the active one) on this computer, from the connection that
 *  owns it (default: the active one). Returns where it went, or null when cancelled or failed. */
export async function runExportProfileFlow(
  profile?: string,
  options?: { connectionId?: null | string }
): Promise<null | string> {
  const target = normalizeProfileKey(profile ?? activeProfileKey())
  const download = window.hermesDesktop?.profile?.downloadArchive

  if (!download) {
    notifyError(new Error(translateNow('profiles.exportNeedsHost', target)), translateNow('profiles.failedExport'), {
      durationMs: 0
    })

    return null
  }

  // Staging a large agent takes minutes; without this nothing on screen says it is still going.
  const progress = notify({ durationMs: 0, message: target, title: translateNow('preview.reportExport.exporting') })

  try {
    const connectionId = options?.connectionId || getApiRequestConnection()

    const saved = await download(target, {
      connectionId,
      extraFiles: { [DESKTOP_OVERLAY_FILENAME]: JSON.stringify(buildDesktopOverlay(target, connectionId), null, 2) },
      title: translateNow('profiles.exportProfile')
    })

    if (!saved) {
      return null
    }

    const savedAs = saved.path ?? saved.filename
    notify({ kind: 'success', title: translateNow('profiles.exported'), message: savedAs })

    return savedAs
  } catch (error) {
    notifyError(
      isUnsupportedDownloadRouteError(error) ? new Error(translateNow('profiles.exportNeedsHost', target)) : error,
      translateNow('profiles.failedExport'),
      { durationMs: 0 }
    )

    return null
  } finally {
    dismissNotification(progress)
  }
}

/** Pick an archive and import it as a new profile; lands the user in it on a
 *  fresh chat. Returns the new profile name, or null when cancelled/failed. */
export async function runImportProfileFlow(): Promise<null | string> {
  // In the browser, selectPaths also uploads the picked file: it rejects over the
  // 16 MiB attachment cap or on a failed upload. The notice is this flow's job,
  // so the picker sits inside the same catch. Cancelling resolves empty instead.
  try {
    const paths = await window.hermesDesktop?.selectPaths?.({
      title: translateNow('profiles.importProfile'),
      multiple: false,
      filters: ARCHIVE_FILTERS
    })

    const archive = paths?.[0]

    if (!archive) {
      return null
    }

    const { leftOut, name } = await importProfileBundle(archive)
    notify({ kind: 'success', title: translateNow('profiles.imported'), message: name })
    // Same landing as CreateProfileDialog's onCreated: refresh the list, then
    // switch into the new profile on a fresh chat.
    await refreshActiveProfile()
    selectProfile(name)

    if (leftOut.length) {
      // Opening the fresh chat clears ordinary notices. This one names what the user has to set again,
      // so it comes after that and does not time out.
      await freshSessionServed()
      notify({
        durationMs: 0,
        kind: 'info',
        message: leftOut.join(', '),
        title: translateNow('profiles.importLeftOut')
      })
    }

    return name
  } catch (error) {
    notifyError(error, translateNow('profiles.failedImport'), { durationMs: 0 })

    return null
  }
}
