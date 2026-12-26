// Read the local display skin without asking the active gateway. This is used
// at renderer boot so a Desktop window can still paint its configured local
// skin when its primary connection is a remote gateway that is offline.
import fs from 'node:fs'
import path from 'node:path'

import type { HermesSkin, SkinColors } from '@hermes/shared/skin'
import { load as loadYaml } from 'js-yaml'

import { PROFILE_ID_ARG_RE } from '../../shared/src/profile-id'

const SKIN_FILE_NAME_RE = /^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}$/
const MAX_CONFIG_BYTES = 1_000_000
const MAX_SKIN_BYTES = 256_000

// Custom skin files are overlays in hermes_cli/skin_engine.py. Keep this in
// step with its default `colors` block so a partial local skin paints exactly
// like the resolved gateway payload when Desktop starts offline.
const DEFAULT_SKIN_COLORS: SkinColors = {
  banner_border: '#CD7F32',
  banner_title: '#FFD700',
  banner_accent: '#FFBF00',
  banner_dim: '#B8860B',
  banner_text: '#FFF8DC',
  ui_accent: '#FFBF00',
  ui_label: '#DAA520',
  ui_ok: '#4caf50',
  ui_error: '#ef5350',
  ui_warn: '#ffa726',
  prompt: '#FFF8DC',
  input_rule: '#CD7F32',
  response_border: '#FFD700',
  status_bar_bg: '#1a1a2e',
  status_bar_text: '#C0C0C0',
  status_bar_strong: '#FFD700',
  status_bar_dim: '#8A7A4A',
  status_bar_good: '#8FBC8F',
  status_bar_warn: '#FFD700',
  status_bar_bad: '#FF8C00',
  status_bar_critical: '#FF6B6B',
  session_label: '#DAA520',
  session_border: '#8B8682',
  completion_menu_bg: '#1a1a2e',
  completion_menu_current_bg: '#333355',
  selection_bg: '#3a3a55',
  shell_dollar: '#4dabf7',
  voice_status_bg: '#1a1a2e'
}

type UnknownRecord = Record<string, unknown>

const isRecord = (value: unknown): value is UnknownRecord =>
  Boolean(value) && typeof value === 'object' && !Array.isArray(value)

const readText = (filePath: string, maxBytes: number): string | null => {
  try {
    const stat = fs.statSync(filePath)

    if (!stat.isFile() || stat.size > maxBytes) {
      return null
    }

    return fs.readFileSync(filePath, 'utf8')
  } catch {
    return null
  }
}

const parseRecord = (source: string | null): UnknownRecord | null => {
  if (!source) {
    return null
  }

  try {
    const parsed = loadYaml(source)

    return isRecord(parsed) ? parsed : null
  } catch {
    return null
  }
}

/** Read a profile home's `config.yaml`: an absent file is a stable, cacheable
 *  "no config"; any other read failure (EBUSY, EACCES, a sharing violation on
 *  Windows) is transient and must not be memoized as if the config were absent. */
const readConfigRecord = (home: string): { record: UnknownRecord | null; unreadable: boolean } => {
  const filePath = path.join(home, 'config.yaml')

  try {
    const stat = fs.statSync(filePath)

    if (!stat.isFile() || stat.size > MAX_CONFIG_BYTES) {
      return { record: null, unreadable: false }
    }

    return { record: parseRecord(fs.readFileSync(filePath, 'utf8')), unreadable: false }
  } catch (error) {
    return { record: null, unreadable: (error as NodeJS.ErrnoException)?.code !== 'ENOENT' }
  }
}

const MAX_CUSTOM_CSS_CHARS = 32_768

const text = (value: unknown): string | null => {
  if (typeof value !== 'string') {
    return null
  }

  const trimmed = value.trim()

  return trimmed && trimmed.length <= 128 ? trimmed : null
}

const customCssText = (value: unknown): string | undefined => {
  if (typeof value !== 'string') {
    return undefined
  }

  const trimmed = value.trim()

  return trimmed ? trimmed.slice(0, MAX_CUSTOM_CSS_CHARS) : undefined
}

const stringMap = (value: unknown): SkinColors | undefined => {
  if (!isRecord(value)) {
    return undefined
  }

  const entries: SkinColors = {}

  for (const [key, entry] of Object.entries(value)) {
    if (key.length <= 128 && typeof entry === 'string' && entry.length <= 1_024) {
      entries[key] = entry
    }
  }

  return entries
}

/** The profile key mirrors `hermes --profile <name>` and is safe for a path. */
export function localSkinProfileKey(profile: null | string | undefined): string {
  const name = typeof profile === 'string' ? profile.trim() : ''

  return name && name !== 'default' && PROFILE_ID_ARG_RE.test(name) ? name : 'default'
}

/** The profile home mirrors `hermes --profile <name>`: `<root>/profiles/<name>`. */
export function localSkinHome(hermesHome: string, profile: null | string): string {
  const name = localSkinProfileKey(profile)

  return name === 'default' ? hermesHome : path.join(hermesHome, 'profiles', name)
}

function skinFromFile(filePath: string, configuredName: string): HermesSkin | null {
  const parsed = parseRecord(readText(filePath, MAX_SKIN_BYTES))

  if (!parsed) {
    return null
  }

  const name = text(parsed.name) ?? configuredName
  const description = text(parsed.description)
  const colors = stringMap(parsed.colors)
  const darkColors = stringMap(parsed.dark_colors)
  const lightColors = stringMap(parsed.light_colors)
  const customCSS = customCssText(parsed.customCSS)

  return {
    name,
    ...(description ? { description } : {}),
    // The backend emits this skin after merging its base palette. Do the same
    // here because custom YAMLs are allowed to only override one token.
    colors: { ...DEFAULT_SKIN_COLORS, ...colors },
    ...(darkColors ? { dark_colors: darkColors } : {}),
    ...(lightColors ? { light_colors: lightColors } : {}),
    ...(customCSS ? { customCSS } : {})
  }
}

/** A profile home's `config.yaml` as a record; null when missing, too large or not a mapping. */
export function readLocalConfigRecord(home: string): UnknownRecord | null {
  return readConfigRecord(home).record
}

/** A display skin plus the YAML file it was read from (null for built-ins and refused links). */
interface LocalDisplaySkin {
  skin: HermesSkin | null
  skinPath: null | string
  /** The config exists but could not be read right now; the result is not cacheable. */
  unreadable?: boolean
}

function readLocalSkinDefinition(hermesHome: string, profile: null | string): LocalDisplaySkin {
  const home = localSkinHome(hermesHome, profile)
  const { record: config, unreadable } = readConfigRecord(home)
  const display = config && isRecord(config.display) ? config.display : null
  const configuredName = text(display?.skin)

  if (unreadable) {
    return { skin: null, skinPath: null, unreadable: true }
  }

  if (!configuredName || !SKIN_FILE_NAME_RE.test(configuredName)) {
    return { skin: null, skinPath: null }
  }

  // Built-ins do not have a local YAML file. The renderer already owns those
  // palettes, so the name alone is enough for the boot fallback.
  const skinsRoot = path.join(home, 'skins')
  const filePath = path.join(skinsRoot, `${configuredName}.yaml`)

  try {
    const realRoot = fs.realpathSync(skinsRoot)
    const realFile = fs.realpathSync(filePath)

    // Do not turn a symlink in skins/ into a generic file-reading bridge for
    // renderer code. Custom skins are direct children of the local skin root:
    if (path.dirname(realFile) !== realRoot) {
      return { skin: { name: configuredName }, skinPath: filePath }
    }
  } catch {
    return { skin: { name: configuredName }, skinPath: filePath }
  }

  return { skin: skinFromFile(filePath, configuredName) ?? { name: configuredName }, skinPath: filePath }
}

export function readLocalDisplaySkin(hermesHome: string, profile: null | string): HermesSkin | null {
  return readLocalSkinDefinition(hermesHome, profile).skin
}

/** The one small payload preload needs for a window's first theme paint. */
export interface LocalSkinPayload {
  profile: string
  skin: HermesSkin
}

export function readLocalSkinPayload(
  hermesHome: string,
  routedProfile: null | string | undefined,
  fallbackProfile: null | string | undefined
): LocalSkinPayload | null {
  const profile = localSkinProfileKey(routedProfile ?? fallbackProfile)
  const skin = readLocalDisplaySkin(hermesHome, profile)

  return skin ? { profile, skin } : null
}

/** A file's mtime, or null when it is missing / not a regular file. */
function fileMtimeMs(filePath: string): null | number {
  try {
    const stat = fs.statSync(filePath)

    return stat.isFile() ? stat.mtimeMs : null
  } catch {
    return null
  }
}

interface LocalSkinCacheEntry {
  configMtimeMs: null | number
  payload: LocalSkinPayload | null
  skinMtimeMs: null | number
  skinPath: null | string
}

/**
 * The boot payload reader every window's preload shares.
 *
 * Parsing the profile's `config.yaml` and skin YAML is synchronous main-thread
 * work, and every secondary window (session, HUD, Quick Entry, popout, pet
 * overlay, wake indicator) asked for the same files. Each profile home's
 * payload is memoized on (config mtime, skin path, skin mtime): a plain window
 * open costs two stats, and a write to either file invalidates the entry because
 * its mtime moves. The cache is keyed by profile home, so a window for another
 * profile never reads the previous profile's skin.
 */
export function createLocalSkinPayloadReader(
  hermesHome: string
): (routedProfile: null | string | undefined, fallbackProfile: null | string | undefined) => LocalSkinPayload | null {
  const cached = new Map<string, LocalSkinCacheEntry>()

  return (routedProfile, fallbackProfile) => {
    const profile = localSkinProfileKey(routedProfile ?? fallbackProfile)
    const home = localSkinHome(hermesHome, profile)
    const key = `${profile}\u0000${home}`
    const configMtimeMs = fileMtimeMs(path.join(home, 'config.yaml'))
    const entry = cached.get(key)

    if (
      entry &&
      entry.configMtimeMs === configMtimeMs &&
      (entry.skinPath === null || fileMtimeMs(entry.skinPath) === entry.skinMtimeMs)
    ) {
      return entry.payload
    }

    const { skin, skinPath, unreadable } = readLocalSkinDefinition(hermesHome, profile)
    const payload = skin ? { profile, skin } : null

    // A config that exists but failed to read (EBUSY, EACCES) is transient: a
    // later window open retries instead of serving this null from cache.
    if (unreadable) {
      return null
    }

    cached.set(key, {
      configMtimeMs,
      payload,
      skinMtimeMs: skinPath === null ? null : fileMtimeMs(skinPath),
      skinPath
    })

    return payload
  }
}
