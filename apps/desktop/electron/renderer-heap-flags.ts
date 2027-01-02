// Renderer heap ceiling + `desktop.electron_flags` for packaged launches (#77311).
//
// Chromium only forwards `--js-flags` to renderer processes when the BROWSER
// process has the switch on its own command line before `ready`. The
// `hermes desktop` launcher appends `desktop.electron_flags` to argv, but a
// packaged app started from its Start-menu / .desktop entry never runs that
// launcher, so the config key was dead there and the renderer had no heap
// ceiling at all. This module is pure (no Electron import) so the switch
// planning is vitest-able; main.ts applies the result via app.commandLine.

export interface DesktopLaunchConfig {
  electronFlags: string[]
  /** `desktop.ozone_platform_hint`; `auto` for unknown values, unset when the key is absent. */
  ozonePlatformHint?: 'auto' | 'wayland' | 'x11'
  rendererMaxOldSpaceMb: number
  /** `desktop.renderer_accessibility`; unset when the key is absent or unreadable. */
  rendererAccessibility?: boolean
  /** `desktop.ssh_path`: explicit Windows ssh client (#103288); unset when absent. */
  sshPath?: string
}

export interface PlannedSwitch {
  name: string
  value?: string
}

const unquote = (raw: string) => raw.trim().replace(/^(['"])(.*)\1$/, '$2')

// YAML comments run from a `#` at the start or after whitespace, outside quotes,
// to the end of the line. The comment Hermes' own writer keeps beside the
// documented opt-out must not make the reader drop it. Only a quote that
// starts the value or a flow-list element opens a quoted scalar, so the
// apostrophe in `C:\Users\O'Brien` is literal; inside one, `\"` (double)
// and `''` (single) are escapes, not the closing quote.
const stripComment = (raw: string) => {
  const flow = raw.trimStart().startsWith('[')
  const opensQuote = (before: string) => (flow ? /^\s*\[(.*,)?\s*$/.test(before) : !before.trim())
  let quote = ''

  for (let k = 0; k < raw.length; k += 1) {
    const ch = raw[k]

    if (quote) {
      const escaped = quote === '"' ? ch === '\\' : ch === "'" && raw[k + 1] === "'"

      if (escaped) {
        k += 1
      } else if (ch === quote) {
        quote = ''
      }
    } else if ((ch === '"' || ch === "'") && opensQuote(raw.slice(0, k))) {
      quote = ch
    } else if (ch === '#' && (k === 0 || /\s/.test(raw[k - 1]))) {
      return raw.slice(0, k).trimEnd()
    }
  }

  return raw
}

const takeWhile = (items: string[], keep: (item: string) => boolean) => {
  const end = items.findIndex(item => !keep(item))

  return end < 0 ? items : items.slice(0, end)
}

/** `electron_flags` as a flow list, one string, or the four-space `- ` items on the lines after the key. */
function readElectronFlags(value: string, following: string[]): string[] {
  if (value.startsWith('[') && value.endsWith(']')) {
    return value.slice(1, -1).split(',').map(unquote).filter(Boolean)
  }

  if (value) {
    return unquote(value).split(/\s+/).filter(Boolean)
  }

  return takeWhile(following, line => /^ {4}- /.test(line))
    .map(line => unquote(stripComment(line.slice('    - '.length))))
    .filter(Boolean)
}

/**
 * V8 flags every window gets unless the user sets the same flag. Left alone, V8 lets the
 * window's heap grow to several times what is in use before a full collection, and the
 * window keeps that memory afterwards. 50 starts one at about 1.5x what the last one kept.
 * It costs extra collection work while a reply streams. `--heap-growing-percent=0` in
 * `desktop.electron_flags` is V8's own behaviour.
 */
const DEFAULT_JS_FLAGS: readonly string[] = ['--heap-growing-percent=50']

/**
 * Read launch settings out of `config.yaml` text without a YAML parser
 * (the main bundle ships none). Deliberately narrow: a top-level `desktop:`
 * mapping with two-space-indented `electron_flags` (flow list, block list with
 * four-space `- ` items, or one string) and `renderer_max_old_space_mb`
 * (integer). Anything else keeps the defaults — a malformed config must never
 * block the launch — but a `desktop:` block that clearly MEANT to set one of
 * them and produced nothing warns once, because the failure is otherwise
 * invisible (the app just launches with no heap ceiling). The supported shape
 * is documented in `apps/docs/content/en/user-guide/desktop.md`.
 */
export function readDesktopLaunchConfig(yamlText: string): DesktopLaunchConfig {
  const out: DesktopLaunchConfig = { electronFlags: [], rendererMaxOldSpaceMb: 0 }
  const lines = String(yamlText ?? '').split(/\r?\n/)
  const start = lines.findIndex(line => /^desktop:\s*(#.*)?$/.test(line))

  if (start < 0) {
    return out
  }

  // The block's lines up to the next top-level key, without the blank and
  // comment-only lines YAML ignores wherever they sit.
  const blockLines = takeWhile(
    lines.slice(start + 1).filter(line => !/^\s*(#.*)?$/.test(line)),
    line => !/^\S/.test(line)
  )

  for (let i = 0; i < blockLines.length; i += 1) {
    const keyed = /^ {2}([a-z_]+):\s*(.*?)\s*$/.exec(blockLines[i])

    if (!keyed) {
      continue
    }

    const [, key, rawValue] = keyed
    const value = stripComment(rawValue)

    if (key === 'ssh_path') {
      // YAML double quotes escape backslashes ("C:\\Git\\usr\\bin\\ssh.exe");
      // plain and single-quoted scalars keep them literally.
      const doubleQuoted = /^"(.*)"$/.exec(value)
      const sshPath = doubleQuoted ? doubleQuoted[1].replace(/\\\\/g, '\\') : unquote(value)

      if (sshPath) {
        out.sshPath = sshPath
      }
    } else if (key === 'ozone_platform_hint') {
      const hint = unquote(value).toLowerCase()

      out.ozonePlatformHint = hint === 'x11' || hint === 'wayland' ? hint : 'auto'
    } else if (key === 'renderer_accessibility') {
      const word = unquote(value).toLowerCase()

      if (['0', 'false', 'no', 'off', 'disabled'].includes(word)) {
        out.rendererAccessibility = false
      } else if (['1', 'true', 'yes', 'on', 'enabled'].includes(word)) {
        out.rendererAccessibility = true
      }
    } else if (key === 'renderer_max_old_space_mb') {
      const mb = Number.parseInt(unquote(value), 10)
      out.rendererMaxOldSpaceMb = Number.isFinite(mb) && mb > 0 ? mb : 0
    } else if (key === 'electron_flags') {
      out.electronFlags = readElectronFlags(value, blockLines.slice(i + 1))
    }
  }

  if (out.electronFlags.length === 0 && out.rendererMaxOldSpaceMb === 0) {
    // The parser is a deliberate subset, so a valid-YAML-but-unsupported shape
    // (any indentation other than two-space keys / four-space `- ` items)
    // yields nothing at all. Silence there reads as "the knob does not work";
    // one line naming the supported shape is the difference between a five
    // minute fix and a bug report.
    const meantToSet = blockLines.some(line => /(electron_flags|renderer_max_old_space_mb)\s*:/.test(line))

    if (meantToSet) {
      console.warn(
        '[hermes] config.yaml: desktop.electron_flags / desktop.renderer_max_old_space_mb were ignored — ' +
          'the launch reader supports only two-space-indented keys under a top-level `desktop:` with ' +
          'four-space `- ` list items (see the Desktop docs). Launching without them.'
      )
    }
  }

  return out
}

/**
 * Plan the `app.commandLine.appendSwitch` calls for a launch.
 *
 * Every `--js-flags` source (an existing switch on `argv`, entries in
 * `electron_flags`, and the typed `renderer_max_old_space_mb`) is MERGED into a
 * single `js-flags` switch — appendSwitch replaces, so applying them one by
 * one would silently drop all but the last. Other `--name[=value]` entries
 * pass through as their own switches. Flags already present on `argv` are not
 * re-applied (the `hermes desktop` launcher put them there). `defaultJsFlags` are
 * added last, each only when none of those sources sets that flag.
 */
export function planLaunchSwitches(
  cfg: DesktopLaunchConfig,
  argv: readonly string[] = [],
  defaultJsFlags: readonly string[] = []
): PlannedSwitch[] {
  const jsFlagParts: string[] = []
  const others: PlannedSwitch[] = []
  const argvSwitches = new Set<string>()

  const consider = (flag: string, fromArgv: boolean) => {
    const match = /^--([^=\s]+)(?:=(.*))?$/.exec(flag.trim())

    if (!match) {
      return
    }

    const [, name, value] = match

    if (name === 'js-flags') {
      jsFlagParts.push(
        ...String(value ?? '')
          .split(/\s+/)
          .filter(Boolean)
      )

      return
    }

    if (fromArgv) {
      argvSwitches.add(name)
    } else if (!argvSwitches.has(name)) {
      others.push(value === undefined ? { name } : { name, value })
    }
  }

  for (let i = 0; i < argv.length; i += 1) {
    const arg = String(argv[i] ?? '').trim()
    const next = i + 1 < argv.length ? String(argv[i + 1] ?? '').trim() : ''
    // `--name value` is as valid on a command line as `--name=value`. Scanning
    // the two tokens independently dropped the value: `--js-flags
    // --max-old-space-size=4096` registered a bare `js-flags` with no parts
    // and a bogus `max-old-space-size` switch, so the config's ceiling
    // replaced the launcher's instead of merging with it. `--js-flags` always
    // takes a value (its own value is dash-prefixed), any other switch pairs
    // only with a non-flag token.
    const bareName = /^--([^=\s]+)$/.exec(arg)?.[1]

    if (bareName && next && (bareName === 'js-flags' || !next.startsWith('-'))) {
      consider(`${arg}=${next}`, true)
      i += 1

      continue
    }

    consider(arg, true)
  }

  for (const flag of cfg.electronFlags) {
    consider(flag, false)
  }

  if (cfg.rendererMaxOldSpaceMb > 0 && !jsFlagParts.some(part => part.startsWith('--max-old-space-size='))) {
    jsFlagParts.push(`--max-old-space-size=${Math.floor(cfg.rendererMaxOldSpaceMb)}`)
  }

  // V8 reads one or two leading dashes, and `_` and `-` in a flag name, alike.
  const flagName = (flag: string) => flag.split('=')[0].replace(/^--?/, '').replaceAll('_', '-')
  const chosen = new Set(jsFlagParts.map(flagName))
  jsFlagParts.push(...defaultJsFlags.filter(flag => !chosen.has(flagName(flag))))

  const planned = [...others]

  if (jsFlagParts.length > 0) {
    planned.push({ name: 'js-flags', value: Array.from(new Set(jsFlagParts)).join(' ') })
  }

  return planned
}

/** Apply {@link planLaunchSwitches} to the browser's command line, logging each switch. */
export function applyLaunchSwitches(
  commandLine: Pick<Electron.CommandLine, 'appendSwitch' | 'getSwitchValue'>,
  cfg: DesktopLaunchConfig,
  argv: readonly string[],
  platform = process.platform,
  chromeVersion = process.versions.chrome
): void {
  for (const planned of planLaunchSwitches(cfg, argv, DEFAULT_JS_FLAGS)) {
    if (planned.value === undefined) {
      commandLine.appendSwitch(planned.name)
    } else {
      commandLine.appendSwitch(planned.name, planned.value)
    }

    console.log(
      `[hermes] desktop launch switch: --${planned.name}${planned.value === undefined ? '' : `=${planned.value}`}`
    )
  }

  // macOS background clicks can carry a timestamp older than the document.
  // Chromium 152 crashes measuring the resulting route change (crbug.com/585428860).
  // Retest on Electron upgrades. Blink removed the feature gate (chromium@22a28b9019a4)
  // before it fixed the timestamp check (chromium@f0d47039c89f).
  if (platform !== 'darwin' || !chromeVersion?.startsWith('152.')) {
    return
  }

  const feature = 'SoftNavigationDetection'
  const disabled = commandLine.getSwitchValue('disable-features')
  const enabled = commandLine.getSwitchValue('enable-features')
  // Chromium accepts Feature<Study on both lists, .Group and :params only on
  // the enable list, and a leading * to request the engine default.
  const includesFeature = (list: string, suffix: RegExp) =>
    list.split(',').some(item => {
      const name = item.split(suffix, 1)[0]?.trim()
      return name === feature || name === `*${feature}`
    })

  if (!includesFeature(disabled, /</) && !includesFeature(enabled, /[<.:]/)) {
    commandLine.appendSwitch('disable-features', disabled ? `${disabled},${feature}` : feature)
  }
}
