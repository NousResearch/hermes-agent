/**
 * Runtime plugin loader — plugins as CODE, not registry edits, loaded after
 * build time. The pipeline every non-bundled plugin takes:
 *
 *   source (plain ESM js) -> import allowlist (SDK barrel, status and React
 *   only) -> bare-specifier rewrite to live shim blobs (see sdk/runtime.ts)
 *   -> blob `import()` -> validate default HermesPlugin -> register(ctx)
 *
 * Loading the same plugin id again disposes the previous registrations first
 * (agent rewrites a plugin file -> clean reload) — everything taken out
 * through `ctx` (contributions, events, sockets, `ctx.setInterval`/
 * `ctx.addEventListener`); bare globals and module-scope state are the
 * plugin's own. Failures toast + log; a broken plugin can never take the app
 * down, and a module whose evaluation never settles times out on its own row.
 *
 * A disk plugin that is off is not imported: `loadDiskPlugin` decides from the
 * folder, the saved choices and the id the file exported last time, and lists it
 * as an off row until the user turns it on.
 *
 * Sources today: the in-repo runtime example (`?raw`, proves the pipeline)
 * and the two on-disk doors — `<hermes home>/desktop-plugins/<name>/plugin.js`
 * and the unified agent-plugin half `<hermes home>/plugins/<name>/desktop/
 * plugin.js` — the doors the agent writes through.
 *
 * SECURITY — this is NOT a capability boundary. A loaded plugin is evaluated
 * as ESM in the renderer realm with FULL app authority: the React singleton,
 * the whole SDK (`host.request` gateway RPC, `ctx.rest`, storage, `navigate`).
 * The isolation here is *error* isolation only (ContribBoundary, isolated
 * listeners) — a plugin can't crash the app, but it can do anything the app
 * can. That's acceptable for local sources (disk files can already run code),
 * and for catalog installs the trust comes from admission (human review of
 * an exact pinned SHA + the static lint in hermes_cli/plugin_validate_desktop.py),
 * not from this loader. The import allowlist below is the one runtime tripwire:
 * a plugin cannot pull a second stage from a URL. The Webapp's HTTP door
 * (`/api/desktop-plugins/*`, browser-desktop-plugins.ts) counts as local: it is
 * same-origin, reads the serving host's own disk, and runs in a tab that holds no
 * more authority than that host already grants it. A remote source (https +
 * allowlist) must NOT reuse this pipeline as-is: it needs a real boundary
 * (iframe/worker + CSP + capability gating) before it can land.
 */

import { INSTALL_ORIGIN, PACKAGE_MARKER } from '@hermes/shared'

import { isReadFileErrorResult } from '@/lib/desktop-fs'
import { installPluginSdk, sdkImportMap } from '@/sdk/runtime'
import { notifyError } from '@/store/notifications'
import { forgetPluginPreviewAccess } from '@/store/plugin-preview-grants'

import { trackGatewayEventDisposers } from './events'
import { createPluginContext, declaredCapabilities, type HermesPlugin } from './plugin'
import {
  $diskPluginsScanPending,
  $pluginRecords,
  type DiskPluginFolder,
  diskPluginFolders,
  dropPlugin,
  forgetDiskPluginFolder,
  type PackageOrigin,
  patchPlugin,
  pluginActive,
  pluginGrantId,
  type PluginHandle,
  type PluginKind,
  type PluginRecord,
  publishPlugin,
  rememberDiskPluginFolder,
  savedPluginChoice,
  savePluginChoice
} from './plugins-store'
import { hasDraft, untilNoDraft } from './refresh-plugin-pages'
import { staticPluginId } from './static-plugin-id'

interface LoadOptions {
  /** Asked once the module is imported: false when the file was replaced, removed or switched off since,
   *  and then nothing is registered or published. */
  confirm?: () => Promise<boolean>
  /** The row a failed load reports on; the folder-named one otherwise. */
  failureRow?: PluginRecord
  /** The disk door's own switch for this plugin's row. */
  handle?: PluginHandle
  /** The user is turning this plugin on: save that under the id it exports. */
  turnOn?: boolean
  /** Root-level default-enable CAP: `false` ships the plugin opt-in (inventory
   *  row, off until the user toggles) even if the plugin says otherwise. The
   *  unified agent-plugin root sets this so `~/.hermes/plugins` keeps its
   *  installed-but-inert posture (GHSA-mcfc-hp25-cjv7) on the desktop side too. */
  defaultEnabled?: boolean
  /** Absolute plugin.js path (disk plugins) — recorded for reveal/inventory. */
  file?: string
  /** Inventory bucket; the disk door is the default runtime source. */
  kind?: PluginKind
  /** Agent package whose desktop half this is (unified packages). */
  packageName?: string
  packageOrigin?: PackageOrigin
  packageVersion?: string
}

/** Live runtime plugins: id -> disposers (unload/reload support). */
const loaded = new Map<string, (() => void)[]>()

/** Module evaluation deadline. A top-level `await` that never settles (a dead
 *  host, a gateway that is not up) would otherwise hang `import()` forever —
 *  and, through the disk scan's sequential loop, every plugin listed after it. */
const IMPORT_TIMEOUT_MS = 10_000

// Matches the specifier of a static `from '…'`, a side-effect `import '…'`, or
// a dynamic `import('…')`. Deliberately loose — a sentence ending in `from`, a
// quoted example, a commented-out import all match it — so a match is honoured
// only when it sits in CODE (see `codeRanges`), never in a string or comment.
const importSpecifierRe = () => /(from\s*|import\s*\(\s*|import\s+)(['"])([^'"]+)\2/g

/** Character ranges of *source* that are code — string, template-literal and
 *  comment text excluded (template `${…}` interpolations ARE code). The
 *  specifier regex is not syntax-aware, so this is what keeps a plugin's own
 *  copy and comments — `const label = 'Copy keys from'`, `// import 'x'` —
 *  from being read as import syntax (rejected as "unsupported import") or
 *  rewritten in place (a mapped specifier inside a string must stay verbatim).
 *  Regex literals are excluded too: a quote or backtick inside a pattern
 *  (#120208) must not open a string/template state. */

/** Keywords after which a `/` opens a regex literal, never a division. */
const regexKeywordRe = /^(?:await|case|delete|do|else|in|instanceof|new|of|return|throw|typeof|void|yield)$/

/** True when the `/` at `slash` (already known not to start `//` or `/*`)
 *  opens a regex literal: the previous significant char cannot end a value.
 *  Standard division-vs-regex heuristic. */
function isRegexStart(source: string, slash: number): boolean {
  let j = slash - 1

  while (j >= 0 && /\s/.test(source[j])) {
    j -= 1
  }

  if (j < 0) {
    return true
  }

  const prev = source[j]

  // Postfix `++`/`--` ends a value (division); a lone `+`/`-` cannot.
  if (prev === '+' || prev === '-') {
    return source[j - 1] !== prev
  }

  // Identifier, number, string/template end, `)` or `]` end a value.
  if (prev === ')' || prev === ']' || prev === "'" || prev === '"' || prev === '`') {
    return false
  }

  // Block-end `}` resolves toward regex — `} /re/` (statement-start
  // pattern) is real code, `} / 2` (dividing a block) is not. Revisit if a
  // plugin ever divides a block result.
  if (prev === '}') {
    return true
  }

  if (/[A-Za-z0-9_$]/.test(prev)) {
    let k = j

    while (k >= 0 && /[A-Za-z0-9_$]/.test(source[k])) {
      k -= 1
    }

    // `x.return / 2` divides a property, it is not `return /re/`.
    if (source[k] === '.') {
      return false
    }

    return regexKeywordRe.test(source.slice(k + 1, j + 1))
  }

  return true
}

/** End offset (exclusive) of the regex literal opened at `slash`, or -1 when
 *  the pattern never closes on this line (so the `/` was a division).
 *  Escapes and `[...]` classes are honored so a quote or backtick inside the
 *  pattern (#120208) cannot leak into the surrounding lex. */
function regexEnd(source: string, slash: number): number {
  let j = slash + 1
  let inClass = false

  while (j < source.length) {
    const c = source[j]

    if (c === '\\') {
      j += 2
    } else if (c === '\n') {
      return -1
    } else if (c === '[') {
      inClass = true
      j += 1
    } else if (c === ']') {
      inClass = false
      j += 1
    } else if (c === '/' && !inClass) {
      j += 1

      while (j < source.length && /[A-Za-z]/.test(source[j])) {
        j += 1
      }

      return j
    } else {
      j += 1
    }
  }

  return -1
}

export function codeRanges(source: string): Array<[number, number]> {
  const ranges: Array<[number, number]> = []
  const stack: Array<'expr' | 'template'> = []
  let state: 'block-comment' | 'code' | 'double' | 'line-comment' | 'single' | 'template' = 'code'
  let codeStart = 0
  let i = 0

  const closeCode = (end: number) => {
    if (end > codeStart) {
      ranges.push([codeStart, end])
    }
  }

  while (i < source.length) {
    const ch = source[i]
    const next = i + 1 < source.length ? source[i + 1] : ''

    if (state === 'code') {
      if (ch === '/' && next === '/') {
        closeCode(i)
        state = 'line-comment'
        i += 2
      } else if (ch === '/' && next === '*') {
        closeCode(i)
        state = 'block-comment'
        i += 2
      } else if (ch === "'") {
        closeCode(i)
        state = 'single'
        i += 1
      } else if (ch === '"') {
        closeCode(i)
        state = 'double'
        i += 1
      } else if (ch === '`') {
        closeCode(i)
        stack.push('template')
        state = 'template'
        i += 1
      } else if (ch === '/') {
        // A lone `/` (not `//` or `/*`, handled above) opens a regex literal
        // when the previous significant token cannot end a value (#120208).
        // Otherwise it is a division and stays plain code.
        const end = isRegexStart(source, i) ? regexEnd(source, i) : -1

        if (end > 0) {
          // The pattern is not code: import-looking text inside it must
          // neither match nor be rewritten in place.
          closeCode(i)
          i = end
          codeStart = i
        } else {
          i += 1
        }
      } else if (ch === '}' && stack[stack.length - 1] === 'expr') {
        closeCode(i)
        stack.pop()
        state = 'template'
        i += 1
      } else {
        i += 1
      }

      continue
    }

    if (state === 'line-comment') {
      if (ch === '\n') {
        state = 'code'
        codeStart = i
      }

      i += 1

      continue
    }

    if (state === 'block-comment') {
      if (ch === '*' && next === '/') {
        i += 2
        state = 'code'
        codeStart = i
      } else {
        i += 1
      }

      continue
    }

    if (state === 'single' || state === 'double') {
      if (ch === '\\') {
        i += 2
      } else if (ch === (state === 'single' ? "'" : '"')) {
        i += 1
        state = 'code'
        codeStart = i
      } else if (ch === '\n') {
        // Unterminated literal — recover as code so one stray quote cannot
        // swallow the rest of the file.
        i += 1
        state = 'code'
        codeStart = i
      } else {
        i += 1
      }

      continue
    }

    // Template-literal text.
    if (ch === '\\') {
      i += 2
    } else if (ch === '$' && next === '{') {
      stack.push('expr')
      state = 'code'
      i += 2
      codeStart = i
    } else if (ch === '`') {
      stack.pop()
      state = 'code'
      i += 1
      codeStart = i
    } else {
      i += 1
    }
  }

  closeCode(source.length)

  return ranges
}

/** True when *at* sits inside a code range (ordered, non-overlapping). */
function inCode(ranges: Array<[number, number]>, at: number): boolean {
  for (const [start, end] of ranges) {
    if (at < start) {
      return false
    }

    if (at < end) {
      return true
    }
  }

  return false
}

/** Rewrite ONLY exact entries from sdkImportMap() to their
 *  live shim blob URLs — never occurrences inside strings/comments. */
function rewriteSpecifiers(source: string): string {
  const map = sdkImportMap()
  const ranges = codeRanges(source)

  return source.replace(importSpecifierRe(), (whole, pre, quote, spec, offset) =>
    Object.hasOwn(map, spec) && inCode(ranges, Number(offset)) ? `${pre}${quote}${map[spec]}${quote}` : whole
  )
}

/** Import specifiers outside the SDK map. Everything that is not
 *  explicitly mapped is refused up-front: a bare package would
 *  only fail later as a cryptic native "Failed to resolve module specifier",
 *  a relative path cannot resolve against the blob: base the module is
 *  evaluated from, and a URL scheme (`import 'https://…'`) is a second stage
 *  the admission lint must never be able to wave through — the loader is the
 *  last tripwire for catalog installs. */
function unsupportedImports(source: string): string[] {
  const map = sdkImportMap()
  const unsupported = new Set<string>()
  const ranges = codeRanges(source)

  for (const m of source.matchAll(importSpecifierRe())) {
    const spec = m[3]

    // Strings and comments can quote any text; only real code counts.
    if (!spec || !inCode(ranges, m.index ?? 0)) {
      continue
    }

    if (!Object.hasOwn(map, spec)) {
      unsupported.add(spec)
    }
  }

  return [...unsupported]
}

export function unloadRuntimePlugin(id: string): void {
  const disposers = loaded.get(id)

  // Released BEFORE the disposers run, and each disposer in its own
  // try/catch: a disposer with its own bug must not wedge the registry
  // (#126338). With a bare forEach the throw aborted the loop and stranded
  // the delete, so every later reload re-ran the same broken disposers and
  // died before the fresh register() — file edits looked inert until an
  // app restart.
  loaded.delete(id)

  disposers?.forEach(dispose => {
    try {
      dispose()
    } catch (error) {
      console.error(`[plugins] ${id}: disposer failed during unload`, error)
    }
  })
}

/** *id* for a row of *file*, unless another plugin's row has it. */
const freeRowId = (id: string, file?: string) => {
  const owner = $pluginRecords.get()[id]

  return owner && owner.file !== file ? `disk:${file}` : id
}

const isBundled = (id: null | string | undefined): id is string =>
  Boolean(id) && $pluginRecords.get()[id!]?.kind === 'bundled'

/** Ends the row id of a disk copy of a bundled plugin. */
const SHADOWED = ':disk-shadowed'

/** The row a disk copy of bundled plugin *id* shows (*name*: the copy's own name). */
function publishShadowedCopy(id: string, name: string, origin: string, options: LoadOptions): void {
  console.info(`[plugins] ${origin} skipped — "${id}" already ships bundled with the app`)
  publishPlugin(
    {
      id: `${id}${SHADOWED}`,
      name: `${name} (stale disk copy)`,
      description: `Shadowed by the bundled "${id}" plugin — this folder is no longer used and can be deleted.`,
      kind: options.kind ?? 'disk',
      file: options.file,
      status: 'disabled'
    },
    options.handle
  )
}

/** The error row of a runtime plugin that could not load. */
function publishLoadFailure(origin: string, options: LoadOptions, error: unknown): void {
  notifyError(error, `Plugin "${origin}" failed to load`)
  publishPlugin(
    {
      ...(options.failureRow ?? {
        id: options.file ? freeRowId(origin, options.file) : origin,
        name: origin,
        kind: options.kind ?? 'disk',
        file: options.file,
        packageName: options.packageName,
        packageOrigin: options.packageOrigin,
        packageVersion: options.packageVersion
      }),
      status: 'error',
      error: error instanceof Error ? error.message : String(error)
    },
    options.handle
  )
}

/** Evaluate a plugin's source as a module. */
async function importPluginModule(source: string): Promise<{ default?: HermesPlugin }> {
  const unsupported = unsupportedImports(source)

  if (unsupported.length > 0) {
    throw new Error(
      `unsupported import${unsupported.length > 1 ? 's' : ''}: ${unsupported.join(', ')} — ` +
        `runtime plugins may only import ${Object.keys(sdkImportMap()).join(', ')}`
    )
  }

  const url = URL.createObjectURL(new Blob([rewriteSpecifiers(source)], { type: 'text/javascript' }))

  let deadline: ReturnType<typeof setTimeout> | undefined

  try {
    return await Promise.race([
      import(/* @vite-ignore */ url) as Promise<{ default?: HermesPlugin }>,
      new Promise<never>((_, reject) => {
        deadline = setTimeout(
          () =>
            reject(new Error(`import timed out after ${IMPORT_TIMEOUT_MS / 1000}s — module evaluation never settled`)),
          IMPORT_TIMEOUT_MS
        )
      })
    ])
  } finally {
    clearTimeout(deadline)
    URL.revokeObjectURL(url)
  }
}

/** Two files claiming one id (a standalone install beside a unified-package
 *  copy): the FIRST loaded owns the id. Silently letting the second win
 *  disposed the first's registrations and made each file's hot-reload flip
 *  ownership; instead the later file errors on its own folder row. A folder
 *  remembered as exporting the id keeps it while it is off, listed yet or not.
 *  One nothing is remembered about owns nothing: it is returned, and its off
 *  row has to move aside. */
function claimPluginId(id: string, file?: string): DiskPlugin | undefined {
  const owner = $pluginRecords.get()[id]
  const folders = diskPluginFolders()

  // A folder gives the id up once its text declares another one.
  const keeps = (other: string) => folders[other]?.id === id && (disk.get(other)?.declaredId ?? id) === id

  const duplicate = (from: string) => new Error(`duplicate id "${id}", already loaded from ${from}`)

  if (owner && owner.file !== file) {
    const waiting = owner.file ? disk.get(owner.file) : undefined

    if (!waiting?.off || keeps(waiting.file)) {
      throw duplicate(owner.file ?? owner.kind)
    }

    return waiting
  }

  if (file && folders[file]?.id !== id && savedPluginChoice(id) === false) {
    const keeper = Object.keys(folders).find(other => other !== file && keeps(other) && rootOf(other) === rootOf(file))

    if (keeper) {
      throw duplicate(keeper)
    }
  }

  return undefined
}

/** Remember what a file exported, and the user's choice when this load is them turning it on. */
function recordLoad({ capabilities, description, id, name }: DiskPluginFolder, options: LoadOptions): void {
  if (options.file) {
    rememberDiskPluginFolder(options.file, { id, name, description, capabilities })
  }

  if (options.turnOn) {
    savePluginChoice(id, true)
  }
}

/** Evaluate + register one runtime plugin. Returns its id, or null on failure. */
export async function loadRuntimePlugin(
  source: string,
  origin: string,
  options: LoadOptions = {}
): Promise<null | string> {
  installPluginSdk()

  try {
    const mod = await importPluginModule(source)

    if (options.confirm && !(await options.confirm())) {
      return null
    }

    const plugin = mod.default

    if (!plugin?.id || typeof plugin.register !== 'function') {
      throw new Error(`${origin} has no valid default HermesPlugin export`)
    }

    // A disk/runtime copy of a plugin that now ships BUNDLED (e.g. a
    // standalone install of hermes-bots predating its adoption in-tree) must
    // not register a second time: contributions would double up and the two
    // copies would fight over storage. The bundled copy wins; the disk copy
    // is skipped — but VISIBLY: a silent skip left the stale folder
    // undiscoverable while (on shells without the bundled twin) the same
    // folder actively breaks the feature it shadows. The inventory row
    // carries the file path so Capabilities → Plugins can reveal it for deletion.
    if ($pluginRecords.get()[plugin.id]?.kind === 'bundled') {
      publishShadowedCopy(plugin.id, plugin.name ?? plugin.id, origin, options)

      return null
    }

    const waiting = claimPluginId(plugin.id, options.file)
    const capabilities = declaredCapabilities(plugin)

    const record = {
      id: plugin.id,
      name: plugin.name ?? plugin.id,
      description: plugin.description,
      capabilities,
      kind: options.kind ?? 'disk',
      file: options.file,
      packageName: options.packageName,
      packageOrigin: options.packageOrigin,
      packageVersion: options.packageVersion
    }

    const failRegistration = (error: unknown) => {
      // Roll back everything register() managed before it failed — a
      // half-registered plugin must not leave live contributions/listeners
      // nobody can ever dispose — and land the failure on the plugin's OWN
      // row so Capabilities → Plugins shows it (the toggle stays usable).
      // unloadRuntimePlugin() tolerates a throwing disposer, so a cleanup
      // bug in the rollback can neither strand the remaining disposers nor
      // hold the registration — the #126338 wedge where every later reload
      // re-ran the same broken disposers instead of the fixed file.
      unloadRuntimePlugin(plugin.id)
      console.error(`[plugins] ${plugin.id} failed to register (${origin})`, error)
      notifyError(error, `Plugin "${record.name}" failed to register`)
      publishPlugin({ ...record, status: 'error', error: error instanceof Error ? error.message : String(error) })
    }

    const activate = () => {
      // Reload = dispose the previous incarnation, then register fresh.
      unloadRuntimePlugin(plugin.id)
      const disposers: (() => void)[] = []
      // Registered BEFORE register() runs so a throw mid-way is disposable.
      loaded.set(plugin.id, disposers)

      let result: unknown

      try {
        result = trackGatewayEventDisposers(
          dispose => disposers.push(dispose),
          () => plugin.register(createPluginContext(plugin.id, dispose => disposers.push(dispose), capabilities))
        )
      } catch (error) {
        failRegistration(error)

        return
      }

      publishPlugin({ ...record, status: 'loaded' })

      // An `async register()` that rejects would otherwise be an unhandled
      // rejection beside a row that says "loaded".
      if (result && typeof (result as PromiseLike<unknown>).then === 'function') {
        void Promise.resolve(result).catch((error: unknown) => {
          if (loaded.get(plugin.id) === disposers) {
            failRegistration(error)
          }
        })
      }
    }

    recordLoad(record, options)

    if (waiting) {
      dropPlugin(plugin.id)
    }

    publishPlugin(
      { ...record, status: 'disabled' },
      options.handle ?? { activate, deactivate: () => unloadRuntimePlugin(plugin.id) }
    )

    if (waiting) {
      publishOffDiskPlugin(waiting)
    }

    // A disabled plugin still inventories (settings shows it, toggle
    // reactivates via the handle above) — it just never registers. A root-level
    // `defaultEnabled: false` caps the plugin's own default: the user's explicit
    // enable still wins, a plugin can't self-enable past its root's posture.
    if (pluginActive(plugin.id, (plugin.defaultEnabled ?? true) && (options.defaultEnabled ?? true))) {
      activate()
    }

    return plugin.id
  } catch (error) {
    if (options.confirm && !(await options.confirm())) {
      return null
    }

    console.error(`[plugins] runtime load failed (${origin})`, error)
    publishLoadFailure(origin, options, error)

    return null
  }
}

// ---------------------------------------------------------------------------
// The on-disk plugin door — ONE app-level root, `<hermes home>/desktop-plugins/`:
//  - `<id>/plugin.js` — a standalone desktop plugin (agent- or user-written);
//  - `<package>/plugin.js` + `.hermes-package.json` — the desktop HALF of a
//    unified agent+desktop package, COPIED here by Electron from the package's
//    `plugins/<package>/desktop/` folder (electron/desktop-plugins-root.ts).
//    The agent half stays in its profile; the desktop half lives with the app,
//    so it neither appears nor disappears when the active profile changes.
// SELF-MAINTAINING — no reload ceremony:
//  - each plugin.js is fs-watched (the preview watcher IPC, debounced in
//    main): saving the file hot-reloads the plugin in place;
//  - each root is fs-watched too (watchDirectory IPC), so new folders load +
//    removed ones unload on the change tick; older Electron shells without
//    watchDirectory fall back to the slow visible-tab poll.
// Panes land via placement adoption and STAY where the user drags them —
// the tree treats not-yet-loaded pane ids as hidden, so boot and reload are
// collapse -> appear, never a placeholder flash.
// ---------------------------------------------------------------------------

const DISK_POLL_MS = 30_000

interface DiskRoot {
  dir: string
  /** Path segments below each scanned folder to the entry file. */
  entrySegments: readonly string[]
}

/** The app-level root, resolved fresh each pass (Electron-local, never the
 *  backend's hermes_home — #66899). Resolving it also runs Electron's
 *  reconcile, so unified packages' desktop halves are current before we scan. */
async function diskRoots(): Promise<DiskRoot[]> {
  const root = await window.hermesDesktop?.desktopPluginsRoot?.()

  return root ? [{ dir: root, entrySegments: ['plugin.js'] }] : []
}

/** Marker Electron writes beside a materialized unified-package half (`PACKAGE_MARKER`). Its presence
 *  means: opt-in posture (the Python half is installed-but-inert until allowlisted — GHSA-mcfc-hp25-cjv7 —
 *  so the desktop half matches), and the record carries the package name so the Plugins page pairs it with
 *  the agent row. A STANDALONE plugin installed from the catalog carries `INSTALL_ORIGIN` instead: its
 *  catalog entry, so the card shows it installed, and no package, so the folder stays standalone. */
interface PackageMarker {
  /** The package is a symlinked dev checkout; `source` is its `desktop/` dir. */
  linkedSource?: string
  origin?: PackageOrigin
  package: string
  version?: string
}

/** The text of each installer-written file in a plugin folder, from one listing of it: `null` when absent, an
 *  Error when it is listed but cannot be read. Null altogether when the folder cannot be listed. */
async function readFolderFiles(
  desktop: Window['hermesDesktop'],
  folder: string,
  names: readonly string[]
): Promise<(Error | null | string)[] | null> {
  const listing = await desktop.readDir(folder).catch(() => null)

  if (!listing || listing.error) {
    return null
  }

  return Promise.all(
    names.map(async name => {
      const file = listing.entries.find(entry => entry.name === name)

      if (!file) {
        return null
      }

      try {
        const read = await desktop.readFileText(file.path)

        return file.isDirectory || isReadFileErrorResult(read) || read.truncated
          ? new Error(`could not read ${name}`)
          : read.text
      } catch {
        return new Error(`could not read ${name}`)
      }
    })
  )
}

function parseJsonObject(text: Error | null | string): null | Record<string, unknown> {
  try {
    const parsed: unknown = typeof text === 'string' ? JSON.parse(text) : null

    return parsed && typeof parsed === 'object' ? (parsed as Record<string, unknown>) : null
  } catch {
    return null
  }
}

const nonEmpty = (value: unknown) => (typeof value === 'string' && value ? value : undefined)

function packageOrigin(parsed: Record<string, unknown>): PackageOrigin | undefined {
  const repo = nonEmpty(parsed.repo)
  const pin = nonEmpty(parsed.pin)

  return repo
    ? { catalogName: nonEmpty(parsed.catalogName), repo, sha: nonEmpty(parsed.sha), ...(pin ? { pin } : {}) }
    : undefined
}

function packageMarker(parsed: null | Record<string, unknown>): null | PackageMarker {
  const pkg = nonEmpty(parsed?.package)

  return parsed && pkg
    ? {
        linkedSource: parsed.linked ? nonEmpty(parsed.source) : undefined,
        origin: packageOrigin(parsed),
        package: pkg,
        version: nonEmpty(parsed.version)
      }
    : null
}

type FolderIdentity = Pick<
  DiskPlugin,
  'defaultEnabled' | 'packageName' | 'packageOrigin' | 'packageVersion' | 'sourceFile'
>

/** What a plugin folder is, from the files its installer wrote: a package's desktop half (the marker), or a
 *  standalone plugin, which carries the catalog entry it was installed from, if any. Read on every load: an
 *  install can change what a loaded folder is. */
async function readFolderIdentity(
  desktop: Window['hermesDesktop'],
  folder: string
): Promise<null | { identity: FolderIdentity; marker: Error | null | string }> {
  const files = await readFolderFiles(desktop, folder, [PACKAGE_MARKER, INSTALL_ORIGIN])

  if (!files) {
    return null
  }

  const [markerText, originText] = files
  const marker = packageMarker(parseJsonObject(markerText))
  const originJson = parseJsonObject(originText)
  const standalone = markerText === null && originJson ? packageOrigin(originJson) : undefined

  return {
    identity: {
      // A unified package's desktop half ships opt-in, like its agent half.
      defaultEnabled: markerText === null ? undefined : false,
      packageName: marker?.package,
      packageOrigin: marker ? marker.origin : standalone?.catalogName ? standalone : undefined,
      packageVersion: marker?.version,
      sourceFile: marker?.linkedSource ? `${marker.linkedSource}/plugin.js` : undefined
    },
    // A half-written marker is there but says nothing: the folder is a package's half all the same.
    marker: markerText === null || marker ? markerText : new Error(`could not read ${PACKAGE_MARKER}`)
  }
}

/** One reading of a plugin folder: its source and what it is. *problem* says why the two cannot be taken
 *  together: the folder could not be listed, its marker not read, or it changed in between. */
async function readDiskFolder(entry: DiskPlugin) {
  const desktop = window.hermesDesktop!
  const before = await readFolderIdentity(desktop, entry.dir)

  const source = await readPluginSourceText(entry.file).catch((error: unknown) =>
    error instanceof Error ? error : new Error(String(error))
  )

  const after = await readFolderIdentity(desktop, entry.dir)

  const problem =
    !before || !after
      ? new Error('could not list the plugin folder')
      : after.marker instanceof Error
        ? after.marker
        : before.marker !== after.marker
          ? new Error('the plugin folder changed while it was being read')
          : null

  return { identity: after?.identity, marker: after?.marker, problem, source }
}

/** The user turned a plugin on. The first read of its file serves that whatever is in it by then; a later one
 *  only while the same plugin is in it. */
interface EnableRequest {
  /** A package's switch asked, not the plugin's own: a saved "off" of the plugin in the file wins. */
  keepUserChoice: boolean
  /** The plugin it is for, once the file was read: its id, and the text for when the id cannot be told. */
  plugin?: { id: null | string; source: null | string }
}

interface DiskPlugin {
  /** The id its source text declares, when that is a plain literal. */
  declaredId?: null | string
  /** The plugin folder. */
  dir: string
  /** Its module has not been imported (or not successfully): its row is drawn from what is remembered. */
  off?: boolean
  /** Identifies the newest load; an older one that finishes later changes nothing. */
  pending?: symbol
  /** The plugins folder this one is in. */
  root: DiskRoot
  /** Its switch was turned off here since it was last read. */
  switchedOff?: boolean
  /** The marker its loaded copy came with: a new copy has another one. */
  marker?: null | string
  /** Passes in a row that could not tell what the folder is. */
  unsettled?: number
  /** The user turned it on and no load has succeeded yet. */
  wanted?: EnableRequest
  /** Root posture, forwarded on every (re)load of this entry. */
  defaultEnabled?: boolean
  file: string
  /** Agent package this folder is the desktop half of (unified packages). */
  packageName?: string
  packageOrigin?: PackageOrigin
  packageVersion?: string
  /** Loaded plugin id (null while broken — kept so a fixing save reloads). */
  id: null | string
  /** Origin label (folder name) — the toast/inventory name for load errors. */
  origin: string
  /** Linked dev package only: the SOURCE `desktop/plugin.js` this copy came from. */
  sourceFile?: string
  /** Watch on `sourceFile` — a save re-syncs the copy, then reloads it. */
  sourceWatchId?: null | string
  /** The `sourceFile` that watch is on: adopting another linked checkout moves `sourceFile`. */
  sourceWatchFile?: string
  watchId: null | string
}

/** Live disk plugins keyed by ENTRY FILE path — unique across both roots
 *  (folder names alone can collide between them). */
const disk = new Map<string, DiskPlugin>()
let watching = false
/** The scan in flight, if any. */
let scanInFlight: null | Promise<void> = null
/** Some plugin folder has not been read: no scan got through all of them yet, or the newest one could not. */
let foldersUnread = true

/** The folder a path is in, either separator (Windows paths). */
const parentDir = (path: string) => path.replace(/[\\/][^\\/]*$/, '')
/** The plugins folder of `<root>/<name>/plugin.js`. */
const rootOf = (file: string) => parentDir(parentDir(file))

const rowsOf = (file: string) => Object.values($pluginRecords.get()).filter(record => record.file === file)

/** A plugin source that could not be read in FULL. Evaluating a truncated
 *  file is never acceptable — half a module can still parse. */
class PluginSourceOversizeError extends Error {}

/** Read a plugin entry file in full. Prefers the dedicated readPluginSource
 *  IPC (16 MiB cap, no truncation). Older shells predate it and only offer
 *  the preview read, which silently truncates at 512 KiB — there the read
 *  fails loudly instead of handing a partial file to the evaluator. */
async function readPluginSourceText(file: string): Promise<string> {
  const desktop = window.hermesDesktop!

  if (desktop.readPluginSource) {
    return (await desktop.readPluginSource(file)).text
  }

  const result = await desktop.readFileText(file)

  if (isReadFileErrorResult(result)) {
    throw new Error(result.message || `Plugin read failed: ${result.error}`)
  }

  if (result.truncated) {
    throw new PluginSourceOversizeError(
      "plugin.js exceeds this shell's 512 KiB read limit — update Hermes Desktop to load larger plugins"
    )
  }

  return result.text
}

/** True when some other plugin has *id*: it ships bundled, or another disk folder exported it the last time
 *  it loaded. */
const takenByOther = (id: string, file: string) =>
  freeRowId(id, file) !== id ||
  Object.entries(diskPluginFolders()).some(([other, folder]) => other !== file && folder.id === id)

/** Whether another folder is, or looks like, the plugin with *id*. An incomplete scan returns null for a retry. */
async function claimedByOther(id: string, entry: DiskPlugin): Promise<boolean | null> {
  if (takenByOther(id, entry.file)) {
    return true
  }

  const desktop = window.hermesDesktop!
  const remembered = diskPluginFolders()

  try {
    const { entries, error } = await desktop.readDir(entry.root.dir)

    if (error) {
      return null
    }

    for (const dir of entries.filter(other => other.isDirectory && other.path !== entry.dir)) {
      const file = await resolveDiskPluginEntry(desktop, dir.path, entry.root.entrySegments)

      if (!file || Object.hasOwn(remembered, file)) {
        continue // No plugin, or one whose id is known not to be this one.
      }

      const source = await readPluginSourceText(file)

      if (staticPluginId(source, codeRanges(source)) === id) {
        return true
      }
    }

    return false
  } catch {
    return null
  }
}

/** The id of the plugin in the file, when a load told one: by its text once that declares another. */
const lastId = (entry: DiskPlugin): string | undefined => {
  const known = diskPluginFolders()[entry.file]?.id

  return known && (entry.declaredId || known)
}

/** Whether a saved "off" keeps the folder's plugin off, under any id it may have. Asked anew each time: another
 *  window may have turned it on since. */
function chosenOff(entry: DiskPlugin): boolean {
  const known = diskPluginFolders()[entry.file]?.id
  const ids = known ? [known, lastId(entry)] : [entry.origin, entry.packageName, entry.declaredId]

  return ids.some(id => id && savedPluginChoice(id) === false)
}

/** Whether a disk plugin is off, decided without importing it; null when it is to be loaded.
 *  A package's half loads only for a saved "on" that is its own. A standalone plugin loads unless a saved
 *  "off" is its own: only its module knows whether it ships off by default. The id read from the text can
 *  keep a plugin off, and is never a reason to load it. A file that declares another id than it exported last
 *  time holds another plugin: an "off" of either counts, an "on" of the earlier one does not. */
async function offReason(entry: DiskPlugin): Promise<'choice' | 'default' | 'unsettled' | null> {
  const known = diskPluginFolders()[entry.file]?.id
  const half = entry.defaultEnabled === false

  if (chosenOff(entry)) {
    return 'choice'
  }

  if (known) {
    const own = lastId(entry) ?? known

    return half && (own !== known || savedPluginChoice(known) !== true || isBundled(known)) ? 'default' : null
  }

  const names = [entry.origin, entry.packageName].filter((name): name is string => Boolean(name))

  if (!half) {
    return null
  }

  for (const name of new Set(names)) {
    if (savedPluginChoice(name) !== true || (entry.declaredId && entry.declaredId !== name)) {
      continue
    }

    const claimed = await claimedByOther(name, entry)

    if (claimed === null) {
      return 'unsettled'
    }

    if (!claimed) {
      return null
    }
  }

  return 'default'
}

/** List a disk plugin that is off. Its row is drawn from the last load, else from the folder, and never takes
 *  the place of another plugin's row. */
function publishOffDiskPlugin(entry: DiskPlugin): void {
  const last = diskPluginFolders()[entry.file]
  const known = last && lastId(entry) === last.id ? last : undefined
  const handle = diskHandle(entry)

  if (entry.id && freeRowId(entry.id, entry.file) === entry.id) {
    unloadRuntimePlugin(entry.id)
  }

  rowsOf(entry.file).forEach(row => dropPlugin(row.id))
  entry.off = true
  entry.id = null

  const bundledId = [known?.id, entry.declaredId].find(isBundled)

  if (bundledId) {
    publishShadowedCopy(bundledId, known?.name ?? bundledId, entry.origin, { file: entry.file, handle })

    return
  }

  const ownRow = known && freeRowId(known.id, entry.file) === known.id

  if (ownRow) {
    entry.id = known.id
  }

  publishPlugin(
    {
      id: ownRow ? known.id : freeRowId(entry.origin, entry.file),
      name: known?.name ?? entry.origin,
      description: known?.description,
      capabilities: known?.capabilities,
      kind: 'disk',
      file: entry.file,
      packageName: entry.packageName,
      packageOrigin: entry.packageOrigin,
      packageVersion: entry.packageVersion,
      status: 'disabled'
    },
    handle
  )
}

/** The switch of a disk plugin's row. It always goes through the file, so turning a plugin on loads what is on
 *  disk now. */
function diskHandle(entry: DiskPlugin): PluginHandle {
  const choose = (enabled: boolean, keepUserChoice = false) =>
    enabled ? turnOnDiskPlugin(entry, keepUserChoice) : turnOffDiskPlugin(entry)

  return {
    activate: () => choose(true),
    choose,
    deactivate: () => void choose(false),
    grantId: () => grantId(entry),
    switchedOff: () => Boolean(entry.off && (entry.switchedOff || chosenOff(entry)))
  }
}

async function turnOnDiskPlugin(entry: DiskPlugin, keepUserChoice: boolean): Promise<void> {
  entry.wanted = { keepUserChoice }
  entry.unsettled = 0

  if (!(await loadDiskPlugin(entry))) {
    void scanDiskPlugins()
  }
}

/** Tie the enable request, if any, to the plugin its first read finds. */
function bindRequest(entry: DiskPlugin, source: Error | string, declared: null | string): void {
  if (entry.wanted && !entry.wanted.plugin) {
    const id = declared ?? entry.declaredId ?? diskPluginFolders()[entry.file]?.id ?? null
    entry.wanted.plugin = { id, source: source instanceof Error ? null : source }
  }
}

/** Whether the enable request, if any, is for what the file holds now. One that is not ends here. *first*: this
 *  is the read it was made with. */
function requested(entry: DiskPlugin, source: Error | string, first: boolean): boolean {
  const { declaredId, wanted } = entry
  const same = first || (declaredId ? declaredId === wanted?.plugin?.id : source === wanted?.plugin?.source)

  if (!same || (wanted?.keepUserChoice && declaredId && savedPluginChoice(declaredId) === false)) {
    entry.wanted = undefined
  }

  return Boolean(entry.wanted)
}

async function turnOffDiskPlugin(entry: DiskPlugin): Promise<void> {
  // A load still under way must not register.
  entry.pending = undefined
  entry.wanted = undefined
  entry.switchedOff = true

  // Under its own id, else the folder's name, but never under an id that is another plugin's.
  const own = entry.id ?? lastId(entry)
  const id = own && freeRowId(own, entry.file) === own ? own : entry.origin

  if (id === own || !takenByOther(id, entry.file)) {
    savePluginChoice(id, false)
  }

  if (entry.id) {
    unloadRuntimePlugin(entry.id)
  }

  rowsOf(entry.file).forEach(row => patchPlugin(row.id, { status: 'disabled', error: undefined }))
}

const SETTLE_RETRY_MS = 1_000
const SETTLE_RETRIES = 5
let settleTimer: ReturnType<typeof setTimeout> | undefined

/** What the folder is could not be told on this pass: whatever runs keeps running, nothing new is imported, and
 *  a later scan decides. */
function leaveUnsettled(entry: DiskPlugin): void {
  entry.unsettled = (entry.unsettled ?? 0) + 1

  if (!entry.id || !loaded.has(entry.id)) {
    publishOffDiskPlugin(entry)
  }

  if (entry.unsettled <= SETTLE_RETRIES) {
    clearTimeout(settleTimer)
    settleTimer = setTimeout(async () => {
      await scanInFlight
      await scanDiskPlugins()
    }, SETTLE_RETRY_MS)
  }
}

/** The folder could not be read as a whole, so nothing is imported on this pass. Returns false when its entry
 *  file is what could not be read. */
function deferDiskPlugin(
  entry: DiskPlugin,
  { marker, problem, source }: Pick<Awaited<ReturnType<typeof readDiskFolder>>, 'marker' | 'problem' | 'source'>,
  turnOn: boolean
): boolean {
  const readable = !(source instanceof Error) || source instanceof PluginSourceOversizeError

  if (problem && marker) {
    Object.assign(entry, { defaultEnabled: false, packageName: entry.packageName ?? entry.origin })
  }

  if (readable) {
    leaveUnsettled(entry)
  }

  // Turning it on says why it could not; the switch tries again.
  if (turnOn) {
    const { file, packageName } = entry
    const options = { failureRow: rowsOf(file)[0], file, handle: diskHandle(entry), packageName }
    publishLoadFailure(entry.origin, options, readable ? problem : source)
  }

  return readable
}

/** Import a disk plugin that is on, and settle its rows: one per file. */
async function importDiskPlugin(
  entry: DiskPlugin,
  source: string,
  options: LoadOptions & Required<Pick<LoadOptions, 'confirm' | 'turnOn'>>,
  current: () => boolean
): Promise<void> {
  const prevId = entry.id
  const prevRows = rowsOf(entry.file)
  let confirmed = true

  const id = await loadRuntimePlugin(source, entry.origin, {
    ...options,
    confirm: async () => (confirmed = await options.confirm())
  })

  if (!confirmed || !current()) {
    return
  }

  // loadRuntimePlugin only disposes the NEW id, so the previous incarnation
  // is unloaded here when the file no longer yields it: a hot-edit that
  // changes `plugin.id`, or a save that no longer loads at all (syntax
  // error, timeout, duplicate). Otherwise the old module's contributions and
  // its row stay live beside the error row — the Plugins tab would show a
  // broken file as "loaded".
  if (prevId && prevId !== id) {
    unloadRuntimePlugin(prevId)
  }

  entry.id = id

  // Its earlier rows go too, unless this load just wrote them: one row per file.
  for (const row of prevRows) {
    if (row.id !== id && $pluginRecords.get()[row.id] === row) {
      dropPlugin(row.id)
    }
  }

  const failed = rowsOf(entry.file).some(row => row.status === 'error')
  const known = diskPluginFolders()[entry.file]?.id

  // Not when the file declares another id: the earlier plugin was not what they turned on.
  if (options.turnOn && !id && failed && lastId(entry) === known && known && freeRowId(known, entry.file) === known) {
    savePluginChoice(known, true)
  }

  entry.off = !id && options.turnOn

  if (!options.turnOn || id || !failed) {
    entry.wanted = undefined
  }
}

/** Load one disk plugin, or list it as off without importing it. Returns false when the entry file could not
 *  be read (vanished mid-read) so the caller can reconcile/unload the registration instead of retaining a
 *  live ghost for a missing entry. *unasked*: nobody here asked for it now, so an installed package's page stays
 *  until this window has no draft. Whoever saves a file of their own sees it at once. */
async function loadDiskPlugin(entry: DiskPlugin, unasked = false): Promise<boolean> {
  const pending = Symbol(entry.origin)
  entry.pending = pending
  const current = () => disk.get(entry.file) === entry && entry.pending === pending
  const { identity, marker, problem, source } = await readDiskFolder(entry)

  if (!current()) {
    return true
  }

  const declared = source instanceof Error ? null : staticPluginId(source, codeRanges(source))
  const first = Boolean(entry.wanted && !entry.wanted.plugin)
  bindRequest(entry, source, declared)

  if (problem || (source instanceof Error && !(source instanceof PluginSourceOversizeError))) {
    return deferDiskPlugin(entry, { marker, problem, source }, Boolean(entry.wanted))
  }

  Object.assign(entry, identity, { marker })
  entry.declaredId = declared

  const turnOn = requested(entry, source, first)
  const off = turnOn ? null : await offReason(entry)

  if (!current()) {
    return true
  }

  if (off === 'unsettled') {
    leaveUnsettled(entry)

    return true
  }

  if (off) {
    entry.unsettled = 0
    entry.switchedOff = false
    publishOffDiskPlugin(entry)

    return true
  }

  const options = {
    ...identity,
    failureRow: turnOn ? rowsOf(entry.file)[0] : undefined,
    file: entry.file,
    handle: diskHandle(entry),
    turnOn
  }

  if (source instanceof Error) {
    // An oversize source is a REAL failure the user must see (the silent
    // shape was the bug: a truncated file evaluated as a syntax error, or
    // worse, as half a plugin). It is a completed read of an existing file,
    // so report it and keep the registration (true) — everything else is a
    // file vanishing mid-read, where false lets the caller reconcile/unload.
    entry.unsettled = 0
    console.error(`[plugins] ${entry.origin}: ${source.message}`)
    publishLoadFailure(entry.origin, options, source)

    return true
  }

  let replaced = false

  const confirm = async (): Promise<boolean> => {
    const now = current() ? await readDiskFolder(entry) : null
    replaced = Boolean(now) && (now?.source !== source || now?.marker !== marker)

    // The last look before the old page goes: they may have begun to type while the new one was read.
    if (unasked && current() && !replaced && entry.packageName && !entry.sourceFile && hasDraft()) {
      await untilNoDraft()

      return confirm()
    }

    return current() && !replaced
  }

  await importDiskPlugin(entry, source, { ...options, confirm }, current)

  if (current()) {
    if (replaced) {
      leaveUnsettled(entry)
    } else {
      entry.unsettled = 0
    }
  }

  return true
}

async function resolveDiskPluginEntry(
  desktop: Window['hermesDesktop'],
  folderPath: string,
  segments: readonly string[]
): Promise<string | null> {
  let currentDir = folderPath

  for (let index = 0; index < segments.length; index += 1) {
    const { entries, error } = await desktop.readDir(currentDir)

    if (error) {
      throw new Error(error)
    }

    const entry = entries.find(candidate => candidate.name === segments[index])

    if (!entry) {
      return null
    }

    const last = index === segments.length - 1

    if (last) {
      return entry.isDirectory ? null : entry.path
    }

    if (!entry.isDirectory) {
      return null
    }

    currentDir = entry.path
  }

  return null
}

/** Bind (or, on a manual reload, re-bind) the hot-reload watch for one entry.
 *  An atomic directory replacement leaves the old watch attached to the
 *  unlinked inode, so a forced reload must drop it and watch the current file. */
async function watchDiskPluginFile(desktop: NonNullable<Window['hermesDesktop']>, record: DiskPlugin): Promise<void> {
  if (record.watchId) {
    void desktop.stopPreviewFileWatch(record.watchId)
    record.watchId = null
  }

  try {
    const watch = await desktop.watchPreviewFile(record.file)

    // Structured "folder gone" answer — nothing to watch; the poll still
    // reconciles new folders and edits need a manual reload.
    record.watchId = isReadFileErrorResult(watch) ? null : watch.id
  } catch {
    // Unwatchable — the poll still reconciles new folders; edits need a
    // manual "Reload desktop plugins".
  }
}

/** Watch a linked dev package's SOURCE `plugin.js`. Without it the developer
 *  edits their checkout while the app keeps running the copy in
 *  `desktop-plugins/` — the copy is only refreshed on Rescan or restart. */
async function watchDiskPluginSource(desktop: NonNullable<Window['hermesDesktop']>, record: DiskPlugin): Promise<void> {
  if (record.sourceWatchId && record.sourceWatchFile === record.sourceFile) {
    return
  }

  // A copy adopted from another checkout (or one no longer linked): its saves come from elsewhere now.
  if (record.sourceWatchId) {
    void desktop.stopPreviewFileWatch(record.sourceWatchId)
    record.sourceWatchId = null
  }

  if (!record.sourceFile) {
    return
  }

  record.sourceWatchFile = record.sourceFile

  try {
    const watch = await desktop.watchPreviewFile(record.sourceFile)

    record.sourceWatchId = isReadFileErrorResult(watch) ? null : watch.id
  } catch {
    record.sourceWatchId = null
  }
}

/** Whether a package's folder holds another copy than the one loaded from it. */
async function hasNewCopy(desktop: NonNullable<Window['hermesDesktop']>, record: DiskPlugin): Promise<boolean> {
  const marker = (await readFolderFiles(desktop, record.dir, [PACKAGE_MARKER]))?.[0]

  return typeof marker === 'string' && marker !== record.marker
}

/** A package's half changed (a linked source was saved, or an update replaced it): copy it over the app-root
 *  half (Electron's reconcile — the one writer of that folder), then reload every copy that is not the one
 *  running here and re-bind its watch, which the folder swap orphaned. The marker tells a copy another window
 *  made. Every other plugin keeps running untouched. */
export async function resyncDiskPlugins(): Promise<void> {
  const desktop = window.hermesDesktop

  if (!desktop?.reconcileDesktopPlugins) {
    return
  }

  const touched = new Set((await desktop.reconcileDesktopPlugins().catch(() => [])) ?? [])

  for (const record of disk.values()) {
    if (!record.unsettled && !touched.has(parentDir(record.file)) && !(await hasNewCopy(desktop, record))) {
      continue
    }

    if (await loadDiskPlugin(record, true)) {
      await watchDiskPluginFile(desktop, record)
    } else {
      void scanDiskPlugins()
    }
  }
}

/** Reconcile the disk root with the inventory. `reloadKnown` (the manual
 *  "Reload desktop plugins" command) also re-reads every already-known entry
 *  file: an installer that atomically replaces a plugin folder keeps the
 *  same path, so the fs watch on the old inode never fires and the stale
 *  module would otherwise stay live until restart (#91503). */
async function scanDiskPlugins(reloadKnown = false): Promise<void> {
  const desktop = window.hermesDesktop

  if (!desktop) {
    return
  }

  // Scans never overlap. A background tick (the 5s poll, a watch event) is dropped while one runs: the
  // running scan covers it. A reload is waited for instead: its caller (an install that just landed or
  // adopted a folder) reads the inventory straight after, which the running scan may have read too early.
  while (scanInFlight) {
    if (!reloadKnown) {
      return
    }

    await scanInFlight
  }

  scanInFlight = scanOnce(desktop, reloadKnown).finally(() => {
    scanInFlight = null
  })

  return scanInFlight
}

async function scanOnce(desktop: NonNullable<Window['hermesDesktop']>, reloadKnown: boolean): Promise<void> {
  try {
    const roots = await diskRoots()

    if (roots.length === 0) {
      return
    }

    const seen = new Set<string>()
    let unread = false
    foldersUnread = true

    for (const root of roots) {
      let entries

      try {
        const listing = await desktop.readDir(root.dir)
        entries = listing.entries

        if (listing.error) {
          unread = true
        } else {
          forgetGoneFolders(root, entries)
        }
      } catch {
        unread = true

        continue // Root missing (no plugins yet) — the poll/watch reconciles.
      }

      // Listing order is filesystem order; sorted so duplicate-id ownership
      // (first loaded wins) is the same on every launch.
      const folders = entries.filter(e => e.isDirectory).sort((a, b) => a.name.localeCompare(b.name))

      for (const dir of folders) {
        let file: string | null

        try {
          file = await resolveDiskPluginEntry(desktop, dir.path, root.entrySegments)
        } catch {
          unread = true

          continue // Folder changed during the metadata walk; the next tick reconciles.
        }

        if (!file) {
          continue // Ordinary agent package with no Desktop half — not an error.
        }

        seen.add(file)

        const known = disk.get(file)

        if (known) {
          if (reloadKnown) {
            known.unsettled = 0
          }

          if (reloadKnown || (known.unsettled && known.unsettled <= SETTLE_RETRIES)) {
            // This reads again what the folder is: an install can change that after it loaded (a catalog
            // install adopting a copy an older build left, a Force reinstall that makes it a package's half
            // or a standalone plugin), or the card keeps offering Install until restart.
            if (await loadDiskPlugin(known)) {
              await watchDiskPluginFile(desktop, known)
              await watchDiskPluginSource(desktop, known)
            }
          }

          continue
        }

        const record: DiskPlugin = {
          dir: dir.path,
          file,
          id: null,
          origin: dir.name,
          root,
          sourceWatchId: null,
          watchId: null
        }

        disk.set(file, record)

        if (!(await loadDiskPlugin(record))) {
          disk.delete(file)
          unread = true

          continue
        }

        await watchDiskPluginFile(desktop, record)
        await watchDiskPluginSource(desktop, record)
      }
    }

    foldersUnread = unread

    // Folder deleted -> plugin gone, cleanly (inventory row included).
    for (const [file, record] of disk) {
      if (seen.has(file)) {
        continue
      }

      retireDiskPlugin(file, record)
    }
  } catch {
    // No plugin roots (or no gateway yet) — nothing to reconcile.
  }
}

/** Forget what the plugins of *root* that are no longer in it exported, from one complete listing of it: a
 *  folder that was renamed or deleted must not count as another plugin with the same id. */
function forgetGoneFolders(root: DiskRoot, entries: { name: string; path: string }[]): void {
  const roots = new Set([root.dir.replace(/[\\/]+$/, ''), ...entries.map(entry => parentDir(entry.path))])

  for (const file of Object.keys(diskPluginFolders())) {
    const name = parentDir(file).slice(rootOf(file).length + 1)

    // An installer replaces a folder by removing it and moving `.<name>.staging-*` into its place.
    const present = entries.some(entry => entry.name === name || entry.name.startsWith(`.${name}.staging-`))

    if (roots.has(rootOf(file)) && !present) {
      forgetDiskPluginFolder(file)
    }
  }
}

/** Whether another plugin has *id*, or may have it: a row named after a folder says nothing about its id. */
function mayBeOthers(id: string, file: string): boolean {
  const folders = diskPluginFolders()
  const row = $pluginRecords.get()[id]

  return (
    Boolean(row && row.file !== file && !disk.has(row.file ?? '')) ||
    Object.keys(folders).some(other => other !== file && folders[other].id === id && !disk.get(other)?.declaredId) ||
    [...disk.values()].some(
      other =>
        other.file !== file && [other.id, other.declaredId ?? folders[other.file]?.id ?? other.origin].includes(id)
    )
  )
}

/** The id whose grants are this folder's, or null when that cannot be told: that of the loaded plugin, else the
 *  one its text declares, else the one it exported last time, else its folder's name when the choice saved
 *  under that name is what keeps it off. Never one that is, or may be, another plugin's. */
function grantId(record: DiskPlugin): null | string {
  const { declaredId, file, origin } = record

  if (record.id) {
    return record.id
  }

  const named = record.off && savedPluginChoice(origin) === false ? origin : null
  const id = declaredId ?? diskPluginFolders()[file]?.id ?? named

  return id && !mayBeOthers(id, file) ? id : null
}

/** The id a folder's plugin has by its last load or its text, or undefined when only its module can tell. */
function knownId(record: DiskPlugin): string | undefined {
  const shadowed = rowsOf(record.file).find(row => row.id.endsWith(SHADOWED))

  return (
    record.id ?? record.declaredId ?? diskPluginFolders()[record.file]?.id ?? shadowed?.id.slice(0, -SHADOWED.length)
  )
}

/** The id whose grants go when this folder does: its `grantId`, unless that was only read from the folder while
 *  another folder's id is unknown, and so may be the same. */
function clearableId(record: DiskPlugin): null | string {
  const id = grantId(record)

  if (id === (record.id ?? diskPluginFolders()[record.file]?.id)) {
    return id
  }

  return foldersUnread || [...disk.values()].some(other => other !== record && !knownId(other)) ? null : id
}

const diskPluginOfRow = (rowId: string) => disk.get($pluginRecords.get()[rowId]?.file ?? '')

/** The id whose folder and page access uninstalling row *rowId* clears, or null when it is not certain. */
export function removablePluginGrantId(rowId: string): null | string {
  const record = diskPluginOfRow(rowId)

  return record ? clearableId(record) : pluginGrantId(rowId)
}

/** The file of row *rowId* when uninstalling it can leave access behind, because the id that is under cannot be
 *  told for certain; else null. */
export function unidentifiedPluginFile(rowId: string): null | string {
  const record = diskPluginOfRow(rowId)

  return record && (!knownId(record) || (grantId(record) && !clearableId(record))) ? record.file : null
}

/** The file of row *rowId* and the id it exported last time, when uninstalling it clears another id's access or
 *  none (its text declares another plugin by now); else null. */
export function earlierPluginId(rowId: string): null | { file: string; id: string } {
  const record = diskPluginOfRow(rowId)
  const id = record && diskPluginFolders()[record.file]?.id

  return id && id !== clearableId(record) ? { file: record.file, id } : null
}

export const isDiskPluginInstalled = (file: string): boolean => disk.has(file)

/** How long to wait for a scan to end before going by what it found so far. */
const SCAN_WAIT_MS = 30_000

/** Every id an installed plugin has or, going by its folder, may have, once no scan is under way. *certain*: no
 *  installed plugin's id is unknown, so an id that is not among them is no installed plugin's. *complete*: false
 *  when a scan did not end in time, so installed plugins can be missing. */
export async function pluginIdsInUse(): Promise<{ certain: boolean; complete: boolean; ids: Set<string> }> {
  let complete = true
  let timer: ReturnType<typeof setTimeout> | undefined

  const late = new Promise<void>(resolve => {
    timer = setTimeout(() => {
      complete = false
      resolve()
    }, SCAN_WAIT_MS)
  })

  while (scanInFlight && complete) {
    await Promise.race([scanInFlight, late])
  }

  clearTimeout(timer)

  const ids = new Set(Object.values(diskPluginFolders()).map(folder => folder.id))
  let certain = complete && !foldersUnread

  for (const row of Object.values($pluginRecords.get())) {
    if (!disk.has(row.file ?? '')) {
      ids.add(row.id)
    }
  }

  for (const record of disk.values()) {
    const id = knownId(record)
    const names = id ? [id, record.declaredId] : [record.origin, record.packageName]
    certain &&= Boolean(id)
    names.forEach(name => name && ids.add(name))
  }

  return { certain, complete, ids }
}

/** Forget a disk entry whose folder is gone: unload its registration, drop
 *  its inventory rows and its preview-script grants, stop its file watch. */
function retireDiskPlugin(file: string, record: DiskPlugin): void {
  const id = clearableId(record)

  if (id) {
    // A later plugin reusing this id must ask the user again, never inherit.
    forgetPluginPreviewAccess(id)
  }

  if (record.id) {
    unloadRuntimePlugin(record.id)
  }

  rowsOf(file).forEach(row => dropPlugin(row.id))

  if (record.watchId) {
    void window.hermesDesktop?.stopPreviewFileWatch(record.watchId)
  }

  if (record.sourceWatchId) {
    void window.hermesDesktop?.stopPreviewFileWatch(record.sourceWatchId)
  }

  disk.delete(file)
}

/** Uninstall a STANDALONE disk plugin (Capabilities → Plugins trash button):
 *  Electron deletes `<root>/<folder>` (containment enforced there), then the
 *  entry is retired here so the pane/commands vanish without waiting for the
 *  next scan. Unified-package halves are not addressable this way — the agent
 *  uninstall prunes them. Resolves with the failure reason instead of throwing. */
export async function uninstallDiskPlugin(
  pluginId: string,
  /** How the folder goes away. Native Desktop deletes it in Electron; a browser-hosted tab has no disk
   *  of its own and passes the backend that serves it (`plugins.manage remove_desktop`). */
  removeDesktop?: (payload: { name: string }) => Promise<{ ok: boolean; error?: string }>
): Promise<{ ok: boolean; error?: string }> {
  const rowFile = $pluginRecords.get()[pluginId]?.file

  const found = [...disk.entries()].find(
    ([file, record]) => file === rowFile || (!rowFile && (record.id === pluginId || record.origin === pluginId))
  )

  if (!found) {
    return { ok: false, error: 'not an installed desktop plugin' }
  }

  const [file, record] = found
  const remove = removeDesktop ?? window.hermesDesktop?.removeDesktopPlugin

  if (!remove) {
    return { ok: false, error: 'this Hermes Desktop build cannot remove desktop plugins — delete the folder by hand' }
  }

  // Read first: a scan that sees the folder go may retire the entry before this resolves.
  const id = clearableId(record)
  const result = await remove({ name: record.origin })

  if (!result?.ok) {
    return { ok: false, error: result?.error ?? 'unknown error' }
  }

  retireDiskPlugin(file, record)
  forgetDiskPluginFolder(file)

  // A reinstall under the same id must ask for its folders again (ctx.files).
  // A revoke that fails is reported: the plugin's row is gone, so the user
  // could not revoke it there any more.
  if (id) {
    try {
      await window.hermesDesktop?.pluginFiles?.revoke(id)
    } catch (error) {
      return {
        ok: false,
        error: `removed, but its folder access could not be revoked: ${error instanceof Error ? error.message : String(error)}`
      }
    }
  }

  return { ok: true }
}

/** Manual rescan (the ⌘K "Reload desktop plugins" fallback) — re-reads
 *  known entries too, unlike the fs-watch/poll reconcile. */
export const discoverRuntimePlugins = (): Promise<void> => scanDiskPlugins(true)

/** Start the self-maintaining disk door: initial scan, per-file hot reload,
 *  fs-watched folder reconciliation (poll fallback on older shells). Idempotent. */
export function watchRuntimePlugins(): void {
  const desktop = window.hermesDesktop

  if (watching || !desktop) {
    return
  }

  watching = true
  $diskPluginsScanPending.set(true)

  const dirWatchIds = new Set<string>()
  const watchedDirs = new Set<string>()

  desktop.onPreviewFileChanged(({ id }) => {
    // Directory tick: a plugin folder appeared or vanished — reconcile.
    if (dirWatchIds.has(id)) {
      void scanDiskPlugins()

      return
    }

    for (const record of disk.values()) {
      if (record.sourceWatchId === id) {
        void resyncDiskPlugins()

        return
      }

      if (record.watchId === id) {
        void loadDiskPlugin(record, true).then(readable => {
          if (!readable) {
            void scanDiskPlugins()
          }
        })

        return
      }
    }
  })

  // True only when EVERY root is fs-watched — a partially watched set keeps
  // the poll alive so unwatched roots still reconcile new/removed folders.
  const startDirWatches = async (): Promise<boolean> => {
    if (!desktop.watchDirectory) {
      return false
    }

    const roots = await diskRoots()

    if (roots.length === 0) {
      return false
    }

    let all = true

    for (const root of roots) {
      if (watchedDirs.has(root.dir)) {
        continue
      }

      try {
        dirWatchIds.add((await desktop.watchDirectory(root.dir)).id)
        watchedDirs.add(root.dir)
      } catch {
        // Dir missing or unwatchable — the poll covers it and retries here.
        all = false
      }
    }

    return all
  }

  let lastPollAt = Date.now()
  void scanDiskPlugins().then(() => $diskPluginsScanPending.set(false))
  void startDirWatches().then(watched => {
    if (watched) {
      return
    }

    let retired = false
    const retireFallbackPoll = () => {
      if (retired) {
        return
      }

      retired = true
      window.clearInterval(timer)
      window.removeEventListener('focus', onWindowReturn)
      document.removeEventListener('visibilitychange', onWindowReturn)
    }

    const runFallbackPoll = () => {
      // Older shells / Webapp without watchDirectory fall back to this poll.
      // Skip while unfocused or hidden (macOS keeps a background BrowserWindow
      // "visible") so an idle window does not issue root/list pairs for nothing.
      if (document.visibilityState !== 'visible' || !document.hasFocus()) {
        return
      }

      lastPollAt = Date.now()
      void scanDiskPlugins()

      // A root may have appeared since — upgrade to the watches and retire
      // this poll once every root is covered.
      void startDirWatches().then(upgraded => {
        if (upgraded) {
          retireFallbackPoll()
        }
      })
    }

    // Catch up promptly when the user returns from dropping/installing a plugin
    // externally, while coalescing rapid focus/blur flickers.
    const onWindowReturn = () => {
      if (Date.now() - lastPollAt < 5_000) {
        return
      }

      runFallbackPoll()
    }

    const timer = window.setInterval(runFallbackPoll, DISK_POLL_MS)
    window.addEventListener('focus', onWindowReturn)
    document.addEventListener('visibilitychange', onWindowReturn)
  })
}
