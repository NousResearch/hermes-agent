import { hyphenatedSlashName, lookupSlashName } from '@hermes/shared/slash'

import { translateNow } from '@/i18n/runtime'
import { peekCachedSlashCompletion } from '@/lib/slash-completion-cache'

import {
  canonicalSlashName,
  isSlashAliasName,
  normalizeSlashCommand as normalizeCommand,
  submittedSlashName
} from './desktop-slash-names'
import desktopSlashRegistry from './desktop-slash-registry.json'

export interface CommandsCatalogSection {
  name: string
  pairs: [string, string][]
}

export interface CommandCatalogMeta {
  argument_mode?: 'mixed' | 'options' | 'text' | null
  desktop?: string | null
  /** Subcommands the desktop surface may offer and forward; absent = all. */
  desktop_subcommands?: readonly string[] | null
}

export interface CommandsCatalogLike {
  canon?: Record<string, string>
  categories?: CommandsCatalogSection[]
  commands?: Record<string, CommandCatalogMeta>
  pairs?: [string, string][]
  /** `/old` (lowercase, hyphen spelling) -> localized notice naming its replacement. Retired names
   *  are absent from `pairs`/`canon`/`commands`; typing one shows the notice and runs nothing. */
  retired?: Record<string, string>
  skill_count?: number
  skills?: SkillCatalogMap
  warning?: string
}

/**
 * Per-skill ranking data from `commands.catalog`, keyed by slash command.
 * Absent on older backends — every helper below degrades to "no ranking,
 * hide nothing".
 */
export interface SkillCatalogEntry {
  /** Where the skill came from; matches `/api/skills` provenance ('agent' = 'local'). */
  origin?: 'bundled' | 'hub' | 'local'
  /** Observed activity (use + view + patch) — the same number Capabilities shows. */
  usage?: number
}

export type SkillCatalogMap = Record<string, SkillCatalogEntry>

export interface DesktopSlashCompletion {
  display: string
  meta: string
  text: string
}

export interface DesktopThemeCommandOption {
  description: string
  label: string
  name: string
}

/**
 * Local client action a command resolves to. Each id maps to exactly one
 * handler in the dispatcher (`use-prompt-actions`), so adding a command never
 * means adding a branch to a switch ladder — you add a row here + a handler
 * keyed by the id.
 */
export type DesktopActionId =
  | 'agents'
  | 'background'
  | 'backup'
  | 'branch'
  | 'browser'
  | 'btw'
  | 'compress'
  | 'config'
  | 'export'
  | 'handoff'
  | 'hatch'
  | 'help'
  | 'history'
  | 'import'
  | 'journey'
  | 'new'
  | 'palette'
  | 'pet'
  | 'profile'
  | 'queue'
  | 'reasoning'
  | 'retry'
  | 'rollback'
  | 'save'
  | 'skin'
  | 'steer'
  | 'stop'
  | 'timestamps'
  | 'title'
  | 'undo'
  | 'wake'
  | 'yolo'

/** A command fulfilled by opening a desktop overlay picker. */
export type DesktopPickerId = 'model' | 'session'

/** Why a known Hermes command has no desktop UI surface. */
export type DesktopUnavailableReason = 'advanced' | 'composer-voice' | 'messaging' | 'settings' | 'terminal'

/**
 * How the desktop fulfils a command. This is the single discriminator the
 * dispatcher, popover, pills, and pickers all read — no parallel block-lists.
 *
 * - `action`     → handled by a local client handler (new chat, branch, …)
 * - `picker`     → opens an overlay (`/model`, `/resume`); a typed arg is
 *                  resolved by that picker instead of falling through
 * - `rpc`        → dedicated gateway RPC named on the surface. The dispatcher
 *                  calls it directly with the params built by `buildParams`,
 *                  bypassing `slash.exec` / `command.dispatch`. Reserved for
 *                  commands that have a first-class RPC handler in
 *                  `tui_gateway/server.py` (e.g. `/save` → session.save).
 * - `exec`       → runs on the backend via slash.exec / command.dispatch and
 *                  renders its text output inline. Only commands WITHOUT a
 *                  dedicated RPC should stay here.
 * - `unavailable`→ a known command with genuinely no desktop UI (terminal-only,
 *                  messaging-only, …); shows a reason instead of executing
 */
export type DesktopCommandSurface =
  | { kind: 'action'; action: DesktopActionId }
  | { kind: 'picker'; picker: DesktopPickerId }
  | {
      kind: 'rpc'
      rpc: string
      timeoutMs?: number
      buildParams: (ctx: SlashCommandBuildCtx) => Record<string, unknown>
    }
  | { kind: 'exec' }
  | { kind: 'unavailable'; reason: DesktopUnavailableReason }

/**
 * Inputs a `buildParams` function receives. The dispatcher passes session id,
 * the typed arg, and the canonical command name so handlers can construct
 * the exact JSON the gateway method expects.
 */
export interface SlashCommandBuildCtx {
  arg: string
  command: string
  name: string
  sessionId: string
}

/**
 * How arguments behave in the Desktop composer.
 *
 * - `options` → a finite completion list; picking or fully typing an option may
 *               commit the complete directive as a chip.
 * - `text`    → arbitrary prose; the command and its argument stay editable.
 * - `mixed`   → offers subcommand completions but also accepts arbitrary prose.
 */
export type DesktopSlashArgumentMode = 'mixed' | 'options' | 'text'

export interface DesktopCommandSpec {
  /** Canonical command, leading slash included (e.g. `/resume`). */
  name: string
  /** Popover/help label; omitted for unavailable commands (never surfaced). */
  description?: string
  aliases?: string[]
  surface: DesktopCommandSurface
  /**
   * Hide from the slash popover / completions while still letting it execute.
   * Used for picker commands reachable from chrome (the model picker lives on
   * the status bar), so the popover doesn't dead-end on inline completion.
   */
  hidden?: boolean
  /** Composer behavior for text following the command token. */
  argumentMode?: DesktopSlashArgumentMode
  /**
   * Subcommands (first argument token) the desktop may forward when the
   * command is exec-routed. Absent = the whole family is allowed. Registry
   * commands declare this as `desktop_subcommands` so a desktop-relevant
   * review slice can be exposed without widening CLI-hub mutations
   * (e.g. `/skills install`).
   */
  desktopSubcommands?: readonly string[]
}

const exec = (): DesktopCommandSurface => ({ kind: 'exec' })
const action = (id: DesktopActionId): DesktopCommandSurface => ({ kind: 'action', action: id })
const picker = (id: DesktopPickerId): DesktopCommandSurface => ({ kind: 'picker', picker: id })
const unavailable = (reason: DesktopUnavailableReason): DesktopCommandSurface => ({ kind: 'unavailable', reason })

/**
 * Route a command directly to its dedicated gateway RPC. Prefer this over
 * `exec()` whenever `tui_gateway/server.py` exposes a `@method(...)` for the
 * command — bypassing `slash.exec` keeps the path short and the response
 * structured.
 *
 * The dispatcher calls `requestGateway(surface.rpc, surface.buildParams(ctx))`
 * and then runs `renderRpcResult` to format the response.
 */
const rpc = (
  rpcName: string,
  buildParams: (ctx: SlashCommandBuildCtx) => Record<string, unknown>,
  timeoutMs?: number
): DesktopCommandSurface => ({ kind: 'rpc', rpc: rpcName, timeoutMs, buildParams })

/**
 * Local desktop overlay — actions, pickers, and dedicated RPCs the Electron
 * client owns. Registry commands without a row here are `exec` unless the
 * catalog marks them unavailable/hidden. New commands and plugins declare
 * `argument_mode` / `desktop` on the Python registry instead of adding a row.
 */
const DESKTOP_COMMAND_SPECS: readonly DesktopCommandSpec[] = [
  // Local client actions
  { name: '/new', description: 'Start a new desktop chat', aliases: ['/reset', '/clear'], surface: action('new') },
  {
    name: '/stop',
    description: 'Stop the active turn and background processes',
    surface: action('stop')
  },
  {
    name: '/branch',
    description: 'Branch the latest message into a new chat',
    aliases: ['/fork'],
    surface: action('branch')
  },
  { name: '/yolo', description: 'Toggle YOLO — auto-approve dangerous commands', surface: action('yolo') },
  {
    name: '/reasoning',
    description: 'Reasoning effort or display [<level> [--global]|show|hide|full|clamp]',
    surface: action('reasoning'),
    argumentMode: 'options'
  },
  {
    name: '/wake',
    description: 'Control the desktop wake-word listener [on|off|status]',
    surface: action('wake'),
    argumentMode: 'options'
  },
  {
    name: '/handoff',
    description: 'Hand off this session to a messaging platform',
    surface: action('handoff'),
    argumentMode: 'options'
  },
  {
    name: '/profile',
    description: 'Switch the active Hermes profile',
    surface: action('profile'),
    argumentMode: 'options'
  },
  {
    name: '/skin',
    description: 'Switch desktop theme or cycle to the next one',
    surface: action('skin'),
    argumentMode: 'options'
  },
  { name: '/title', description: 'Rename the current session', surface: action('title'), argumentMode: 'text' },
  { name: '/help', description: 'Show desktop slash commands', surface: action('help') },
  {
    name: '/browser',
    description: 'Manage the agent browser [connect|disconnect|status]',
    surface: action('browser'),
    argumentMode: 'options'
  },
  {
    name: '/journey',
    description: 'Open the memory graph — skills + memories over time',
    aliases: ['/learning', '/memory-graph'],
    surface: action('journey')
  },

  // Overlay pickers
  {
    name: '/model',
    description: 'Switch the model for this session',
    surface: picker('model'),
    hidden: true,
    argumentMode: 'text'
  },
  {
    name: '/resume',
    description: 'Resume a saved session',
    surface: picker('session'),
    // `mixed`, not `options`: the argument is a free-text search the picker
    // fuzzy-matches against titles and previews, so multi-word queries have to
    // stay typeable. Its completion list also always carries a trailing
    // "Browse all sessions…" action row, which meant Space-to-accept could
    // never fall through — the first space wiped the composer and threw the
    // user into the overlay.
    argumentMode: 'mixed'
  },

  // /compress must be an action (session.compress RPC), not exec: the slash
  // worker route times out on large sessions (30s WS / 45s pipe) before the
  // LLM summarise call finishes, then command.dispatch surfaces a bogus
  // "not a quick/plugin/skill command: compress" (#44456).
  {
    name: '/compress',
    description: 'Compress this conversation context',
    aliases: ['/compact'],
    surface: action('compress'),
    argumentMode: 'text'
  },
  // /btw must be an action (prompt.btw RPC), not exec: the slash worker
  // prints the answer after process_command returns, so Desktop only ever
  // saw the acknowledgement (#99065). The answer arrives as btw.complete.
  {
    name: '/btw',
    description: 'Ask a side question about this conversation without interrupting it',
    surface: action('btw'),
    argumentMode: 'text'
  },
  // /bg (alias /background) must be an action (prompt.background RPC — the
  // TUI's path), not exec: the slash worker's HermesCLI prints the completion
  // from a fire-and-forget thread after process_command already returned,
  // past the worker's stdout capture window, so the result never reached the
  // desktop conversation that started the task (#97635, #57444).
  {
    name: '/bg',
    description: 'Run a prompt in a background session',
    aliases: ['/background'],
    surface: action('background'),
    argumentMode: 'text'
  },
  // /undo /retry /steer /queue must be actions, not exec: the shared gateway refuses them as
  // slash.exec. They run on the owner's canonical verbs like the Ink TUI (session.mutate rewind,
  // session.steer) and on the composer's next-turn queue (slash-session-commands.ts).
  { name: '/undo', description: 'Back up N user turns and re-prompt (default 1)', surface: action('undo') },
  { name: '/retry', description: 'Retry the last message (resend to agent)', surface: action('retry') },
  {
    name: '/steer',
    description: 'Inject a message after the next tool call without interrupting',
    aliases: ['/s'],
    surface: action('steer'),
    argumentMode: 'text'
  },
  {
    name: '/queue',
    description: 'Queue a prompt for the next turn',
    aliases: ['/q'],
    surface: action('queue'),
    argumentMode: 'text'
  },
  {
    name: '/pet',
    description: 'Toggle or adopt a petdex mascot (/pet, /pet list, /pet boba)',
    surface: action('pet'),
    argumentMode: 'options'
  },
  // Older backends (no catalog `retired`) still advertise /hatch; a current one retires it to
  // `/pet hatch`, and the dispatcher answers its notice before reaching this row.
  {
    name: '/hatch',
    description: 'Generate a new pet (opens the pet generator)',
    aliases: ['/generate-pet'],
    surface: action('hatch'),
    argumentMode: 'text'
  },
  // T11: commands the shared gateway refuses as slash.exec (or Desktop marked terminal-only), on the
  // owner's existing verbs (slash-desktop-commands.ts).
  {
    name: '/rollback',
    description: 'List, diff or restore filesystem checkpoints [list|diff <n>|<n> [file] [--all]]',
    surface: action('rollback'),
    argumentMode: 'text'
  },
  {
    name: '/agents',
    description: 'Show active subagents and background processes',
    aliases: ['/tasks'],
    surface: action('agents')
  },
  { name: '/config', description: 'Show current configuration', surface: action('config') },
  { name: '/history', description: 'Show conversation history', surface: action('history') },
  // /save renders on the owner (session.export) and writes on this machine through Electron: the
  // gateway may be remote, so it never writes the client's file (T11).
  {
    name: '/save',
    description: 'Save the transcript to a file [json|md|html] [filename] [redact]',
    surface: action('save'),
    argumentMode: 'text'
  },
  // `/backup export|import` keep the desktop's native profile-archive flows (file dialogs on this
  // machine); `snapshot …` is CLI-only, so any other form answers with the usage line; the catalog's
  // localized description is shown. Older
  // backends (no catalog `retired`) still name the flows `/export` and `/import`; a current one
  // retires them, and the dispatcher answers its notice before reaching these rows.
  { name: '/backup', surface: action('backup'), argumentMode: 'mixed', desktopSubcommands: ['export', 'import'] },
  {
    name: '/export',
    description: 'Export a profile to a shareable archive',
    surface: action('export'),
    argumentMode: 'text'
  },
  { name: '/import', description: 'Import a shared profile archive as a new profile', surface: action('import') },
  {
    name: '/timestamps',
    description: 'Toggle message timestamps [on|off|status]',
    aliases: ['/ts'],
    surface: action('timestamps'),
    argumentMode: 'options'
  },
  { name: '/palette', description: 'Open the command palette', surface: action('palette') },
  {
    name: '/status',
    description: 'Show current session status',
    surface: rpc('session.status', ctx => ({ session_id: ctx.sessionId }))
  },
  {
    // Keep this explicit so a current Desktop can review staged writes even
    // when connected to an older backend whose catalog still says the Skills
    // sidebar owns the command. The sidebar manages installed skills; it does
    // not expose the write-approval queue (#98330).
    name: '/skills',
    description: 'Review staged skill writes and approval mode',
    surface: exec(),
    argumentMode: 'options',
    desktopSubcommands: ['pending', 'approve', 'reject', 'diff', 'approval']
  }
]

/**
 * Offline fallback for the registry's `desktop=` metadata, dumped from
 * `hermes_cli/commands.py::desktop_surface_registry` by
 * `scripts/dump_desktop_slash_registry.py`. The live `commands.catalog` answers
 * first (`specFromCatalog`); this copy only covers the gap before the backend
 * replies. A Python test and `desktop-slash-commands.test.ts` both fail when
 * the JSON drifts from either side, so the Python registry stays the single
 * place a command's desktop disposition is authored.
 */
const REGISTRY_DESKTOP_SURFACE: Readonly<Record<string, string | null>> = desktopSlashRegistry

/**
 * Commands the Python registry has never heard of, so they cannot ride the
 * dump above. `/density`, `/details`, `/logs`, `/mouse` are Ink-process-local
 * display toggles handled inside `ui-tui/src/app/slash/commands/core.ts`
 * (three are advertised through `tui_gateway/server.py::_TUI_EXTRA`); `/pets`
 * is the plural typo of the desktop's own `/pet` action and points at the
 * sidebar instead of falling through as an unknown skill.
 */
export const TS_ONLY_NO_DESKTOP_SURFACE: Record<DesktopUnavailableReason, readonly string[]> = {
  advanced: [],
  'composer-voice': [],
  messaging: [],
  settings: ['/pets'],
  terminal: ['/density', '/details', '/logs', '/mouse']
}

const LOCAL_SPEC_NAMES = new Set(DESKTOP_COMMAND_SPECS.flatMap(spec => [spec.name, ...(spec.aliases ?? [])]))

/** Registry rows the local table doesn't already curate. A row with a real
 *  unavailability reason blocks the command; a `null` row is an OFFERED
 *  built-in (`/context`, `/usage`, …) and becomes a plain `exec` spec, so the
 *  desktop recognizes every registry command offline — otherwise, before the
 *  first `commands.catalog` round-trip (or against an older gateway whose
 *  `complete.slash` rows carry no `kind`), `/context` read as a skill: Skills
 *  group in the popover, skill chip on paste, extension dispatch (#116159).
 *  `hidden` (e.g. `/model`) is a popover flag on an executable command and is
 *  read from the live catalog by `specFromCatalog`; a local spec always wins
 *  over the dump. */
function registryDerivedSpecs(): DesktopCommandSpec[] {
  return Object.entries(REGISTRY_DESKTOP_SURFACE).flatMap(([name, value]) => {
    if (LOCAL_SPEC_NAMES.has(name)) {
      return []
    }

    if (value === null) {
      return [{ name, surface: exec() }]
    }

    const reason = asUnavailableReason(value)

    return reason ? [{ name, surface: unavailable(reason) }] : []
  })
}

const ALL_SPECS: readonly DesktopCommandSpec[] = [
  ...DESKTOP_COMMAND_SPECS,
  ...registryDerivedSpecs(),
  ...(Object.entries(TS_ONLY_NO_DESKTOP_SURFACE) as [DesktopUnavailableReason, readonly string[]][]).flatMap(
    ([reason, names]) => names.map(name => ({ name, surface: unavailable(reason) }))
  )
]

const SPEC_BY_NAME = new Map<string, DesktopCommandSpec>(ALL_SPECS.map(spec => [spec.name, spec]))

/** Names whose only local spec is the dump's offline `exec` placeholder. The
 *  live catalog knows more about these (argument mode, `hidden`), so it wins
 *  once it has answered; the placeholder only covers the cold gap. */
const REGISTRY_OFFERED_NAMES = new Set(
  Object.entries(REGISTRY_DESKTOP_SURFACE).flatMap(([name, value]) =>
    value === null && !LOCAL_SPEC_NAMES.has(name) ? [name] : []
  )
)

const ALIAS_TO_CANONICAL = new Map<string, string>(
  ALL_SPECS.flatMap(spec => (spec.aliases ?? []).map(alias => [alias, spec.name] as const))
)

const LOCAL_NAMES = { aliases: ALIAS_TO_CANONICAL, specs: SPEC_BY_NAME }

let rememberedCatalog: CommandsCatalogLike | undefined

// Each session's own catalog: profiles register different plugin/skill commands, so the spelling a
// session submits must come from ITS catalog, never from whichever composer loaded one last.
// Bounded: a long-running window visits many sessions and each catalog carries the skill map.
const SESSION_CATALOG_LIMIT = 32
const sessionCatalogs = new Map<string, CommandsCatalogLike>()

/** Last catalog the composer saw — used so Space/Enter know argument mode
 *  without waiting for another `/` keystroke. With *sessionId*, also that session's catalog;
 *  `undefined` with no session forgets every catalog. */
export function rememberDesktopCommandsCatalog(
  catalog: CommandsCatalogLike | undefined,
  sessionId?: null | string
): void {
  rememberedCatalog = catalog

  if (!sessionId) {
    if (!catalog) {
      sessionCatalogs.clear()
    }

    return
  }

  sessionCatalogs.delete(sessionId)

  if (catalog) {
    sessionCatalogs.set(sessionId, catalog)

    if (sessionCatalogs.size > SESSION_CATALOG_LIMIT) {
      sessionCatalogs.delete(sessionCatalogs.keys().next().value!)
    }
  }
}

/** The spelling to submit for *typed* from *sessionId*: the registered name in that session's own
 *  catalog (`/my-tool` -> its `/my_tool`). A session whose catalog never loaded submits as typed —
 *  the backend matches it — rather than borrowing another profile's spelling. No session (a fresh
 *  draft) uses the last catalog a composer loaded. */
export function submittedDesktopSlashName(typed: string, sessionId?: null | string): string {
  const catalog = submittingCatalog(sessionId)

  return submittedSlashName(typed, canonicalSlashName(normalizeCommand(typed), LOCAL_NAMES, catalog?.canon))
}

/** The catalog a submit from *sessionId* answers to: that session's own, else none (the backend
 *  decides); with no session, the last one a composer loaded. */
function submittingCatalog(sessionId?: null | string): CommandsCatalogLike | undefined {
  return sessionId ? sessionCatalogs.get(sessionId) : liveCatalog()
}

function liveCatalog(): CommandsCatalogLike | undefined {
  return rememberedCatalog ?? peekCachedSlashCompletion<CommandsCatalogLike>('catalog')
}

function catalogMeta(command: string): CommandCatalogMeta | undefined {
  const commands = liveCatalog()?.commands
  const normalized = normalizeCommand(command)

  return lookupSlashName(commands, canonicalDesktopSlashCommand(normalized)) ?? lookupSlashName(commands, normalized)
}

/** Whether the submitting session's LOADED catalog lists *command* (a name or alias). An unloaded
 *  catalog advertises nothing: it is not evidence of an older backend. */
export function desktopCatalogAdvertises(command: string, sessionId?: null | string): boolean {
  const catalog = submittingCatalog(sessionId)
  const normalized = normalizeCommand(command)

  return (
    lookupSlashName(catalog?.canon, normalized) !== undefined ||
    lookupSlashName(catalog?.commands, normalized) !== undefined
  )
}

/** The live catalog's notice for a retired command name (`/set_home` -> "`/set-home` is now
 *  `/sethome`."), or null. Without a catalog the backend's slash.exec answers it instead. */
/** The rename notice for a retired *command*, read from the submitting session's catalog when
 *  *sessionId* is given: an older backend open beside a current one retires different names. */
export function desktopRetiredSlashNotice(command: string, sessionId?: null | string): string | null {
  const catalog = sessionId === undefined ? liveCatalog() : submittingCatalog(sessionId)

  return catalog?.retired?.[hyphenatedSlashName(normalizeCommand(command))] ?? null
}

function asUnavailableReason(value: string | null | undefined): DesktopUnavailableReason | null {
  if (
    value === 'advanced' ||
    value === 'composer-voice' ||
    value === 'messaging' ||
    value === 'settings' ||
    value === 'terminal'
  ) {
    return value
  }

  return null
}

function asArgumentMode(value: string | null | undefined): DesktopSlashArgumentMode | undefined {
  if (value === 'options' || value === 'text' || value === 'mixed') {
    return value
  }

  return undefined
}

function specFromCatalog(command: string): DesktopCommandSpec | null {
  const entry = catalogMeta(command)

  if (!entry) {
    return null
  }

  const name = canonicalDesktopSlashCommand(command)
  const reason = asUnavailableReason(entry.desktop)

  if (reason) {
    return { name, surface: unavailable(reason) }
  }

  return {
    name,
    surface: exec(),
    hidden: entry.desktop === 'hidden',
    argumentMode: asArgumentMode(entry.argument_mode),
    desktopSubcommands: asSubcommandList(entry.desktop_subcommands)
  }
}

function asSubcommandList(value: unknown): readonly string[] | undefined {
  if (!Array.isArray(value)) {
    return undefined
  }

  return value.filter((sub): sub is string => typeof sub === 'string' && sub.trim() !== '')
}

function isAliasCommand(command: string): boolean {
  return isSlashAliasName(normalizeCommand(command), LOCAL_NAMES, liveCatalog()?.canon)
}

const UNAVAILABLE_MESSAGE: Record<DesktopUnavailableReason, (command: string) => string> = {
  advanced: command =>
    `${command} is not shown in the desktop slash palette. Use the relevant desktop control or terminal interface instead.`,
  'composer-voice': () =>
    'Voice chat lives in the composer here: click the microphone button and choose "Start voice chat", or use the voice shortcut from Settings → Keyboard Shortcuts.',
  messaging: command => `${command} is only used from messaging platforms.`,
  settings: command => `${command} is managed from the desktop sidebar.`,
  terminal: command => `${command} is only available in the terminal interface.`
}

const PICKER_UNAVAILABLE_MESSAGE: Record<DesktopPickerId, (command: string) => string> = {
  model: command => `${command} uses the desktop model picker instead of a slash command.`,
  session: command => `${command} uses the desktop session picker instead of a slash command.`
}

export function canonicalDesktopSlashCommand(command: string): string {
  return canonicalSlashName(normalizeCommand(command), LOCAL_NAMES, liveCatalog()?.canon)
}

/** Resolve a command (or alias) to its desktop spec, or null for unknown/extension commands. */
export function resolveDesktopCommand(command: string): DesktopCommandSpec | null {
  const canonical = canonicalDesktopSlashCommand(command)
  const local = SPEC_BY_NAME.get(canonical)
  const catalog = specFromCatalog(command)

  if (local && catalog?.desktopSubcommands !== undefined) {
    return { ...local, desktopSubcommands: catalog.desktopSubcommands }
  }

  if (local && REGISTRY_OFFERED_NAMES.has(canonical)) {
    return catalog ?? local
  }

  return local ?? catalog
}

/** Subcommands the desktop may forward for *command*; null = unrestricted. */
export function desktopSubcommandAllowlist(command: string): readonly string[] | null {
  return resolveDesktopCommand(command)?.desktopSubcommands ?? null
}

/**
 * Execution gate for exec-routed commands whose spec narrows the family to a
 * subcommand allowlist (see `desktop_subcommands` on the Python registry).
 * The first argument token must name an allowed subcommand — anything else
 * (including a bare command, which the CLI would answer with its interactive
 * hub) stays off the desktop exec path. Returns the message to render instead
 * of forwarding, or null when the command may run.
 */
export function desktopSubcommandUnavailableMessage(command: string, arg: string): string | null {
  const allowed = desktopSubcommandAllowlist(command)

  if (!allowed) {
    return null
  }

  const display = command.trim().startsWith('/') ? command.trim() : `/${command.trim()}`

  if (allowed.length === 0) {
    return `${display} is not available in the desktop app — use the terminal for it.`
  }

  const first = arg.trim().split(/\s+/)[0]?.toLowerCase() ?? ''

  if (!first) {
    return `${display} needs a subcommand here: ${allowed.join(', ')}.`
  }

  if (!allowed.some(sub => sub.toLowerCase() === first)) {
    return `${display} ${first} is not available in the desktop app — use the terminal for it. Available here: ${allowed.join(', ')}.`
  }

  return null
}

/**
 * Drop backend `complete.slash` items whose subcommand token the exec gate
 * above would refuse, so the popover never suggests a dead end. Command-stage
 * completions pass through. When `stage.isArgCompletion` is provided, that
 * backend `replace_from` flag wins over re-parsing whitespace in `text`.
 */
export function filterDesktopSubcommandCompletions<T extends { text?: string }>(
  text: string,
  items: readonly T[],
  stage?: { isArgCompletion: boolean }
): T[] {
  const command = normalizeCommand(text)
  const allowed = desktopSubcommandAllowlist(command)
  const trimmedText = text.trimStart()
  const normalizedText = trimmedText.startsWith('/') ? trimmedText : `/${trimmedText}`
  const rest = normalizedText.slice(command.length)
  // Prefer the backend's replace_from stage when the caller has it. Re-parsing
  // the query from whitespace disagrees with that flag in both directions.
  const inArgStage = stage?.isArgCompletion ?? /^\s/.test(rest)

  // Only the argument stage (`/skills …`, including a bare trailing space)
  // carries subcommand items; command-token completions pass through.
  if (!allowed || !inArgStage) {
    return [...items]
  }

  const argumentText = rest.trimStart()
  const secondTokenBoundary = argumentText.search(/\s/)

  // Once an allowed first argument is complete, the backend owns completion
  // of its value (for example `approval on` or `approve <id>`). Keep refusing
  // value completions for a hub mutation that the execution gate would block.
  if (secondTokenBoundary >= 0) {
    const first = argumentText.slice(0, secondTokenBoundary).toLowerCase()

    return allowed.some(entry => entry.toLowerCase() === first) ? [...items] : []
  }

  return items.filter(item => {
    if (typeof item.text !== 'string') {
      return false
    }

    const sub = item.text.trim().split(/\s+/)[0]?.toLowerCase() ?? ''

    return sub !== '' && allowed.some(entry => entry.toLowerCase() === sub)
  })
}

/** Actions that fork their own run instead of speaking into the current turn. */
const SIDE_TASK_ACTIONS: ReadonlySet<DesktopActionId> = new Set(['background', 'btw'])

/**
 * True for a slash command that runs beside the live turn (`/btw`, `/bg`,
 * `/background`): it answers from a snapshot or a separate session, so it must
 * not resolve a clarify/connection card parked on the current turn.
 */
export function isSideTaskSlashCommand(text: string): boolean {
  if (!text.trim().startsWith('/')) {
    return false
  }

  const surface = resolveDesktopCommand(text)?.surface

  return surface?.kind === 'action' && SIDE_TASK_ACTIONS.has(surface.action)
}

const typedAction = (text: string): DesktopActionId | null => {
  const trimmed = text.trim()
  const surface = trimmed.startsWith('/') ? resolveDesktopCommand(trimmed)?.surface : undefined

  return surface?.kind === 'action' ? surface.action : null
}

/**
 * The prompt of a typed `/queue <prompt>` (or `/q`), null for anything else. With attachments it is
 * the queue action on that prompt: the attachments ride the composer queue with it.
 */
export function queueSlashPrompt(text: string): null | string {
  return typedAction(text) === 'queue' ? text.trim().replace(/^\S+\s*/, '') || null : null
}

/** Why a slash command with attachments was not sent: a steer enters the running turn, which takes no files. */
export function slashWithAttachmentsRefusal(
  text: string,
  copy: { slashCommandIgnoredBody: string; steerAttachmentsIgnoredBody: string }
): string {
  return typedAction(text) === 'steer' ? copy.steerAttachmentsIgnoredBody : copy.slashCommandIgnoredBody
}

function isKnownHermesSlashCommand(command: string): boolean {
  const normalized = normalizeCommand(command)

  if (SPEC_BY_NAME.has(normalized) || ALIAS_TO_CANONICAL.has(normalized)) {
    return true
  }

  // A retired built-in is not a skill: no skill chip, no extension dispatch, no popover row.
  if (desktopRetiredSlashNotice(normalized)) {
    return true
  }

  return SPEC_BY_NAME.has(canonicalDesktopSlashCommand(normalized)) || catalogMeta(normalized) !== undefined
}

/**
 * An "extension" command is anything the backend surfaces that is NOT one of
 * Hermes' built-in slash commands — i.e. skill commands (`/gif-search`,
 * `/codex`, …) and user-defined quick commands. These are user-activated, so
 * they appear in the desktop slash palette and execute when typed.
 */
export function isDesktopSlashExtensionCommand(command: string): boolean {
  const normalized = normalizeCommand(command)

  if (!normalized || normalized === '/') {
    return false
  }

  return !isKnownHermesSlashCommand(normalized)
}

/**
 * Popover group for a `complete.slash` row. The backend already tags each
 * item `skill` | `command`; trust that so a new registry command isn't
 * dumped into Skills just because this table has no row yet. Older backends
 * omit `kind` — then the table is the fallback.
 */
export function slashCompletionGroup(command: string, kind?: string | null): 'Commands' | 'Skills' {
  if (kind === 'skill') {
    return 'Skills'
  }

  if (kind === 'command') {
    return 'Commands'
  }

  return isDesktopSlashExtensionCommand(command) ? 'Skills' : 'Commands'
}

/** Gates execution: true unless the command is a known no-desktop-surface
 *  command. Pass the typed `arg` for registry-narrowed commands
 *  (`desktop_subcommands`): when the invocation's first token is an allowed
 *  subcommand (`/skills pending`) it execs even though the bare command
 *  resolves to `unavailable`. */
export function isDesktopSlashCommand(command: string, arg = ''): boolean {
  const spec = resolveDesktopCommand(command)

  if (spec) {
    if (spec.surface.kind !== 'unavailable') {
      return true
    }

    const allowed = spec.desktopSubcommands
    const first = arg.trim().split(/\s+/)[0]?.toLowerCase() ?? ''

    return Boolean(allowed?.some(sub => sub.toLowerCase() === first))
  }

  return isDesktopSlashExtensionCommand(command)
}

/** Gates discovery in the popover/completions. */
export function isDesktopSlashSuggestion(command: string): boolean {
  return isDesktopSlashSuggestionWithOptions(command, {})
}

/**
 * Same gate, with the one escape hatch the composer needs: an alias the user
 * typed EXACTLY (`/reset`, not a browsing prefix) must surface, or the empty
 * "no matches" popover reads as "this command doesn't exist" while Enter still
 * executes it (#57641). Gated on `isDesktopSlashCommand` so aliases whose
 * canonical has no desktop surface (e.g. `/reload_mcp`) stay hidden.
 */
export function isDesktopSlashSuggestionWithOptions(command: string, options: { exactAlias?: string } = {}): boolean {
  const normalized = normalizeCommand(command)

  if (desktopRetiredSlashNotice(normalized)) {
    return false
  }

  // Aliases stay hidden so the popover isn't cluttered with duplicates.
  if (isAliasCommand(normalized)) {
    if (options.exactAlias != null) {
      return normalizeCommand(options.exactAlias) === normalized && isDesktopSlashCommand(normalized)
    }

    return false
  }

  const spec = resolveDesktopCommand(normalized)

  if (spec) {
    return spec.surface.kind !== 'unavailable' && !spec.hidden && spec.desktopSubcommands?.length !== 0
  }

  // Skill / quick commands the backend provides.
  return isDesktopSlashExtensionCommand(normalized)
}

/**
 * True for commands the desktop fulfils by opening an overlay picker
 * (`/model`, `/resume`/`/sessions`/`/switch`). Optionally pin to one picker.
 */
export function isPickerCommand(command: string, picker?: DesktopPickerId): boolean {
  const surface = resolveDesktopCommand(command)?.surface

  if (surface?.kind !== 'picker') {
    return false
  }

  return picker ? surface.picker === picker : true
}

/** Back-compat shim for the model picker check. */
export function isModelPickerCommand(command: string): boolean {
  return isPickerCommand(command, 'model')
}

export function desktopSlashUnavailableMessage(command: string): string | null {
  const canonical = canonicalDesktopSlashCommand(command)
  const surface = resolveDesktopCommand(canonical)?.surface

  if (!surface) {
    return null
  }

  if (surface.kind === 'unavailable') {
    return UNAVAILABLE_MESSAGE[surface.reason](canonical)
  }

  if (surface.kind === 'picker') {
    return PICKER_UNAVAILABLE_MESSAGE[surface.picker](canonical)
  }

  return null
}

export function desktopSlashDescription(command: string, fallback = ''): string {
  const canonical = canonicalDesktopSlashCommand(command)
  const key = `composer.commandDescs.${canonical}`
  const translated = translateNow(key)
  const description = translated !== key ? translated : SPEC_BY_NAME.get(canonical)?.description

  if (!description) {
    return fallback
  }

  // Keep backend-owned flags and placeholders verbatim when replacing prose.
  const usage = fallback.match(/\s+\(usage:\s+(.+)\)$/s)?.[0] ?? ''

  return `${description}${usage}`
}

export function desktopSlashCommandArgumentMode(command: string): DesktopSlashArgumentMode | null {
  return resolveDesktopCommand(command)?.argumentMode ?? asArgumentMode(catalogMeta(command)?.argument_mode) ?? null
}

const SEQUENCE_ARGUMENT_MODE_OVERRIDES: Partial<Record<string, DesktopSlashArgumentMode>> = {
  // The backend catalog's coarse text mode predates subcommand sequencing;
  // /worktree has bounded subcommands whose arguments end at the next command.
  '/worktree': 'options'
}

/** A command slice in the original, untrimmed composer text. */
export interface DesktopSlashCommandSequenceSegment {
  end: number
  start: number
  text: string
}

/**
 * Locate the unambiguous command slices in one Desktop composer submission.
 * Bare commands consume only their token when another known command follows.
 * Option commands retain every argument token up to the next known command, so
 * multi-part forms such as `/browser connect <url>` and `/worktree new <name>`
 * remain intact. The first text/mixed command owns the complete tail. Unknown
 * extension commands also own the tail; their grammar belongs to the backend.
 */
export function desktopSlashCommandSequenceSegments(input: string): DesktopSlashCommandSequenceSegment[] {
  const leading = input.search(/\S/)

  if (leading < 0) {
    return []
  }

  const text = input.slice(leading).trimEnd()

  if (!text.startsWith('/')) {
    return [{ end: leading + text.length, start: leading, text }]
  }

  const segments: DesktopSlashCommandSequenceSegment[] = []
  let start = 0

  const slashTokenAt = (index: number): { end: number; token: string } | null => {
    const match = text.slice(index).match(/^\/[^\s/]+(?=\s|$)/)

    return match ? { end: index + match[0].length, token: match[0] } : null
  }

  const tokenAt = (index: number): { end: number; local: boolean; spec: DesktopCommandSpec } | null => {
    const token = slashTokenAt(index)

    if (!token) {
      return null
    }

    const canonical = canonicalDesktopSlashCommand(token.token)
    const spec = resolveDesktopCommand(token.token)

    // Registry-offered placeholders are catalog-owned (see resolveDesktopCommand),
    // so only Desktop-curated specs count as local grammar here.
    const local = SPEC_BY_NAME.has(canonical) && !REGISTRY_OFFERED_NAMES.has(canonical)

    return spec ? { end: token.end, local, spec } : null
  }

  const nextKnownCommand = (from: number): number => {
    const re = /(?:^|\s)(\/[^\s/]+)(?=\s|$)/g
    re.lastIndex = from

    for (let match = re.exec(text); match; match = re.exec(text)) {
      const index = (match.index ?? 0) + match[0].length - match[1].length

      if (resolveDesktopCommand(match[1])) {
        return index
      }
    }

    return -1
  }

  const push = (from: number, to = text.length) => {
    const raw = text.slice(from, to)
    const end = from + raw.trimEnd().length
    segments.push({ end: leading + end, start: leading + from, text: raw.trim() })
  }

  while (start < text.length) {
    const current = tokenAt(start)

    // A skill / quick command has backend-owned grammar. Keep it and all of its
    // instruction text together instead of guessing where its arguments end.
    if (!current) {
      push(start)

      break
    }

    // An override holds whether the command is catalog-owned or a local spec (e.g. a named refusal).
    const mode =
      SEQUENCE_ARGUMENT_MODE_OVERRIDES[current.spec.name] ??
      (current.local ? (current.spec.argumentMode ?? null) : desktopSlashCommandArgumentMode(current.spec.name))

    if (mode === 'text' || mode === 'mixed') {
      push(start)

      break
    }

    if (mode === 'options') {
      const boundary = nextKnownCommand(current.end)

      if (boundary < 0) {
        push(start)

        break
      }

      push(start, boundary)
      start = boundary

      continue
    }

    const next = text.slice(current.end).search(/\S/)

    if (next < 0) {
      push(start)

      break
    }

    const boundary = current.end + next

    // Bare commands only chain across adjacent slash tokens. Once ordinary
    // prose starts, preserve the historical single-command interpretation.
    if (!slashTokenAt(boundary)) {
      push(start)

      break
    }

    push(start, current.end)
    start = boundary
  }

  return segments
}

export function splitDesktopSlashCommandSequence(input: string): string[] {
  return desktopSlashCommandSequenceSegments(input).map(segment => segment.text)
}

export function desktopSkinSlashCompletions(
  themes: DesktopThemeCommandOption[],
  activeThemeName: string,
  argPrefix: string
): DesktopSlashCompletion[] {
  const prefix = argPrefix.trim().toLowerCase()

  const commands: DesktopSlashCompletion[] = [
    {
      text: '/skin list',
      display: '/skin list',
      meta: 'Show available desktop themes'
    },
    {
      text: '/skin next',
      display: '/skin next',
      meta: 'Cycle to the next desktop theme'
    },
    ...themes.map(theme => ({
      text: `/skin ${theme.name}`,
      display: `/skin ${theme.name}`,
      meta: `${theme.label}${theme.name === activeThemeName ? ' (current)' : ''} - ${theme.description}`
    }))
  ]

  if (!prefix) {
    return commands
  }

  return commands.filter(item => item.text.slice('/skin '.length).toLowerCase().startsWith(prefix))
}

/**
 * Order skill rows by how much the user actually uses them, most-used first,
 * A–Z within a tie. A `/` menu sorted alphabetically buries the handful of
 * skills someone reaches for daily under a hundred they have never opened.
 *
 * `pruneUnusedBuiltins` additionally drops bundled skills with no recorded
 * activity — the ones that ship with Hermes and were never asked for. It is
 * for BROWSING (a bare `/`) only: typing a query is a search, and a search
 * must never hide a match.
 *
 * Older backends send no `skills` map; then nothing is reordered or dropped.
 */
export function rankSkillCommands<T extends { text: string }>(
  rows: readonly T[],
  skills: SkillCatalogMap | undefined,
  { pruneUnusedBuiltins = false }: { pruneUnusedBuiltins?: boolean } = {}
): T[] {
  if (!skills) {
    return [...rows]
  }

  const entryOf = (row: T): SkillCatalogEntry | undefined => skills[canonicalDesktopSlashCommand(row.text)]
  const usageOf = (row: T): number => entryOf(row)?.usage ?? 0

  const kept = pruneUnusedBuiltins
    ? rows.filter(row => {
        const entry = entryOf(row)

        // Unknown to the map (a quick command, a newer skill the catalog
        // hasn't classified) stays — only a confirmed never-used built-in goes.
        return !entry || entry.origin !== 'bundled' || (entry.usage ?? 0) > 0
      })
    : [...rows]

  return kept.sort((a, b) => usageOf(b) - usageOf(a) || a.text.localeCompare(b.text))
}

export function filterDesktopCommandsCatalog(
  catalog: CommandsCatalogLike,
  sessionId?: null | string
): CommandsCatalogLike {
  rememberDesktopCommandsCatalog(catalog, sessionId)

  const categories = catalog.categories
    ?.map(section => ({
      ...section,
      pairs: section.pairs
        .filter(([command]) => isDesktopSlashSuggestion(command))
        .map(([command, description]) => [command, desktopSlashDescription(command, description)] as [string, string])
    }))
    .filter(section => section.pairs.length > 0)

  const pairs = catalog.pairs
    ?.filter(([command]) => isDesktopSlashSuggestion(command))
    .map(([command, description]) => [command, desktopSlashDescription(command, description)] as [string, string])

  // Recount skill commands from the filtered output so /help's footer reflects
  // what the user actually sees. Backend's skill_count includes commands the
  // desktop hides (terminal-only, picker-owned, advanced), producing a footer
  // like "60 skill commands available" while only ~29 appear in the list.
  const filteredCommands = new Set<string>()

  for (const section of categories ?? []) {
    for (const [command] of section.pairs) {
      filteredCommands.add(canonicalDesktopSlashCommand(command))
    }
  }

  for (const [command] of pairs ?? []) {
    filteredCommands.add(canonicalDesktopSlashCommand(command))
  }

  let skillCount = 0

  for (const command of filteredCommands) {
    if (isDesktopSlashExtensionCommand(command)) {
      skillCount += 1
    }
  }

  const hasSkillCount = catalog.skill_count !== undefined || skillCount > 0

  return {
    ...catalog,
    ...(categories ? { categories } : {}),
    ...(pairs ? { pairs } : {}),
    ...(hasSkillCount ? { skill_count: skillCount } : {})
  }
}
