import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { FocusScope } from 'radix-ui/internal'
import { memo, useCallback, useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { useNavigate } from 'react-router'

import { useConnectionsCopy } from '@/app/capabilities/connectors/redesign/connections-copy'
import { toolsRoute } from '@/app/capabilities/tools-route'
import {
  HUD_HEADING,
  HUD_ITEM,
  HUD_NOTE,
  HUD_NOTE_VARIANT,
  HUD_POSITION,
  HUD_SURFACE,
  HUD_TEXT
} from '@/app/floating-hud'
import { SESSION_IMPORT_ROUTE } from '@/app/routes'
import { leaveIntro } from '@/components/onboarding/first-run/intro'
import { codiconIcon } from '@/components/ui/codicon'
import { Command, CommandGroup, CommandInput, CommandItem, CommandList } from '@/components/ui/command'
import { HighlightMatches } from '@/components/ui/highlight-matches'
import { KbdCombo } from '@/components/ui/kbd'
import { getHermesConfigRecord, listAllProfileSessions } from '@/hermes'
import { useMediaQuery } from '@/hooks/use-media-query'
import { type Translations, useI18n } from '@/i18n'
import { sessionTitle } from '@/lib/chat-runtime'
import {
  Activity,
  AppWindow,
  Archive,
  BarChart3,
  Check,
  ChevronLeft,
  ChevronRight,
  Clock,
  Cpu,
  Download,
  Egg,
  GitBranch,
  type IconComponent,
  Layers3,
  MessageCircle,
  Monitor,
  Moon,
  Package,
  Palette,
  PawPrint,
  Pin,
  Plug,
  Plus,
  RefreshCw,
  Settings,
  SlidersHorizontal,
  Starmap,
  Sun,
  Users,
  Wrench,
  Zap
} from '@/lib/icons'
import { getServers } from '@/lib/mcp-servers'
import { normalize } from '@/lib/text'
import { cn } from '@/lib/utils'
import { $repoWorktrees } from '@/store/coding-status'
import {
  $commandPaletteOpen,
  $commandPalettePage,
  $commandPaletteSeed,
  closeCommandPalette,
  setCommandPaletteOpen
} from '@/store/command-palette'
import { completeFlow, recordAction } from '@/store/desktop-metrics'
import { recordIaAction } from '@/store/ia-metrics'
import { themeModePick } from '@/store/ia-metrics-contract'
import { $interfaceMode, type InterfaceMode } from '@/store/interface-mode'
import { $bindings, bindingsFor } from '@/store/keybinds'
import { $dismissedAutoProjectIds, $pinnedSessionIds, filterVisibleProjects } from '@/store/layout'
import { openPetGenerate } from '@/store/pet-generate'
import { toggleBrowserTab } from '@/store/preview'
import { $activeGatewayProfile, requestFreshSession } from '@/store/profile'
import {
  $projectTree,
  goToProject,
  openFolderAsProject,
  projectRootCwd,
  refreshProjectTree,
  requestStartWorkSession,
  scanAndRecordRepos
} from '@/store/projects'
import { $cronSessions, $gatewayState, $messagingSessions, $sessions } from '@/store/session'
import { $unconfirmedPinWrites } from '@/store/session-pin-sync'
import { $removedSessionIds } from '@/store/session-removal'
import { $setupGuideOnboarding } from '@/store/shell-policy'
import { usePortalShell } from '@/store/shell-variant'
import { runGatewayRestart } from '@/store/system-actions'
import { requestActiveUpdate } from '@/store/updates'
import { canOpenNewWindow, openNewWindow } from '@/store/windows'
import { luminance } from '@/themes/color'
import { type ThemeMode, useTheme } from '@/themes/context'
import { isUserTheme, resolveTheme } from '@/themes/user-themes'

import { drawableProjectIcon } from '../chat/sidebar/projects/project-appearance'
import type { SidebarProjectTree } from '../chat/sidebar/projects/workspace-groups'
import { buildSessionByAnyId, resolvePinnedSessions } from '../chat/sidebar/session-index'
import { openSessionFromPicker, openSessionIntentFromModifiers } from '../open-session'
import {
  AGENTS_ROUTE,
  ARTIFACTS_ROUTE,
  CAPABILITIES_ROUTE,
  COMMAND_CENTER_ROUTE,
  CONNECTIONS_ROUTE,
  CRON_ROUTE,
  MESSAGING_ROUTE,
  navigateToWorkspacePage,
  PROFILES_ROUTE,
  SETTINGS_ROUTE,
  STARMAP_ROUTE
} from '../routes'
import { runNewSessionCommand } from '../session/new-session-command'
import { BACKUP_SETTINGS_HREF, backupPaletteEntries } from '../settings/backup-palette'
import { settingsEntryRoute } from '../settings/last-page'
import { redesignNavigationCopy } from '../settings/redesign-navigation-copy'
import { type SettingsSearchEntry, settingsSearchTargetQuery } from '../settings/settings-search'
import { useSettingsSearchCatalog } from '../settings/use-settings-search'

import { AfterOpeningFrame } from './after-opening-frame'
import { useAgentSettingsItems } from './agent-settings-items'
import { useWithAskHermes } from './ask-hermes'
import { type PaletteContributionRow, usePaletteContributions } from './contrib'
import { HighlightWatcher } from './highlight-watcher'
import { interfaceModePaletteRow } from './interface-mode-rows'
import { MarketplaceThemePage } from './marketplace-theme-page'
import { useOldNameRows } from './old-name-rows'
import { PetInlineToggle, PetPalettePage } from './pet-palette-page'
import { settingsDestinationItems } from './settings-destinations'
import { useTopRow } from './use-top-row'
import { useUpdateRowLabel } from './use-update-row-label'

/** Portal has no project scope to enter: its sidebar never shows `$projectScope`, so a project row
 *  is only a chat opener. Classic keeps `goToProject`'s scope switch. */
function startPortalProjectChat(project: SidebarProjectTree): void {
  const cwd = projectRootCwd(project)

  if (cwd) {
    requestStartWorkSession(cwd, undefined, { openTab: true })
  } else {
    requestFreshSession()
  }
}

function runProjectRow(
  portal: boolean,
  project: SidebarProjectTree,
  event?: { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean }
): void {
  if (portal) {
    startPortalProjectChat(project)

    return
  }

  goToProject(project.id, { newSession: Boolean(event?.metaKey || event?.ctrlKey) })
}

interface PaletteItem {
  /** Keybind action id — its live combo renders as a hotkey hint. */
  action?: string
  /** Renders a trailing check: this row IS the current setting (theme, mode). */
  active?: boolean
  /** Static trailing combo hint for a modifier-variant select (e.g. `mod+enter`). */
  comboHint?: string
  /** A second line under the label (the redesign's renamed places: "Formerly Sessions"). */
  description?: string
  /** Short note beside the label — state the row acts on (a version, a count). */
  detail?: string
  /** `state` when the row will change what `detail` says (a toggle's on/off). */
  detailVariant?: keyof typeof HUD_NOTE_VARIANT
  /** Listed, but not to be marked or chosen yet. */
  disabled?: boolean
  icon: IconComponent
  id: string
  /** Keep the palette open after running (live-preview pickers like theme/mode). */
  keepOpen?: boolean
  keywords?: string[]
  label: string
  /** Label shown while ⌘/⌃ is held — previews the modifier-variant action. */
  modLabel?: string
  /**
   * Runs when the row becomes the cmdk highlight (arrow keys or hover). When
   * a row has no onHighlight, a highlight on it clears the live preview.
   */
  onHighlight?: () => void
  /**
   * When set, ⌘/⌃-select (or ⌘-Enter) opens a new tab and ⇧⌘-select pops a
   * window — matching sidebar session rows. Plain select stays in-place.
   * Receives the last selector event so the modifiers can be read.
   */
  runWithEvent?: (event?: { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean }) => void
  /** Action to run when selected. Mutually exclusive with `to`. */
  run?: () => void
  /** Open a nested palette page (VS Code-style "choose X → options"). */
  to?: string
}

interface PaletteGroup {
  /** Optional: a headingless group renders as a bare action row (e.g. the
   *  "Install theme…" entry pinned atop the theme picker). */
  heading?: string
  items: PaletteItem[]
}

// A color-mode row in the palette records only a real change, and only while the redesign's IA
// counters collect. Re-picking the current mode is a no-op, like the Settings segment.
function recordPaletteModePick(next: ThemeMode, current: ThemeMode, setMode: (mode: ThemeMode) => void): void {
  if (next === current) {
    return
  }

  setMode(next)

  const pick = themeModePick(next)

  if (pick) {
    recordIaAction(pick, 'palette')
  }
}

// Nested page → its parent, so Back / Esc step up one level instead of closing
// the palette. Pages absent here go straight back to the root list.
const PAGE_PARENTS: Record<string, string> = { 'install-theme': 'theme' }

/** A nested page reachable from a root item via `to`. */
interface PalettePage {
  groups: PaletteGroup[]
  placeholder: string
  title: string
}

/** The Commands group: the verb-led interface-mode row first, then every registry contribution. */
function commandPaletteGroup(
  interfaceMode: InterfaceMode,
  t: Translations,
  contributedItems: readonly PaletteContributionRow[]
): PaletteGroup {
  return {
    heading: t.commandCenter.commands,
    items: [
      interfaceModePaletteRow(interfaceMode, t),
      ...contributedItems.map(item => ({
        action: item.action,
        // Read on open and after every selecting row, so a row that reports state can't show the
        // state it just left.
        detail: item.detail?.(),
        detailVariant: item.detailVariant,
        icon: item.icon ?? Zap,
        id: item.key,
        keepOpen: item.keepOpen,
        keywords: item.keywords,
        label: item.label,
        run: item.run
      }))
    ]
  }
}

interface SessionEntry {
  git_branch?: null | string
  id: string
  preview?: string
  title: string
}

// Ranking happens in React, not cmdk. We score, sort, and prune the groups
// ourselves and hand cmdk an already-ordered list with `shouldFilter={false}`,
// leaving it as pure keyboard/selection machinery. (cmdk's own group
// re-sorting silently no-ops: its sort() queries groups by an internal id that
// never matches the heading text it writes into `data-value`, so groups always
// keep source order — which put a generic keyword match like "Capabilities" on
// top and the auto-highlight on it while an exact "Tools" row sat below.)
//
// cmdk still auto-selects the first DOM item whenever the search changes, so
// rendering best-match-first is what puts the highlight on the best match.
//
// AND semantics: every typed word must appear in the label or keywords. The
// grade rewards matches on the visible label — exact > prefix > whole word >
// word prefix > substring > scattered terms > keyword-only — so typing "tools"
// selects the row that says Tools, not a row that hides it in keywords.
const scoreItem = (item: PaletteItem, needle: string): number => {
  const label = item.label.toLowerCase()
  const keys = (item.keywords ?? []).join(' ').toLowerCase()
  const terms = needle.split(/\s+/).filter(Boolean)

  if (terms.some(term => !label.includes(term) && !keys.includes(term))) {
    return 0
  }

  if (label === needle) {
    return 1
  }

  if (label.startsWith(needle)) {
    return 0.9
  }

  const words = label.split(/[^\p{L}\p{N}]+/u).filter(Boolean)

  if (words.includes(needle)) {
    return 0.85
  }

  if (words.some(word => word.startsWith(needle))) {
    return 0.8
  }

  if (label.includes(needle)) {
    return 0.7
  }

  if (terms.every(term => label.includes(term))) {
    return 0.6
  }

  // Matched only via keywords — the weakest, generic-row signal.
  return 0.4
}

// Order items within each group by score, order groups by their best item, and
// drop everything that doesn't match. Ties keep their original order (stable
// sort), so curated group/item ordering still breaks even scores.
const rankGroups = (groups: PaletteGroup[], search: string): PaletteGroup[] => {
  const needle = normalize(search)

  if (!needle) {
    return groups
  }

  return groups
    .map(group => {
      const scored = group.items
        .map(item => ({ item, score: scoreItem(item, needle) }))
        .filter(entry => entry.score > 0)
        .sort((a, b) => b.score - a.score)

      return { group: { ...group, items: scored.map(entry => entry.item) }, max: scored[0]?.score ?? 0 }
    })
    .filter(entry => entry.max > 0)
    .sort((a, b) => b.max - a.max)
    .map(entry => entry.group)
}

// cmdk selection values must be unique; labels alone can repeat (a settings
// field and a session can share a title). The id suffix disambiguates.
const paletteValue = (item: PaletteItem): string => `${item.label}\u0001${item.id}`

const EMPTY_GROUPS: PaletteGroup[] = []

let palettePortalHost: HTMLDivElement | null = null

function getPalettePortalHost(): HTMLElement {
  if (palettePortalHost && palettePortalHost.isConnected) {
    return palettePortalHost
  }

  const host = document.createElement('div')
  host.dataset.slot = 'command-palette-portal'
  host.style.contain = 'style'
  document.body.appendChild(host)
  palettePortalHost = host

  return host
}

interface PaletteGroupsProps {
  bindings: Record<string, string[]>
  groups: PaletteGroup[]
  modHeld: boolean
  noResultsLabel: string
  /** Other rows are on screen, or another one is on top. */
  onRows: (page: string | null, search: string) => void
  onSelectItem: (item: PaletteItem) => void
  onSelectMods: (event: { ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }) => void
  page: string | null
  /** Enter is waiting: show the rows for the typed text at once. */
  rowsNow: boolean
  search: string
}

/** The palette's row list, mounted one frame after the palette itself. */
function PaletteGroups(props: PaletteGroupsProps) {
  return (
    <AfterOpeningFrame>
      <PaletteGroupList {...props} />
    </AfterOpeningFrame>
  )
}

/** Changes to the rows are deferred, so typing stays ahead of them. `onRows` keeps
 *  the top row marked (use-top-row.ts). */
const PaletteGroupList = memo(function PaletteGroupList({
  bindings,
  groups,
  modHeld,
  noResultsLabel,
  onRows,
  onSelectItem,
  onSelectMods,
  page,
  rowsNow,
  search
}: PaletteGroupsProps) {
  const latest = useMemo(() => ({ groups, page, search }), [groups, page, search])
  const following = useDeferredValue(latest)
  const shown = rowsNow ? latest : following

  const topId = shown.groups[0]?.items[0]?.id

  useEffect(() => onRows(shown.page, shown.search), [onRows, shown.page, shown.search, topId])

  // While the rows are still catching up, an empty list means "not rendered
  // yet", not "nothing matched" — don't flash the empty state.
  const pending = shown !== latest

  return (
    <>
      {/* Filtering happens in rankGroups, so cmdk's own CommandEmpty
          (keyed to its internal filter count) would never fire. */}
      {shown.groups.length === 0 && !pending && (
        <div className="py-6 text-center text-sm text-muted-foreground">{noResultsLabel}</div>
      )}
      {shown.groups.map((group, index) => (
        <CommandGroup className={HUD_HEADING} heading={group.heading} key={group.heading ?? `palette-group-${index}`}>
          {group.items.map(item => (
            <PaletteRow
              bindings={bindings}
              item={item}
              key={item.id}
              modHeld={modHeld}
              onSelectItem={onSelectItem}
              onSelectMods={onSelectMods}
              search={search}
            />
          ))}
        </CommandGroup>
      ))}
    </>
  )
})

const PaletteRow = memo(function PaletteRow({
  bindings,
  item,
  modHeld,
  onSelectMods,
  onSelectItem,
  search
}: {
  bindings: Record<string, string[]>
  item: PaletteItem
  modHeld: boolean
  onSelectMods: (event: { ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }) => void
  onSelectItem: (item: PaletteItem) => void
  search: string
}) {
  const Icon = item.icon
  // The row's live keybind, else a static modifier-variant hint (⌘↵). One slot,
  // so every downstream `ml-auto` fallback below keeps working unchanged.
  // `bindingsFor`, not a raw lookup: a plugin's action is contributed after
  // $bindings was seeded, so its combo only resolves through the fallback chain.
  const combo = (item.action ? bindingsFor(item.action, bindings)[0] : undefined) ?? item.comboHint
  // While ⌘/⌃ is held, a row with a modifier variant previews it: the label
  // swaps to the variant's copy so Enter reads as what it will actually do.
  const modPreview = modHeld && Boolean(item.modLabel)

  return (
    <CommandItem
      className={cn(HUD_ITEM, HUD_TEXT)}
      disabled={item.disabled}
      keywords={item.keywords}
      onMouseDown={onSelectMods}
      onSelect={() => onSelectItem(item)}
      value={paletteValue(item)}
    >
      <Icon className="size-3.5 shrink-0 text-muted-foreground" />
      {item.description ? (
        <span className="flex min-w-0 flex-col gap-0.5">
          <span className="truncate">
            <HighlightMatches query={search.split(/\s+/)} text={item.label} />
          </span>
          <span className="truncate font-mono text-xs text-muted-foreground">{item.description}</span>
        </span>
      ) : (
        <span className={cn('truncate', modPreview && 'text-muted-foreground/80')}>
          {modPreview ? (
            item.modLabel
          ) : (
            /* Same per-term split as scoreItem's AND matcher, so the emphasis
               shows exactly which words earned the row its rank. */
            <HighlightMatches query={search.split(/\s+/)} text={item.label} />
          )}
        </span>
      )}
      {item.detail && (
        <span className={cn(HUD_NOTE, HUD_NOTE_VARIANT[item.detailVariant ?? 'muted'])}>{item.detail}</span>
      )}
      {combo && (
        <KbdCombo className={cn('ml-auto', modPreview ? 'opacity-90' : 'opacity-55')} combo={combo} size="sm" />
      )}
      {item.to && <ChevronRight className={cn('size-3.5 shrink-0 text-muted-foreground/70', !combo && 'ml-auto')} />}
      {item.active && <Check className={cn('size-3.5 shrink-0 text-primary', !combo && !item.to && 'ml-auto')} />}
    </CommandItem>
  )
})

// Hermes session ids: <YYYYMMDD>_<HHMMSS>_<6 hex>. Used to offer a direct
// "Go to session ‹id›" jump for ids that aren't in the recent-200 list.
const SESSION_ID_RE = /^\d{8}_\d{6}_[a-f0-9]{6}$/

// A typed/pasted folder path: absolute (`/…`) or a Windows drive (`C:\…`).
// Deliberately NOT `~/…`: the upsert's membership check (projectIdForCwd)
// compares literal strings against the tree's absolute paths, so an unexpanded
// home path would always miss and double-create.
const FOLDER_PATH_RE = /^(\/|[A-Za-z]:[/\\]).+/

type SessionRow = Awaited<ReturnType<typeof listAllProfileSessions>>['sessions'][number]

const toSessionEntry = (session: SessionRow): SessionEntry => ({
  git_branch: session.git_branch ?? null,
  id: session.id,
  preview: session.preview ?? undefined,
  title: sessionTitle(session)
})

// Search terms beyond the label: the preview and branch, so a session is
// findable by what it's about, not only what it's called.
const sessionKeywords = (session: SessionEntry, ...tags: string[]): string[] =>
  [...tags, 'chat', 'session', session.preview, session.git_branch].filter((word): word is string => !!word)

/** The redesign's rail name for the destination classic calls "Capabilities". */
const REDESIGN_CAPABILITIES_LABEL = 'Hermes Market'

interface ConnectionsSearchTermsOptions {
  /** The Capabilities heading the row sits under. */
  capLabel: string
  /** Classic's name for the page ("Connectors"). */
  classicTitle: string
  portal: boolean
  /** The redesign's Connections page title ("Connections"). */
  redesignTitle: string
}

/**
 * The rows that talk about connections in the root palette. The redesign has two destinations:
 * Connections owns the word (apps, MCP, messaging) and Hermes Market owns skills and plugins; classic
 * keeps its single Capabilities row, whose Connectors tab is what "connections" has always found.
 * `title` names the destination's own row; `label` names the redesign's plain Connections page and
 * classic's deep-link row under the Capabilities heading.
 */
export function connectionsSearchTerms({
  capLabel,
  classicTitle,
  portal,
  redesignTitle
}: ConnectionsSearchTermsOptions): {
  connectors: { keywords: string[]; label: string; title: string }
  gateways: string[]
} {
  return {
    connectors: {
      keywords: [
        'connectors',
        ...(portal ? ['connections'] : []),
        'apps',
        'mcp',
        'servers',
        'tools',
        'capabilities',
        'messaging',
        'model context protocol'
      ],
      label: portal ? redesignTitle : `${capLabel}: ${classicTitle}`,
      title: portal ? redesignTitle : classicTitle
    },
    gateways: [
      ...(portal ? [] : ['connection', 'connections']),
      'messaging',
      'remote',
      'multi',
      'instances',
      'ssh',
      'cloud',
      'add gateway',
      'machine',
      'machines',
      'add machine',
      'registry'
    ]
  }
}

const THEME_MODES: ReadonlyArray<{ icon: IconComponent; mode: ThemeMode }> = [
  { icon: Sun, mode: 'light' },
  { icon: Moon, mode: 'dark' },
  { icon: Monitor, mode: 'system' }
]

// Which Light/Dark groups a theme belongs in. Built-ins render in both modes
// (the engine synthesises the missing side). Imported VS Code themes only carry
// the variant(s) the extension shipped — a single dark theme like Dracula lives
// under Dark only, while a GitHub/Solarized family (light + dark) lives in both.
function themeSupportsMode(name: string, target: 'light' | 'dark'): boolean {
  if (!isUserTheme(name)) {
    return true
  }

  const resolved = resolveTheme(name)

  if (!resolved) {
    return true
  }

  const background =
    target === 'dark' ? (resolved.darkColors ?? resolved.colors).background : resolved.colors.background

  return target === 'dark' ? luminance(background) <= 0.5 : luminance(background) > 0.5
}

/**
 * ⌘K is an overlay that is stateful to itself: pressing it must open a frame
 * immediately, and must not be held up by whatever else the shell is doing. So
 * the mounted cost of a CLOSED palette is one store subscription and nothing
 * else.
 *
 * Everything expensive — a dozen store subscriptions (connection, update
 * status/apply, keybinds, worktrees, projects, theme, i18n), three server
 * queries, and the group builders that assemble a few hundred rows — lives in
 * `CommandPaletteBody`, which only exists while the palette is on screen.
 * Before this split those hooks ran on every render of the always-mounted
 * component: an in-flight update rewrote `$updateApply` per progress line and
 * rebuilt the entire row set each time, for a surface nobody could see.
 *
 * `mounted` lags `open` by the close animation rather than tracking it exactly.
 * Unmounting the body the instant `open` flips false would rip the content out
 * of the tree before Radix could play `data-[state=closed]`, so the overlay
 * would vanish instead of closing. The body reports its own exit via
 * `onExited` (the content's real `animationend`), so nothing here has to know
 * how long that animation is — the CSS owns the duration.
 *
 * The `openCount` key remounts the body per open, which is what lets local
 * search/sub-page state reset without a close effect.
 */
export function CommandPalette() {
  const open = useStore($commandPaletteOpen)
  if (!open) {
    return null
  }

  return <CommandPaletteBody />
}

function useConnectionsPaletteTerms(portal: boolean) {
  const { t } = useI18n()
  const connCopy = useConnectionsCopy()
  const capLabel = portal ? REDESIGN_CAPABILITIES_LABEL : t.commandCenter.nav.capabilities.title
  const classicTitle = t.connectorsPage.title
  const redesignTitle = connCopy.page.title

  return useMemo(
    () => connectionsSearchTerms({ capLabel, classicTitle, portal, redesignTitle }),
    [capLabel, classicTitle, portal, redesignTitle]
  )
}

/** Live ⌘/⌃-held state while the palette is open; blur clears so ⌘-Tab never strands it. */
function useModHeld(): boolean {
  const [modHeld, setModHeld] = useState(false)

  useEffect(() => {
    const sync = (event: KeyboardEvent) => setModHeld(event.metaKey || event.ctrlKey)
    const clear = () => setModHeld(false)

    window.addEventListener('keydown', sync, { capture: true })
    window.addEventListener('keyup', sync, { capture: true })
    window.addEventListener('blur', clear)

    return () => {
      window.removeEventListener('keydown', sync, { capture: true })
      window.removeEventListener('keyup', sync, { capture: true })
      window.removeEventListener('blur', clear)
    }
  }, [])

  return modHeld
}

/** Ensure Projects (including host-scanned repos) are loaded even when the
 *  sidebar is collapsed (narrow/tablet viewports) or ⌘K opens from another view. */
export function useEnsurePaletteProjects(): void {
  useEffect(() => {
    if ($gatewayState.get() !== 'open') {
      return
    }

    if ($projectTree.get().length === 0) {
      void refreshProjectTree().finally(() => void scanAndRecordRepos())
    } else {
      void scanAndRecordRepos()
    }
  }, [])
}

/** The palette's live inputs that outlast a selecting row: the mode row reads the mode, and a
 *  reopened page reads the stashed page. */
function usePaletteInputs() {
  return {
    interfaceMode: useStore($interfaceMode),
    pendingPage: useStore($commandPalettePage)
  }
}

function focusPaletteInput(input: HTMLInputElement | null): void {
  if (!input) {
    return
  }

  input.focus({ preventScroll: true })
  const end = input.value.length
  input.setSelectionRange(end, end)
}

function paletteTabStops(dialog: HTMLElement): HTMLElement[] {
  return [...dialog.querySelectorAll<HTMLElement>('a[href], button, input, select, textarea, [tabindex]')].filter(
    element => !element.hasAttribute('disabled') && !element.hasAttribute('aria-hidden') && element.tabIndex >= 0
  )
}

/** Manage focus and Escape directly so the opening shortcut can hand its next key to the palette. */
function usePaletteFocusAndEscape(inputRef: React.RefObject<HTMLInputElement | null>): void {
  useLayoutEffect(() => {
    const previouslyFocused = document.activeElement instanceof HTMLElement ? document.activeElement : null

    focusPaletteInput(inputRef.current)

    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Tab' && !event.altKey && !event.ctrlKey && !event.metaKey) {
        const dialog = inputRef.current?.closest<HTMLElement>('[role="dialog"]')
        const stops = dialog ? paletteTabStops(dialog) : []

        if (stops.length > 0) {
          const current = document.activeElement instanceof HTMLElement ? stops.indexOf(document.activeElement) : -1
          const next = event.shiftKey
            ? current <= 0
              ? stops.length - 1
              : current - 1
            : current === stops.length - 1
              ? 0
              : current + 1

          event.preventDefault()
          event.stopPropagation()
          stops[next]?.focus({ preventScroll: true })
        }

        return
      }

      if (event.key === 'Escape' && !event.defaultPrevented) {
        event.preventDefault()
        setCommandPaletteOpen(false)
      }
    }

    window.addEventListener('keydown', onKeyDown, { capture: true })

    return () => {
      window.removeEventListener('keydown', onKeyDown, { capture: true })

      if (previouslyFocused?.isConnected) {
        requestAnimationFrame(() => {
          const active = document.activeElement
          if (previouslyFocused.isConnected && (!active || active === document.body)) {
            previouslyFocused.focus({ preventScroll: true })
          }
        })
      }
    }
  }, [inputRef])
}

interface PaletteSubPageArgs {
  availableThemes: ReturnType<typeof useTheme>['availableThemes']
  mode: ThemeMode
  page: string | null
  previewTheme: ReturnType<typeof useTheme>['previewTheme']
  resolvedMode: 'light' | 'dark'
  resolveThemeMode: (target: ThemeMode) => 'light' | 'dark'
  setMode: ReturnType<typeof useTheme>['setMode']
  setTheme: ReturnType<typeof useTheme>['setTheme']
  settingsPageGroups: PaletteGroup[]
  t: Translations
  themeName: string
}

function buildPaletteSubPage({
  availableThemes,
  mode,
  page,
  previewTheme,
  resolvedMode,
  resolveThemeMode,
  setMode,
  setTheme,
  settingsPageGroups,
  t,
  themeName
}: PaletteSubPageArgs): PalettePage | null {
  if (!page) {
    return null
  }

  switch (page) {
    case 'theme':
      return {
        title: t.settings.appearance.themeTitle,
        placeholder: t.settings.appearance.themeDesc,
        groups: [
          {
            items: [
              {
                icon: Download,
                id: 'theme-install',
                keywords: ['install', 'marketplace', 'vscode', 'vs code', 'download', 'new', 'color'],
                label: t.commandCenter.installTheme.title,
                to: 'install-theme'
              }
            ]
          },
          {
            heading: t.settings.appearance.colorMode,
            items: THEME_MODES.map(entry => ({
              active: mode === entry.mode,
              icon: entry.icon,
              id: `theme-mode-${entry.mode}`,
              keepOpen: true,
              keywords: ['appearance', 'brightness', 'color mode', t.settings.modeOptions[entry.mode].label],
              label: t.settings.modeOptions[entry.mode].label,
              onHighlight: () => previewTheme(themeName, resolveThemeMode(entry.mode)),
              run: () => recordPaletteModePick(entry.mode, mode, setMode)
            }))
          },
          {
            heading: t.settings.appearance.themeTitle,
            items: availableThemes.map(theme => {
              const previewMode = themeSupportsMode(theme.name, resolvedMode)
                ? resolvedMode
                : resolvedMode === 'dark'
                  ? 'light'
                  : 'dark'

              return {
                active: themeName === theme.name,
                icon: Palette,
                id: `theme-${theme.name}`,
                keepOpen: true,
                keywords: ['theme', 'appearance', 'palette', theme.label, theme.description ?? ''],
                label: theme.label,
                onHighlight: () => previewTheme(theme.name, previewMode),
                run: () => {
                  setTheme(theme.name)

                  if (previewMode !== resolvedMode) {
                    setMode(previewMode)
                  }
                }
              }
            })
          }
        ]
      }
    case 'color-mode':
      return {
        title: t.settings.appearance.colorMode,
        placeholder: t.settings.appearance.colorModeDesc,
        groups: [
          {
            heading: t.settings.appearance.colorMode,
            items: THEME_MODES.map(entry => ({
              active: mode === entry.mode,
              icon: entry.icon,
              id: `mode-${entry.mode}`,
              keepOpen: true,
              keywords: ['appearance', 'brightness', t.settings.modeOptions[entry.mode].label],
              label: t.settings.modeOptions[entry.mode].label,
              onHighlight: () => previewTheme(themeName, resolveThemeMode(entry.mode)),
              run: () => recordPaletteModePick(entry.mode, mode, setMode)
            }))
          }
        ]
      }
    case 'pets':
      return {
        title: t.commandCenter.pets.title,
        placeholder: t.commandCenter.pets.placeholder,
        groups: EMPTY_GROUPS
      }
    case 'install-theme':
      return {
        title: t.commandCenter.installTheme.pageTitle,
        placeholder: t.commandCenter.installTheme.placeholder,
        groups: EMPTY_GROUPS
      }
    case 'settings':
      return {
        title: t.commandCenter.nav.settings.title,
        placeholder: t.settings.search.placeholder,
        groups: settingsPageGroups
      }
    default:
      return null
  }
}

function usePaletteSearchSources(hasSearch: boolean) {
  // Server-backed sources for the type-to-search groups: only needed once the
  // user actually types a filter (empty root ⌘K never displays sessions,
  // archived chats, or MCP servers). Gating on `hasSearch` eliminates 3 HTTP
  // requests and 200-row session indexing on every empty ⌘K open.
  const configQuery = useQuery({
    enabled: hasSearch,
    queryKey: ['command-palette', 'config'],
    queryFn: () => getHermesConfigRecord()
  })

  // staleTime 0 (not the 60s client default): renames, pins, and archives
  // happen in the sidebar while this component is unmounted, so nothing can
  // invalidate these keys — every search must revalidate. The cached page
  // still paints instantly; the live-store overlay below covers the gap.
  const sessionsQuery = useQuery({
    enabled: hasSearch,
    queryKey: ['command-palette', 'sessions'],
    queryFn: () => listAllProfileSessions(200, 1, 'exclude'),
    staleTime: 0
  })

  const archivedQuery = useQuery({
    enabled: hasSearch,
    queryKey: ['command-palette', 'archived'],
    queryFn: () => listAllProfileSessions(200, 0, 'only'),
    staleTime: 0
  })

  return {
    archivedQuery,
    configQuery,
    liveCronSessions: useStore($cronSessions),
    liveMessagingSessions: useStore($messagingSessions),
    liveSessions: useStore($sessions),
    pinnedSessionIds: useStore($pinnedSessionIds),
    removedSessionIds: useStore($removedSessionIds),
    sessionsQuery,
    unconfirmedPinWrites: useStore($unconfirmedPinWrites)
  }
}

function CommandPaletteBody() {
  useEnsurePaletteProjects()
  const { t, locale } = useI18n()
  const portal = usePortalShell()
  const connections = useConnectionsPaletteTerms(portal)
  const { interfaceMode, pendingPage } = usePaletteInputs()
  const bindings = useStore($bindings)
  const worktrees = useStore($repoWorktrees)
  const projectTree = useStore($projectTree)
  const dismissedAutoProjects = useStore($dismissedAutoProjectIds)
  const navigate = useNavigate()

  const { availableThemes, clearThemePreview, mode, previewTheme, resolvedMode, setMode, setTheme, themeName } =
    useTheme()

  // Mode rows preview like theme rows do: paint the committed skin at the
  // highlighted brightness. `system` has to be resolved here — previewTheme
  // paints a concrete light/dark.
  const systemDark = useMediaQuery('(prefers-color-scheme: dark)')

  const resolveThemeMode = useCallback(
    (target: ThemeMode): 'light' | 'dark' => (target === 'system' ? (systemDark ? 'dark' : 'light') : target),
    [systemDark]
  )

  // The first render already has the page and the seed (the key typed on Settings that opened the
  // palette): the next letters can arrive before an effect's update would.
  const [search, setSearch] = useState(() => $commandPaletteSeed.get() ?? '')
  const [page, setPage] = useState(pendingPage)
  const inputRef = useRef<HTMLInputElement>(null)
  const hasSearch = search.trim().length > 0
  const { command, isUnasked, rows } = useTopRow(search, page)

  const updateVersionLabel = useUpdateRowLabel()

  // cmdk's onSelect doesn't forward the triggering event — keep the last
  // click/keydown modifiers so session rows can honour ⌘-Enter / ⌘-click.
  const lastSelectMods = useRef<{ ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }>({
    ctrlKey: false,
    metaKey: false,
    shiftKey: false
  })

  const noteSelectMods = useCallback((event: { ctrlKey: boolean; metaKey: boolean; shiftKey: boolean }) => {
    lastSelectMods.current = {
      ctrlKey: event.ctrlKey,
      metaKey: event.metaKey,
      shiftKey: event.shiftKey
    }
  }, [])

  const modHeld = useModHeld()

  const {
    archivedQuery,
    configQuery,
    liveCronSessions,
    liveMessagingSessions,
    liveSessions,
    pinnedSessionIds,
    removedSessionIds,
    sessionsQuery,
    unconfirmedPinWrites
  } = usePaletteSearchSources(hasSearch)

  // getServers is the shared choke point that also drops malformed (null/
  // scalar) entries, so the palette never lists a server the MCP tab dropped.
  const mcpServers = useMemo(
    () => (hasSearch ? Object.keys(getServers(configQuery.data ?? null)).sort() : []),
    [configQuery.data, hasSearch]
  )

  // The sidebar's stores are where a rename / pin / archive lands first (the
  // server page confirms later). Overlay them on the fetched 200-row page so
  // the palette says what the sidebar says: same title, same pin, and no row
  // the user just archived or deleted.
  const liveRows = useMemo(() => {
    if (!hasSearch) {
      return []
    }

    const byId = new Map(
      [...liveCronSessions, ...liveMessagingSessions, ...liveSessions].map(row => [row.id, row] as const)
    )

    return (sessionsQuery.data?.sessions ?? [])
      .filter(session => !removedSessionIds.has(session.id))
      .map(session => {
        const live = byId.get(session.id)

        return live ? { ...session, pinned: live.pinned, title: live.title } : session
      })
  }, [hasSearch, liveCronSessions, liveMessagingSessions, liveSessions, removedSessionIds, sessionsQuery.data])

  // Same resolution as the sidebar's Pinned section: local pin order first,
  // then server-flagged pins, minus our own in-flight unpins.
  const pinnedSessions = useMemo(() => {
    if (!hasSearch || liveRows.length === 0) {
      return []
    }

    const byAnyId = buildSessionByAnyId(liveRows, [], [])

    return resolvePinnedSessions(pinnedSessionIds, byAnyId, liveRows, unconfirmedPinWrites).map(toSessionEntry)
  }, [hasSearch, liveRows, pinnedSessionIds, unconfirmedPinWrites])

  const sessions = useMemo(() => {
    if (!hasSearch || liveRows.length === 0) {
      return []
    }

    const pinned = new Set(pinnedSessions.map(session => session.id))

    return liveRows.filter(session => !pinned.has(session.id)).map(toSessionEntry)
  }, [hasSearch, liveRows, pinnedSessions])

  // Archived-only pages also backfill active pins; those belong in Pinned, not Archived chats.
  const archivedSessions = useMemo(
    () =>
      hasSearch ? (archivedQuery.data?.sessions ?? []).filter(session => session.archived).map(toSessionEntry) : [],
    [archivedQuery.data, hasSearch]
  )

  // Search/sub-page are local to a mount, and this component remounts per open
  // (keyed by open count), so each open starts clean without a reset effect.

  // Deep-link into a nested page (e.g. `/pet list` → pets picker).
  useEffect(() => {
    if (pendingPage) {
      setPage(pendingPage)
      $commandPalettePage.set(null)
    }
  }, [pendingPage])

  // Landing on a page (deep-link open onto Settings, drilling into a submenu,
  // stepping back out) must leave the filter typeable immediately — the whole
  // point of the pill/⌘K hand-off is "just start typing".
  const prevPageRef = useRef(page)

  useLayoutEffect(() => {
    if (prevPageRef.current === page) {
      return
    }

    prevPageRef.current = page
    focusPaletteInput(inputRef.current)
  }, [page])

  useEffect(() => $commandPaletteSeed.set(null), [])

  const go = useCallback((path: string) => () => navigateToWorkspacePage(navigate, path), [navigate])

  // The active agent's own settings pages: ⌘K is the settings search everywhere.
  const agentSettingsItems = useAgentSettingsItems(go, locale, t, portal && hasSearch)

  // Sessions: plain select = open beside what's already loaded (focus existing
  // tile/main, else a new tab — main only when it's a blank draft);
  // ⌘/⌃-select / ⌘-Enter = force a new tab; ⇧⌘ = own window. Same door as the
  // sidebar, minus the sidebar's licence to spend main.
  const goSession = useCallback(
    (sessionId: string) => (event?: { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean }) => {
      openSessionFromPicker(sessionId, navigate, openSessionIntentFromModifiers(event, 'stack'))
    },
    [navigate]
  )

  // Step up one nested page (or back to the root list), clearing the filter so
  // the parent page doesn't reopen mid-search.
  const goBack = useCallback(() => {
    setSearch('')
    setPage(prev => (prev ? (PAGE_PARENTS[prev] ?? null) : null))
  }, [])

  // Running a keepOpen row (a toggle) changes state the rows themselves report,
  // so the groups have to rebuild without the palette closing. A counter keeps
  // that generic — the palette never learns which stores its contributions read.
  const [selectTick, setSelectTick] = useState(0)

  const contributedItems = usePaletteContributions()

  // The active repo's worktrees → "new conversation in <branch>". This is the
  // ⌘K-typed "I want to work on <branch>" reflex: each entry seeds a fresh
  // session anchored to that worktree's checkout (requestStartWorkSession),
  // so git is the source of truth and edits land in the right tree.
  const branchGroup = useMemo<PaletteGroup[]>(
    () =>
      worktrees.length > 0
        ? [
            {
              heading: t.commandCenter.branches,
              items: worktrees.map(wt => {
                const name = wt.branch?.trim() || wt.path.split('/').pop() || wt.path

                return {
                  icon: GitBranch,
                  id: `worktree-${wt.path}`,
                  keywords: ['branch', 'worktree', 'switch', name, wt.path],
                  label: t.commandCenter.startInBranch(name),
                  run: () => requestStartWorkSession(wt.path)
                }
              })
            }
          ]
        : [],
    [t, worktrees]
  )

  const baseGroups = useMemo<PaletteGroup[]>(() => {
    const settingsTab = (tab: string) => `${SETTINGS_ROUTE}?tab=${tab}`
    const cc = t.commandCenter

    // Projects are the primary way the desktop scopes work, so they're jumpable
    // from the palette. In classic, plain select is a pure scope switch (sidebar
    // enters the project — never spends main); ⌘-Enter / ⌘-click also starts a
    // new session at the project root (stacked as a tab when main holds a chat),
    // previewed by the label swap while ⌘ is held. The redesign has no project
    // scope in its sidebar, so there every row opens that new chat at the root.
    // Rows carry the project's own codicon, matching the sidebar. The pinned
    // "Open folder…" row is the ⌘O upsert.
    const projectGroup: PaletteGroup = {
      heading: cc.projects,
      items: [
        {
          action: 'workspace.openFolder',
          icon: codiconIcon('folder-opened'),
          id: 'project-open-folder',
          keywords: ['open', 'folder', 'directory', 'project', 'add', 'import', 'workspace'],
          label: cc.openFolder,
          run: () => void openFolderAsProject()
        },
        ...filterVisibleProjects(projectTree, dismissedAutoProjects).map(project => ({
          comboHint: 'mod+enter',
          icon: codiconIcon(drawableProjectIcon(project.icon) ?? (project.isNoProject ? 'home' : 'folder-library')),
          id: `project-${project.id}`,
          keywords: ['project', 'workspace', 'go to', project.label, ...(project.path ? [project.path] : [])],
          label: project.label,
          modLabel: cc.newSessionInProject(project.label),
          runWithEvent: (event?: { ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean }) =>
            runProjectRow(portal, project, event)
        }))
      ]
    }

    // Group order is the tiebreaker rankGroups falls back on (stable sort), and
    // exact ties are the common case — "yolo" hits both "Toggle yolo" and a
    // worktree named bb/yolo-* as a whole word. So this order IS the priority:
    // where you're going, then what you can do, then what you can configure.
    return [
      {
        heading: cc.goTo,
        items: [
          {
            action: 'session.new',
            icon: Plus,
            id: 'nav-new',
            keywords: ['chat', 'create'],
            label: cc.nav.newChat.title,
            run: () => runNewSessionCommand()
          },
          ...(canOpenNewWindow()
            ? [
                {
                  action: 'session.newWindow',
                  icon: AppWindow,
                  id: 'nav-new-window',
                  keywords: ['window', 'instance', 'open', 'new'],
                  label: t.keybinds.actions['session.newWindow'],
                  run: () => void openNewWindow()
                }
              ]
            : []),
          {
            action: 'nav.settings',
            icon: Settings,
            id: 'nav-settings',
            label: cc.nav.settings.title,
            run: () => navigateToWorkspacePage(navigate, settingsEntryRoute())
          },
          ...(portal
            ? [
                {
                  action: 'nav.connections' as const,
                  icon: Plug,
                  id: 'nav-connections',
                  keywords: connections.connectors.keywords,
                  label: connections.connectors.title,
                  run: go(CONNECTIONS_ROUTE)
                },
                {
                  action: 'nav.capabilities' as const,
                  icon: Wrench,
                  id: 'nav-capabilities',
                  keywords: ['skills', 'plugins', 'tools', 'capabilities', 'hermes market', 'market'],
                  label: REDESIGN_CAPABILITIES_LABEL,
                  run: go(CAPABILITIES_ROUTE)
                }
              ]
            : [
                {
                  action: 'nav.capabilities' as const,
                  icon: Wrench,
                  id: 'nav-skills',
                  keywords: ['skills', 'tools', 'toolsets', 'mcp', 'capabilities', 'connectors', 'connections'],
                  label: cc.nav.capabilities.title,
                  run: go(CAPABILITIES_ROUTE)
                }
              ]),
          {
            action: 'nav.messaging',
            icon: MessageCircle,
            id: 'nav-messaging',
            label: cc.nav.messaging.title,
            run: go(MESSAGING_ROUTE)
          },
          // The redesign names destinations as its rail does; the other name still finds them.
          {
            action: 'nav.artifacts',
            icon: Package,
            id: 'nav-artifacts',
            keywords: [cc.nav.artifacts.title, t.simplifiedAgents.library],
            label: portal ? t.simplifiedAgents.library : cc.nav.artifacts.title,
            run: go(ARTIFACTS_ROUTE)
          },
          {
            action: 'nav.cron',
            icon: Clock,
            id: 'nav-cron',
            keywords: ['schedule', 'jobs', t.cron.title],
            label: portal ? t.cron.title : t.shell.statusbar.cron,
            run: go(CRON_ROUTE)
          },
          { action: 'nav.profiles', icon: Users, id: 'nav-profiles', label: t.profiles.title, run: go(PROFILES_ROUTE) },
          { action: 'nav.agents', icon: Cpu, id: 'nav-agents', label: t.agents.title, run: go(AGENTS_ROUTE) },
          {
            icon: Starmap,
            id: 'nav-starmap',
            keywords: ['star map', 'memory', 'memories', 'skills', 'graph', 'learning', 'constellation'],
            label: t.starmap.title,
            run: go(STARMAP_ROUTE)
          }
        ]
      },
      projectGroup,
      commandPaletteGroup(interfaceMode, t, contributedItems),
      {
        heading: cc.commandCenter,
        items: [
          // The redesign's Command Center panels live in Settings (Usage, System) and Chats, which
          // its own Settings destinations already search — so these three rows retire with it.
          ...(portal
            ? []
            : [
                {
                  icon: Archive,
                  id: 'cc-sessions',
                  keywords: ['command center', 'sessions', 'pin'],
                  label: cc.sections.sessions,
                  run: go(`${COMMAND_CENTER_ROUTE}?section=sessions`)
                }
              ]),
          {
            icon: Download,
            id: 'session-import',
            keywords: ['import', 'claude', 'codex', 'conversation'],
            label: t.sessionImport.action,
            run: go(SESSION_IMPORT_ROUTE)
          },
          ...(portal
            ? []
            : [
                {
                  icon: Activity,
                  id: 'cc-system',
                  keywords: ['command center', 'system', 'status', 'logs'],
                  label: cc.sections.system,
                  run: go(`${COMMAND_CENTER_ROUTE}?section=system`)
                },
                {
                  icon: BarChart3,
                  id: 'cc-usage',
                  keywords: ['command center', 'usage', 'tokens', 'cost'],
                  label: cc.sections.usage,
                  run: go(`${COMMAND_CENTER_ROUTE}?section=usage`)
                }
              ]),
          {
            icon: RefreshCw,
            id: 'cc-restart-gateway',
            keywords: ['machine', 'hermes', 'gateway', 'restart', 'messaging', 'reconnect', 'system'],
            label: cc.restartGateway,
            run: () => void runGatewayRestart(undefined, { confirm: true })
          },
          // Hermes Cloud updates its agents itself.
          ...(updateVersionLabel === null
            ? []
            : [
                {
                  detail: updateVersionLabel,
                  icon: Download,
                  id: 'cc-update-hermes',
                  keywords: ['update', 'upgrade', 'hermes', 'version', 'system', 'restart'],
                  label: cc.updateHermes,
                  run: () => requestActiveUpdate()
                }
              ]),
          {
            icon: RefreshCw,
            id: 'cc-reload-window',
            keywords: ['reload', 'window', 'refresh', 'restart', 'ui', 'stuck'],
            label: cc.reloadWindow,
            run: () => window.location.reload()
          },
          {
            action: 'view.showBrowser',
            icon: codiconIcon('globe'),
            id: 'cc-open-browser',
            keywords: ['browser', 'web', 'url', 'address', 'open', 'toggle', 'close', 'navigate', 'internet', 'site'],
            label: cc.toggleBrowser,
            run: () => toggleBrowserTab()
          }
        ]
      },
      {
        // Declared before Settings: cmdk keeps group order, so this keeps the
        // theme/mode pickers on top for "theme"/"color" queries instead of
        // buried under a fuzzy Settings match.
        heading: cc.appearance,
        items: [
          {
            icon: Palette,
            id: 'appearance-theme',
            keywords: ['theme', 'appearance', 'color', 'palette', 'skin', 'dark', 'light', 'look'],
            label: cc.changeTheme,
            to: 'theme'
          },
          {
            icon: Sun,
            id: 'appearance-mode',
            keywords: ['appearance', 'color mode', 'brightness', 'dark', 'light', 'system'],
            label: cc.changeColorMode,
            to: 'color-mode'
          },
          {
            icon: PawPrint,
            id: 'appearance-pets',
            keywords: ['pet', 'petdex', 'mascot', 'pets', '/pet', 'paw'],
            label: cc.pets.title,
            to: 'pets'
          },
          {
            icon: Egg,
            id: 'appearance-generate-pet',
            keywords: ['pet', 'generate', 'create', 'make', 'new pet', 'mascot', 'hatch', 'ai'],
            label: cc.generatePet.title,
            run: () => openPetGenerate()
          }
        ]
      },
      {
        heading: cc.settings,
        items: [
          ...settingsDestinationItems({
            copy: redesignNavigationCopy(locale),
            gatewayKeywords: connections.gateways,
            idPrefix: 'set',
            portal,
            t
          }).map(entry => ({
            icon: entry.icon,
            id: entry.id,
            keywords: entry.keywords,
            label: entry.label,
            run: go(settingsTab(entry.tab))
          })),
          ...backupPaletteEntries(t).map(entry => ({ ...entry, id: `set-${entry.id}`, run: go(BACKUP_SETTINGS_HREF) }))
        ]
      }
    ]
    // `selectTick` is a deliberate re-read trigger, not a value: rows report
    // live state through `detail()`, so the groups must rebuild after a select
    // that kept the palette open — eslint only sees an unused dep.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [
    connections,
    contributedItems,
    dismissedAutoProjects,
    go,
    interfaceMode,
    locale,
    portal,
    projectTree,
    selectTick,
    t,
    updateVersionLabel
  ])

  // The long, granular lists (settings fields, API keys, MCP servers, archived
  // chats) only surface once the user types — otherwise they'd bury the
  // navigation entries on an empty palette.
  //
  // Settings results are the DEEP catalog (schema-driven config fields,
  // appearance controls, stored credentials — the same entries the Settings
  // page serves), not a hardcoded key list: ⌘K is the de-facto settings
  // search everywhere, so root and the settings page must agree. The body
  // mounts per open, so the catalog queries fire on open and stay warm.
  const settingsCatalog = useSettingsSearchCatalog(hasSearch)

  const settingsEntryItem = useCallback(
    (entry: SettingsSearchEntry): PaletteItem => ({
      detail: entry.context,
      icon: entry.icon,
      id: `sp-${entry.id}`,
      keywords: [entry.context, entry.description ?? '', ...entry.keywords],
      label: entry.label,
      run: go(`${SETTINGS_ROUTE}?${settingsSearchTargetQuery(entry.target)}`)
    }),
    [go]
  )

  const searchGroups = useMemo<PaletteGroup[]>(() => {
    if (!search.trim()) {
      return []
    }

    const result: PaletteGroup[] = []

    // Paste a raw session id → jump straight to it, even if it predates the
    // recent-200 window the lists below are built from.
    const directId = search.trim()

    if (SESSION_ID_RE.test(directId)) {
      result.push({
        items: [
          {
            icon: MessageCircle,
            id: `goto-${directId}`,
            keywords: ['session', 'id', 'go to', directId],
            label: `${t.commandCenter.goToSession} ${directId}`,
            runWithEvent: goSession(directId)
          }
        ]
      })
    }

    // Paste/type an absolute folder path → open it as a project directly (the
    // ⌘O upsert without the native picker). Same reflex as the raw-session-id
    // row above.
    if (FOLDER_PATH_RE.test(directId)) {
      result.push({
        items: [
          {
            icon: codiconIcon('folder-opened'),
            id: `open-folder-${directId}`,
            keywords: ['open', 'folder', 'project', directId],
            label: t.commandCenter.openFolderAt(directId),
            run: () => void openFolderAsProject(directId)
          }
        ]
      })
    }

    // Deep-link straight to a Capabilities sub-tab. The root "Go to" entry only
    // lands on the top-level Skills view; typing "mcp"/"tools"/"skills" should
    // jump to the exact tab (matches the "not just the top lvl" ask).
    const capLabel = portal ? REDESIGN_CAPABILITIES_LABEL : t.commandCenter.nav.capabilities.title

    result.push({
      heading: capLabel,
      items: [
        {
          icon: Wrench,
          id: 'cap-skills',
          keywords: ['skills', 'capabilities'],
          label: `${capLabel}: ${t.skills.tabSkills}`,
          run: go(`${CAPABILITIES_ROUTE}?tab=skills`)
        },
        {
          icon: SlidersHorizontal,
          id: 'cap-toolsets',
          keywords: ['tools', 'toolsets', 'capabilities'],
          label: portal
            ? `${t.simplifiedAgents.settings}: ${t.skills.tabToolsets}`
            : `${capLabel}: ${t.skills.tabToolsets}`,
          run: go(toolsRoute(portal, $activeGatewayProfile.get()))
        },
        {
          icon: Layers3,
          id: 'cap-connectors',
          keywords: connections.connectors.keywords,
          label: connections.connectors.label,
          run: go(`${portal ? CONNECTIONS_ROUTE : CAPABILITIES_ROUTE}?tab=connectors`)
        },
        {
          icon: Package,
          id: 'cap-plugins',
          keywords: ['plugins', 'extensions', 'desktop plugins', 'agent plugins', 'catalog', 'addon', 'add-on'],
          label: `${capLabel}: ${t.skills.tabPlugins}`,
          run: go(`${CAPABILITIES_ROUTE}?tab=plugins`)
        }
      ]
    })

    // Apply a theme directly from the root search (e.g. "nous" → Nous). Live
    // preview via keepOpen, mirroring the nested theme picker. If the theme
    // can't render the current light/dark mode, flip to the one it supports.
    result.push({
      heading: t.settings.appearance.themeTitle,
      items: availableThemes.map(theme => {
        // Same mode fixup as run(): if a theme cannot render the current
        // light/dark, preview (and commit) in the one mode it supports.
        const previewMode = themeSupportsMode(theme.name, resolvedMode)
          ? resolvedMode
          : resolvedMode === 'dark'
            ? 'light'
            : 'dark'

        return {
          active: themeName === theme.name,
          icon: Palette,
          id: `search-theme-${theme.name}`,
          keepOpen: true,
          keywords: ['theme', 'appearance', 'color', 'skin', theme.name, theme.description],
          label: theme.label,
          onHighlight: () => previewTheme(theme.name, previewMode),
          run: () => {
            setTheme(theme.name)

            if (!themeSupportsMode(theme.name, resolvedMode)) {
              setMode(previewMode)
            }
          }
        }
      })
    })

    // Switch light/dark/system directly (typing "dark" shouldn't require the
    // nested color-mode page).
    result.push({
      heading: t.settings.appearance.colorMode,
      items: THEME_MODES.map(entry => ({
        active: mode === entry.mode,
        icon: entry.icon,
        id: `search-mode-${entry.mode}`,
        keepOpen: true,
        keywords: ['appearance', 'color mode', 'brightness', entry.mode, t.settings.modeOptions[entry.mode].label],
        label: t.settings.modeOptions[entry.mode].label,
        onHighlight: () => previewTheme(themeName, resolveThemeMode(entry.mode)),
        run: () => recordPaletteModePick(entry.mode, mode, setMode)
      }))
    })

    // Pinned before Sessions: rankGroups' stable sort keeps source order on
    // equal scores, so a pin wins a tie with an unpinned row of the same name.
    if (pinnedSessions.length > 0) {
      result.push({
        heading: t.sidebar.pinned,
        items: pinnedSessions.map(session => ({
          icon: Pin,
          id: `pinned-${session.id}`,
          keywords: sessionKeywords(session, 'pinned'),
          label: session.title,
          runWithEvent: goSession(session.id)
        }))
      })
    }

    if (sessions.length > 0) {
      result.push({
        heading: t.commandCenter.sections.sessions,
        items: sessions.map(session => ({
          icon: MessageCircle,
          id: `session-${session.id}`,
          keywords: sessionKeywords(session),
          label: session.title,
          runWithEvent: goSession(session.id)
        }))
      })
    }

    const fieldItems = [
      ...settingsCatalog.subpageEntries,
      ...settingsCatalog.settingEntries,
      ...settingsCatalog.configEntries
    ].map(settingsEntryItem)

    if (fieldItems.length > 0) {
      result.push({ heading: t.commandCenter.settingsFields, items: fieldItems })
    }

    if (portal && agentSettingsItems.length > 0) {
      result.push({ heading: t.settings.pluginPages.agentSettings, items: agentSettingsItems })
    }

    if (settingsCatalog.pluginEntries.length > 0) {
      result.push({
        heading: t.skills.tabPlugins,
        items: settingsCatalog.pluginEntries.map(entry => ({
          detail: entry.context,
          icon: entry.icon,
          id: `sp-${entry.id}`,
          keywords: [entry.context, entry.description ?? '', ...entry.keywords],
          label: entry.label,
          run: go(`${CAPABILITIES_ROUTE}?tab=plugins&plugin=${encodeURIComponent(entry.plugin)}`)
        }))
      })
    }

    if (settingsCatalog.credentialEntries.length > 0) {
      result.push({
        heading: t.settings.nav.apiKeys,
        items: settingsCatalog.credentialEntries.map(settingsEntryItem)
      })
    }

    if (mcpServers.length > 0) {
      result.push({
        heading: t.commandCenter.mcpServers,
        items: mcpServers.map(name => ({
          icon: Wrench,
          id: `mcp-${name}`,
          keywords: ['mcp', 'server', 'tool'],
          label: name,
          run: go(`${CAPABILITIES_ROUTE}?tab=connectors&server=${encodeURIComponent(name)}`)
        }))
      })
    }

    if (archivedSessions.length > 0) {
      result.push({
        heading: t.commandCenter.archivedChats,
        items: archivedSessions.map(session => ({
          icon: Archive,
          id: `archived-${session.id}`,
          keywords: sessionKeywords(session, 'archived'),
          label: session.title,
          run: go(`${SETTINGS_ROUTE}?tab=sessions&session=${encodeURIComponent(session.id)}`)
        }))
      })
    }

    return result
  }, [
    agentSettingsItems,
    archivedSessions,
    availableThemes,
    connections,
    go,
    goSession,
    mcpServers,
    mode,
    pinnedSessions,
    portal,
    previewTheme,
    resolvedMode,
    resolveThemeMode,
    search,
    sessions,
    setMode,
    setTheme,
    settingsCatalog,
    settingsEntryItem,
    t,
    themeName
  ])

  // Branch rows rank below BOTH the fixed groups and the typed-only lists: they
  // scale with whatever worktrees happen to exist, so on a tie they're the least
  // likely thing meant. Everything above is either always-present chrome or a
  // list the search itself asked for. A renamed place found by its classic word leads (the redesign's
  // root list only): the person typed a name the app no longer shows.
  const oldNameGroups = useOldNameRows(search, portal && !page, go)

  const groups = useMemo(
    () => [...oldNameGroups, ...baseGroups, ...searchGroups, ...branchGroup],
    [baseGroups, branchGroup, oldNameGroups, searchGroups]
  )

  // Settings-scoped page (⌘K on the Settings overlay, or its search pill):
  // the same catalog as root, minus everything that isn't settings. Pages
  // always list; the granular entries surface on type, same contract as the
  // root.
  const settingsPageGroups = useMemo<PaletteGroup[]>(() => {
    if (page !== 'settings') {
      return EMPTY_GROUPS
    }

    const settingsTab = (tab: string) => `${SETTINGS_ROUTE}?tab=${tab}`
    const cc = t.commandCenter

    const result: PaletteGroup[] = [
      {
        heading: cc.settings,
        items: [
          ...settingsDestinationItems({
            copy: redesignNavigationCopy(locale),
            gatewayKeywords: connections.gateways,
            idPrefix: 'sp',
            portal,
            t
          }).map(entry => ({
            icon: entry.icon,
            id: entry.id,
            keywords: entry.keywords,
            label: entry.label,
            run: go(settingsTab(entry.tab))
          })),
          ...backupPaletteEntries(t).map(entry => ({ ...entry, id: `sp-${entry.id}`, run: go(BACKUP_SETTINGS_HREF) }))
        ]
      }
    ]

    if (search.trim()) {
      result.push({
        heading: cc.settingsFields,
        items: [
          ...settingsCatalog.subpageEntries,
          ...settingsCatalog.settingEntries,
          ...settingsCatalog.configEntries
        ].map(settingsEntryItem)
      })

      if (settingsCatalog.credentialEntries.length > 0) {
        result.push({
          heading: t.settings.nav.apiKeys,
          items: settingsCatalog.credentialEntries.map(settingsEntryItem)
        })
      }

      if (portal && agentSettingsItems.length > 0) {
        result.push({ heading: t.settings.pluginPages.agentSettings, items: agentSettingsItems })
      }
    }

    return result
  }, [agentSettingsItems, connections, go, locale, page, portal, search, settingsCatalog, settingsEntryItem, t])

  // Nested palette pages (VS Code-style submenus). Only construct the active
  // subpage so opening the root ⌘K palette never runs theme luminance checks
  // or allocates unused subpage item trees.
  const activePage = useMemo<PalettePage | null>(
    () =>
      buildPaletteSubPage({
        availableThemes,
        mode,
        page,
        previewTheme,
        resolvedMode,
        resolveThemeMode,
        setMode,
        setTheme,
        settingsPageGroups,
        t,
        themeName
      }),
    [
      availableThemes,
      mode,
      page,
      previewTheme,
      resolvedMode,
      resolveThemeMode,
      setMode,
      setTheme,
      settingsPageGroups,
      t,
      themeName
    ]
  )

  const unrankedGroups = activePage ? activePage.groups : groups
  const matches = useMemo(() => rankGroups(unrankedGroups, search), [unrankedGroups, search])
  const visibleGroups: PaletteGroup[] = useWithAskHermes(matches, search, page)
  // The HighlightWatcher inside <Command> reports the highlighted row (arrows
  // or hover) from the cmdk store. Resolve it back to its PaletteItem so
  // preview-capable rows (the theme pickers) can paint live. Any other
  // highlight clears the preview.
  const itemByValue = useMemo(() => {
    const map = new Map<string, PaletteItem>()

    for (const group of visibleGroups) {
      for (const item of group.items) {
        map.set(paletteValue(item), item)
      }
    }

    return map
  }, [visibleGroups])

  const handleHighlight = useCallback(
    (value: string) => {
      const item = itemByValue.get(value)

      if (!isUnasked(value) && item?.onHighlight) {
        item.onHighlight()
      } else {
        clearThemePreview()
      }
    },
    [clearThemePreview, isUnasked, itemByValue]
  )

  // A preview lives only while its rows show. If the page changes, give the
  // paint back to the committed appearance.
  useEffect(() => {
    clearThemePreview()
  }, [page, clearThemePreview])

  // Clear at close START, not at unmount. The body stays mounted through the
  // whole exit animation (see CommandPalette), so an unmount clear would
  // revert the theme only after the fade. The unmount return is the backstop
  // for a body that dies without a close (a remount on reopen).
  const paletteOpen = useStore($commandPaletteOpen)

  useEffect(() => {
    if (!paletteOpen) {
      clearThemePreview()
    }
  }, [paletteOpen, clearThemePreview])

  useEffect(() => clearThemePreview, [clearThemePreview])

  const handleSelect = useCallback((item: PaletteItem) => {
    if (item.to) {
      setPage(item.to)
      setSearch('')

      return
    }

    completeFlow('command_palette')
    recordAction(item.action ?? 'other', 'palette')

    if (!$setupGuideOnboarding.get()) {
      leaveIntro()
    }

    if (item.runWithEvent) {
      item.runWithEvent(lastSelectMods.current)
    } else {
      item.run?.()
    }

    // Clear stashed modifiers so a plain Enter after a ⌘-click isn't sticky.
    lastSelectMods.current = { ctrlKey: false, metaKey: false, shiftKey: false }

    if (!item.keepOpen) {
      closeCommandPalette()

      return
    }

    // Staying open means the rows are still on screen — re-read anything they
    // report (a toggle's on/off) so the note isn't showing the previous state.
    setSelectTick(tick => tick + 1)
  }, [])

  usePaletteFocusAndEscape(inputRef)

  if (typeof document === 'undefined') {
    return null
  }

  return createPortal(
    <>
      {paletteOpen && (
        <div
          aria-hidden
          className="fixed inset-0 z-(--z-over-modal)"
          onPointerDown={event => {
            event.preventDefault()
            setCommandPaletteOpen(false)
          }}
        />
      )}
      <FocusScope.Root
        asChild
        loop
        onMountAutoFocus={event => event.preventDefault()}
        onUnmountAutoFocus={event => event.preventDefault()}
        trapped
      >
        <div
          aria-label={t.commandCenter.paletteTitle}
          aria-modal="true"
          className={cn(
            HUD_POSITION,
            HUD_SURFACE,
            'z-(--z-over-modal-content) w-[min(34rem,calc(100vw-2rem))] overflow-hidden [contain:layout_style]'
          )}
          role="dialog"
        >
          <Command className="bg-transparent" loop shouldFilter={false} {...command}>
            <HighlightWatcher onValue={handleHighlight} />
            {activePage && (
              <button
                className="flex w-full items-center gap-1.5 border-b border-border px-3 py-1.5 text-left text-xs text-muted-foreground transition-colors hover:text-foreground"
                onClick={goBack}
                type="button"
              >
                <ChevronLeft className="size-3.5" />
                <span>{t.commandCenter.back}</span>
                <span className="text-muted-foreground/50">/</span>
                <span className="font-medium text-foreground">{activePage.title}</span>
              </button>
            )}
            <CommandInput
              className={HUD_TEXT}
              onKeyDown={event => {
                // Capture modifiers before cmdk's Enter fires onSelect (which
                // swipes the inviting MouseEvent and hands us nothing).
                noteSelectMods(event)

                if (!activePage) {
                  return
                }

                // In a submenu: Esc and empty-input Backspace step back out
                // instead of closing the whole palette.
                if (event.key === 'Escape' || (event.key === 'Backspace' && search === '')) {
                  event.preventDefault()
                  event.stopPropagation()
                  goBack()

                  return
                }
              }}
              onValueChange={setSearch}
              placeholder={activePage ? activePage.placeholder : t.commandCenter.searchPlaceholder}
              ref={inputRef}
              right={page === 'pets' ? <PetInlineToggle /> : undefined}
              value={search}
            />
            <CommandList className="dt-portal-scrollbar max-h-[min(20rem,56vh)]">
              {/* Server-driven pages render their own list; the rest show groups. */}
              {page === 'pets' ? (
                <PetPalettePage
                  onGenerate={() => {
                    closeCommandPalette()
                    openPetGenerate()
                  }}
                  search={search}
                />
              ) : page === 'install-theme' ? (
                <MarketplaceThemePage onPickTheme={setTheme} search={search} />
              ) : (
                <PaletteGroups
                  bindings={bindings}
                  groups={visibleGroups}
                  modHeld={modHeld}
                  noResultsLabel={t.commandCenter.noResults}
                  onSelectItem={handleSelect}
                  onSelectMods={noteSelectMods}
                  {...rows}
                />
              )}
            </CommandList>
          </Command>
        </div>
      </FocusScope.Root>
    </>,
    getPalettePortalHost()
  )
}
