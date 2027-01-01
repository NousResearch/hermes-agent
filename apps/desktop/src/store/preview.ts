import { pathToFileUrl, randomUuid } from '@hermes/shared'
import { atom, computed } from 'nanostores'

import { togglePaneReveal, withoutPaneOverlays } from '@/components/pane-shell'
import { $shownOverlayPane } from '@/components/pane-shell/narrow-overlay-state'
import { findGroup, findGroupOfPane } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
  $narrowViewport,
  dismissTreePane,
  isPaneVisible,
  setTreeSideCollapsed
} from '@/components/pane-shell/tree/store'
import { holdTabOpeners } from '@/components/pane-shell/tree/tab-opener'
import type { AgentFile } from '@/lib/desktop-fs'
import { isWindowsAbsolutePath } from '@/lib/path-compare'
import {
  capturePreviewAnnotateDestination,
  clearPreviewAnnotateDestination,
  rememberPreviewAnnotateDestination
} from '@/lib/preview-annotate/handoff'
import {
  classifyLocalPreviewFile,
  fileBasename,
  fileExtension,
  isRenamedDescendantPath
} from '@/lib/preview-file-target'
import { readJson, writeKey } from '@/lib/storage'
import { normalize } from '@/lib/text'

import { $browserPages, addressToSave, forgetBrowserPage, forgetReplacedPage, noteBrowserPage } from './browser-pages'
import { recordFeatureUse } from './desktop-metrics'
import { hostedArtifactTarget } from './hosted-artifact-list'
import { $rightRailActiveTabId, fileBrowserSide, type RightRailTabId, selectRightRailTab } from './layout'
import { agentPageOr, keepAgentTab, turnAgent } from './preview-agent-tab'
import { adoptClosedPages, rememberClosedPages } from './preview-closed-page'
import { previewCommentOwner, roomInFront, roomOfOpen } from './preview-comment-owner'
import { $dirtyPreviewUrls, holdDraftedTabs, prunePreviewDrafts, setPreviewDraft } from './preview-edit'
import { $previewOpening, clearExplicitPreviewOpen, noteExplicitPreviewOpen, PREVIEW_TILE_PREFIX, previewPaneAway } from './preview-explicit'
import {
  $adoptingDraftId,
  $draftMachine,
  $pendingRuntimeByTab,
  $rotatedSessionIds,
  $selectionIsListed,
  bucketTabsFor,
  chatMachine,
  createMountedPreviewTabs,
  currentSessionId,
  drawerShowsTab,
  onOtherMachine,
  ownerIdentity,
  type PreviewOwner,
  sessionConnectionId,
  setPendingRuntime,
  tabsOnSameMachine
} from './preview-ownership'
import { closingForAgent, holdPagesToAsk, isAgentClosing, movePage } from './preview-page-close'
import { parseTabList, persistableTabs, savePageAddress, savePoppedTab, TABS_STORAGE_KEY, watchPageAddresses } from './preview-persistence'
import { normalizeProfileKey } from './profile'
import {
  $activeSessionId,
  $connection,
  $selectedStoredSessionId
} from './session'
import { $focusedSessionIsTile, $focusedStoredSessionId } from './session-focus'
import { $portalShell } from './shell-variant'
import { canOpenBrowserWindow, isBrowserWindow, openBrowserInNewWindow, windowBrowserTabId } from './windows'

/**
 * PREVIEW RAIL — one list of tabs, one way in.
 *
 * Everything the rail can show is a `PreviewTarget` in `$previewTabs`: a file
 * on disk, a live URL, or a generated artifact. There is no privileged "live
 * preview" slot alongside the tabs; `openPreview` is the only entry point, so
 * a tool result, a file-browser click, and an artifact card all travel the
 * same road and behave identically once open.
 *
 * Every tab belongs to the session that opened it (#73890): the drawer shows
 * the focused session's tabs plus the pinned ones, and a hidden session's
 * tabs stay alive until it comes back. Tabs close when you close them.
 */

/** How an HTML file target shows: the live page, or its source. */
export type PreviewRenderMode = 'preview' | 'source'

export interface PreviewTarget {
  agentFile?: AgentFile
  binary?: boolean
  byteSize?: number
  /** Inline image bytes (a `data:` URL) when the renderer already holds them —
   * e.g. a pasted/dropped screenshot whose only on-disk copy is a transient
   * path the preview can't reliably re-read. Rendered directly and NOT
   * persisted (it would bloat localStorage). */
  dataUrl?: string
  /** `artifact` targets have nothing behind them on disk or on the network —
   * `url` is an id into the artifact registry, which owns the content. They
   * are what lets the rail preview generated HTML the workspace never saw.
   * `hosted` targets are the account's hosted artifacts: `url` is the artifact's address in the
   * Portal, drawn in a view of its own that no page tool reaches (store/hosted-artifacts.ts). */
  kind: 'artifact' | 'file' | 'hosted' | 'url'
  label: string
  large?: boolean
  language?: string
  mimeType?: string
  path?: string
  /** `directory`/`missing` are typed non-previewable results from main-process
   * normalization (#101683): they never reach `openPreview` — callers branch on
   * them for the native folder action / not-found reporting instead. */
  previewKind?: 'binary' | 'directory' | 'html' | 'image' | 'missing' | 'pdf' | 'text'
  renderMode?: PreviewRenderMode
  /** Tombstone set when a read/watch confirmed the file is gone. The tab stays
   *  open for the session showing an explicit "file no longer exists" state,
   *  but is dropped at the next restore so day-2 boots stop re-probing it. */
  missing?: boolean
  /** The gateway whose localhost `url` means, when that is not the tab's own chat's: a link from a
   *  terminal tab or a pinned note. */
  machine?: { connectionId: string; profile?: string }
  source: string
  /** Runtime-only target that cannot be restored from persisted state. */
  transient?: boolean
  url: string
}

export interface PreviewServerRestart {
  message?: string
  status: 'complete' | 'error' | 'running'
  taskId: string
  url: string
}

export interface PreviewTab {
  /** Gateway connection id that owned this tab when it was opened, so a same-profile
   *  rename on gateway A never retargets a tab pointing at the same path on gateway B. */
  connectionId?: string
  id: RightRailTabId
  target: PreviewTarget
  /** Stored id of the session that owns the tab. Absent on a tab opened in a
   *  fresh draft (adopted when the draft becomes a session) and on legacy rows
   *  written before session scoping (decodePreviewTabs migrates those to
   *  pinned). */
  sessionId?: string
  /** Pinned tabs render in EVERY session — the explicit cross-session
   *  workspace. Everything else is visible only in the session that owns it.
   *  Always written by this build, so a missing flag marks a legacy row. */
  pinned?: boolean
  /** The group chat whose bot opened the tab (`roomPageOwner`): no other chat's agent may use it. */
  room?: string
  /** The group room the user was in when opening it, by its composer's key. */
  openedInRoom?: string
}

/** Superseded by the tab list above; cleared so it can't leak forever. */
const LEGACY_SESSION_REGISTRY_KEY = 'hermes.desktop.sessionPreviews.v1'

/** Upgrade tabs persisted by builds that classified PDFs as generic binary.
 * Without this restore-time migration, an already-open PDF keeps taking the
 * obsolete raw-binary path after Desktop itself has been upgraded. */
export function decodePreviewTabs(raw: string): PreviewTab[] {
  return parseTabList(JSON.parse(raw) as unknown)
}

/** The tabs a profile's rail is showing, keyed by profile. */
type TabsByProfile = Map<string, PreviewTab[]>

/** Read every profile's bucket. A value written by a build that stored ONE
 *  global array is held back and adopted by the first scope to arrive rather
 *  than dropped — tabs the user can see are the tabs that must survive. */
let pendingLegacyTabs: PreviewTab[] | null = null

function loadTabsByProfile(): TabsByProfile {
  const stored = readJson<unknown>(TABS_STORAGE_KEY)

  if (Array.isArray(stored)) {
    pendingLegacyTabs = parseTabList(stored)

    return new Map()
  }

  if (!stored || typeof stored !== 'object') {
    return new Map()
  }

  const byProfile: TabsByProfile = new Map()

  for (const [key, value] of Object.entries(stored as Record<string, unknown>)) {
    byProfile.set(normalizeProfileKey(key), parseTabList(value))
  }

  return byProfile
}

const tabsByProfile = loadTabsByProfile()

function persistTabs() {
  // Built with defineProperty semantics: a profile key like `__proto__` stays an own key.
  const buckets = Object.fromEntries(
    [...tabsByProfile]
      .map(([key, tabs]) => [key, persistableTabs(tabs)] as const)
      .filter(([, tabs]) => tabs.length > 0)
  )

  // `dataUrl` holds inline bytes that cannot be restored; drop the key wherever
  // it survives the filter above (an image tab). An empty map removes the key
  // rather than storing `{}`, matching the tiles store.
  writeKey(
    TABS_STORAGE_KEY,
    Object.keys(buckets).length === 0
      ? null
      : JSON.stringify(buckets, (key, value) => (key === 'dataUrl' ? undefined : value))
  )
}

// Tabs are scoped to THE CHAT ON SCREEN, not to the window's gateway socket.
// `session-states.ts` resolves the focused session's owner and pushes it here
// via `setPreviewScope`; the two must not be conflated, because a focused tab
// does not swap the socket — every bot chat is served by one pooled backend, so
// a socket-keyed rail showed one agent's preview in every agent's chat. That is
// the same trap `bot-row.tsx` documents for the roster highlight. (It also owns
// the resolver, so it pushes rather than having this module reach for it — this
// file is already imported by session-states.ts.)
//
// Which bucket the atom mirrors. A RENAME moves the view without the scope
// changing, so this has to follow the rename or the persist subscriber below
// would resurrect the bucket the rename just deleted.
let viewKey = 'default'

export const $previewTabs = atom<PreviewTab[]>([])

// Adoption phase: emissions that carry storage THIS MODULE JUST READ, not a
// change. nanostores' subscribe fires immediately, and writing what was just
// read back is a data-loss clobber: every renderer boots against storage it
// has not adopted yet, and echoing the empty view back overwrites the real
// record before adoption can read it. A legacy single-array store is wiped
// this way before `pendingLegacyTabs` is ever adopted; a bucket store loses
// its `default` bucket the same way.
let adoptingStoredTabs = true

// Set while only one Browser's address changes: that is saved into its own entry
// (`savePageAddress`), never as this window's whole list.
let savingAddress = false

$previewTabs.subscribe(tabs => {
  if (adoptingStoredTabs) {
    return
  }

  // `subscribe` hands a readonly view; the bucket is a mutable store of its own.
  tabsByProfile.set(viewKey, [...tabs])

  if (savingAddress) {
    return
  }

  persistTabs()
  forgetGonePendingTabs()
})

watchPageAddresses()

// Seed the view with this renderer's own bucket. Without it the primary
// profile's rail never restores: `viewKey` already IS 'default', so
// `setPreviewScope` early-returns and nothing else moves the bucket into the
// atom. Suppressed like the creation emission above — a persist here would
// echo the just-read record back out (wiping a legacy store before adoption).
$previewTabs.set(tabsByProfile.get(viewKey) ?? [])
adoptingStoredTabs = false

/** Re-home the rail onto the profile that owns the chat on screen. Called by
 *  `session-states.ts` whenever the focused session (or its resolved owner)
 *  changes; the previous agent's tabs must not leak into the next one. */
export function setPreviewScope(scope: string) {
  const next = normalizeProfileKey(scope) || 'default'

  if (next === viewKey) {
    return
  }

  applyPreviewScope(next)
}

export function getPreviewScope(): string {
  return viewKey
}

/** Swap the view onto `next`'s bucket (legacy tabs ride along into it). Split
 *  from `setPreviewScope` so `adoptPersistedBrowserTab` can force a re-home
 *  onto the bucket a persisted tab lives in — the same-key early return above
 *  would skip exactly that case (a fresh pop-out renderer starts on 'default'
 *  while the popped tab belongs to another profile). */
function applyPreviewScope(next: string) {
  if (pendingLegacyTabs) {
    tabsByProfile.set(next, [...(tabsByProfile.get(next) ?? []), ...pendingLegacyTabs])
    pendingLegacyTabs = null
    persistTabs()
  }

  viewKey = next
  $previewTabs.set(tabsByProfile.get(next) ?? [])
}

/** Drop one profile's rail. Delete counterpart of the tiles store's
 *  `dropTilesForProfile`, which profile deletion calls. `local` (default true)
 *  is false for a REMOTE profile deletion: the tab list is memory/renderer
 *  state, but the cookie jar lives in LOCAL userData, so only a local delete
 *  may clear it (F4). */
export function dropPreviewTabsForProfile(profile: string, local = true) {
  const key = normalizeProfileKey(profile)

  tabsByProfile.delete(key)
  // A new list either way: a page kept for the deleted agent ends when it is read again.
  updateTabs(key !== viewKey, () => $previewTabs.set(key === viewKey ? [] : [...$previewTabs.get()]))

  // P2-7 (#150283): the imported real-profile sign-ins record + per-profile cookie jar live in
  // Electron main (userData); signal main to drop them so a later same-named profile does not
  // inherit the cookies. Called from a profile-delete handler, never at module load.
  //
  // F4: a REMOTE profile's jar lives on another machine — deleting it must never clear the
  // same-named LOCAL profile's jar. Only a local deletion touches local userData.
  if (local) {
    void window.hermesDesktop?.dropPreviewSigninsForProfile?.({ profile: key })?.catch(() => undefined)
  }
}

/** Move one profile's rail to another. Rename counterpart of the tiles store's
 *  `migrateTilesForProfile`: without it a rename strands the tabs under a
 *  profile that no longer exists. */
export function migratePreviewTabsForProfile(oldProfile: string, newProfile: string) {
  const from = normalizeProfileKey(oldProfile)
  const to = normalizeProfileKey(newProfile)

  if (from === to) {
    return
  }

  const moved = tabsByProfile.get(from)

  if (moved) {
    tabsByProfile.delete(from)
    tabsByProfile.set(to, [...(tabsByProfile.get(to) ?? []), ...moved])
  }

  // The view belongs to the renamed profile; only its NAME changed. Re-point it
  // BEFORE the atom is set, so the persist subscriber writes the new bucket
  // rather than resurrecting the one just deleted.
  const wasInView = from === viewKey

  if (wasInView) {
    viewKey = to
  }

  persistTabs()

  if (wasInView) {
    $previewTabs.set(tabsByProfile.get(to) ?? [])
  }

  // P2-7 (#150283): move the imported sign-ins record + per-profile cookie jar (Electron main,
  // userData) old→new so the rename does not strand or orphan the cookies.
  void window.hermesDesktop?.migratePreviewSigninsForProfile?.({ oldProfile: from, newProfile: to })?.catch(() => undefined)
}

if (typeof window !== 'undefined') {
  try {
    window.localStorage.removeItem(LEGACY_SESSION_REGISTRY_KEY)
  } catch {
    // Storage access can throw in locked-down contexts; nothing depends on it.
  }
}

/** The tabs an agent tool acting for `owner` (default: the focused session)
 *  may read or drive: never another session's hidden tab, and never another
 *  profile's pin. A popped-out Browser renderer answers only for the one tab
 *  it shows (the chat window decided the requester may see it —
 *  `previewTabIdsVisibleTo`). */
export function previewTabsFor(owner: PreviewOwner = $focusedStoredSessionId.get()): PreviewTab[] {
  if (isBrowserWindow()) {
    const own = windowBrowserTabId()

    return $previewTabs.get().filter(tab => tab.id === own)
  }

  return bucketTabsFor($previewTabs.get(), ownerIdentity(owner), viewKey, viewKey)
}

/** A Browser tab of a profile that is out of view, with the bucket it lives in.
 *  Browser tabs only: their ids are minted unique, while a draft file's id is
 *  its path, so the same file open under two profiles would match the wrong
 *  one and show it with the other profile's sign-ins. */
function backgroundBrowserTab(tabId: string) {
  for (const [profile, tabs] of tabsByProfile) {
    const index = profile === viewKey ? -1 : tabs.findIndex(tab => tab.id === tabId && tab.target.kind === 'url')

    if (index !== -1) {
      return { index, profile, tabs }
    }
  }

  return null
}

/** The open tab `tabId`: the view's own list first, then a Browser of any other
 *  profile. Switching to another agent's chat swaps the rail onto that profile,
 *  and the page left behind is still an open tab whose body must survive. */
export function previewTabInAnyProfile(tabId: string): PreviewTab | undefined {
  const background = backgroundBrowserTab(tabId)

  return $previewTabs.get().find(tab => tab.id === tabId) ?? background?.tabs[background.index]
}

/** Whether the tab is open in any profile, on screen or not. */
export const isPreviewTabOpen = (tabId: string): boolean =>
  [...tabsByProfile.values()].some(tabs => tabs.some(tab => tab.id === tabId))

/** Ids of the tabs `owner` may see in ANY profile's rail, for scoping a
 *  request to a popped-out Browser window: a background session's Browser
 *  can be popped out while another profile is in view. Its own tabs count in
 *  every bucket; pins only in its own profile's. */
export function previewTabIdsVisibleTo(owner: PreviewOwner): string[] {
  const who = ownerIdentity(owner)

  const buckets: [string, readonly PreviewTab[]][] = [
    [viewKey, $previewTabs.get()],
    ...[...tabsByProfile].filter(([key]) => key !== viewKey)
  ]

  return buckets.flatMap(([key, tabs]) => bucketTabsFor(tabs, who, key, viewKey)).map(tab => tab.id)
}

/** The FOCUSED session's own tabs, pins and its pending runtime tabs. */
export const $visiblePreviewTabs = computed(
  [$previewTabs, $focusedStoredSessionId, $rotatedSessionIds, $pendingRuntimeByTab, $activeSessionId, $focusedSessionIsTile, $selectionIsListed, $adoptingDraftId, $draftMachine],
  (tabs, sessionId, rotated, pending, activeRuntime, focusedIsTile, selectionIsListed, adoptingId) =>
    tabs.filter(tab =>
      drawerShowsTab(tab, { activeRuntime, adoptingId, focusedIsTile, pending, rotated, selectionIsListed, sessionId })
    )
)

/** Every chat on screen's shown tabs, kept mounted across split focus changes. */
export const $mountedPreviewTabs = createMountedPreviewTabs($previewTabs, $visiblePreviewTabs)

// The tab each session last had in front, so switching back to a session
// fronts what it was showing instead of its first tab. Memory-only.
const activeTabBySession = new Map<string, RightRailTabId>()

export function rememberActiveTab(sessionId: null | string, tabId: RightRailTabId | null): void {
  const key = currentSessionId(sessionId)

  if (key && tabId) {
    activeTabBySession.set(key, tabId)
  }
}

/** How far an agent's open or close may reach. `runtimeId` is the runtime that
 *  asked; null/undefined = the user's own gesture, which is never off screen.
 *  `offscreen`: another chat is in front, so the change must not move, reveal
 *  or select anything there. `ownOnly`: it is a chat tab, which then also
 *  leaves other chats' pinned pages alone (the primary chat still shares them). */
function agentReach(
  sessionId: null | string,
  runtimeId: null | string | undefined
): { offscreen: boolean; ownOnly: boolean } {
  if (runtimeId == null) {
    return { offscreen: false, ownOnly: false }
  }

  const owner = currentSessionId(sessionId)
  const isPrimaryRuntime = runtimeId === $activeSessionId.get()
  const inFront = owner === currentSessionId($focusedStoredSessionId.get()) && (owner !== null || isPrimaryRuntime)
  const isPrimary = isPrimaryRuntime || (owner !== null && owner === currentSessionId($selectedStoredSessionId.get()))

  return { offscreen: !inFront, ownOnly: !inFront && !isPrimary }
}

/** True when an agent's request comes from a chat that is not in front.
 *  Omitted owner = a request that names no chat, taken as the one in front. */
export function isOffscreenRequest(owner?: PreviewOwner): boolean {
  if (owner === undefined) {
    return false
  }

  const { runtimeId, sessionId } = ownerIdentity(owner)

  return agentReach(sessionId, runtimeId).offscreen
}

/** Whether `owner` may still act on `tabId`, to ask again during an action. Its
 *  own page stays its own, whichever chat is in front and even while a new
 *  chat's id arrives. A page it only reaches through another chat's pin is lost
 *  when that pin goes, or when `owner` may no longer use pins. */
export function previewAccess(owner: PreviewOwner | undefined, tabId: string): () => boolean {
  if (owner === undefined || previewTabIdsVisibleTo({ ...ownerIdentity(owner), ownOnly: true }).includes(tabId)) {
    return () => true
  }

  return () => previewTabIdsVisibleTo(owner).includes(tabId)
}

/** The tab `owner`'s session last had in front while it is NOT the focused
 *  one. Null for the focused session: what is on screen says that. */
export function offscreenFrontTabId(owner: PreviewOwner): RightRailTabId | null {
  const key = currentSessionId(ownerIdentity(owner).sessionId)

  return key && key !== currentSessionId($focusedStoredSessionId.get()) ? (activeTabBySession.get(key) ?? null) : null
}

/** Rekey a rotated conversation's tabs onto its new stored id. Every profile
 *  bucket, not just the view: a background tile's conversation rotates too. */
export function rekeyPreviewTabsSession(previousId: string, nextId: string): void {
  // Both ends resolve to their current tips first: a late or replayed event
  // can name an id that already rotated, or point back at an older tip, and
  // linking anything but two distinct tips would close an alias cycle.
  const from = currentSessionId(previousId)
  const to = currentSessionId(nextId)

  if (!from || !to || from === to) {
    return
  }

  const owned = (tab: PreviewTab) => currentSessionId(tab.sessionId) === from

  const rekey = (tabs: PreviewTab[]) =>
    tabs.some(owned) ? tabs.map(tab => (owned(tab) ? { ...tab, sessionId: to } : tab)) : null

  let backgroundChanged = false

  for (const [key, tabs] of tabsByProfile) {
    const next = key === viewKey ? null : rekey(tabs)

    if (next) {
      tabsByProfile.set(key, next)
      backgroundChanged = true
    }
  }

  if (backgroundChanged) {
    persistTabs()
  }

  const view = rekey($previewTabs.get())

  // Only after the rekey: `owned` resolves through the map as it was.
  $rotatedSessionIds.set(new Map([...$rotatedSessionIds.get(), [from, to]]))

  if (view) {
    $previewTabs.set(view)
  }

  const remembered = activeTabBySession.get(from)

  if (remembered) {
    activeTabBySession.set(to, remembered)
  }
}

/** The owning profile of a tab for partition resolution (#150283 F2): the
 *  workspace the tab is being rendered in — the `viewKey` bucket the caller
 *  (the preview pane) already shows — never a global first-match-by-id search.
 *  A session-less draft tab in a named profile's workspace must ride that
 *  profile's jar, never default the shared `persist:hermes-preview` jar and
 *  expose the default profile's sign-ins to that workspace.
 *
 *  G1 (#150283, security): a draft FILE tab derives its id from the file URL
 *  alone (no profile, no session), so the SAME html file opened as a draft under
 *  two profiles collides on one id. A global first-match search returned whichever
 *  bucket happened to iterate first, so a `default` draft of a file also open in
 *  `work` resolved to `work`'s cookie jar — regressing the per-profile isolation.
 *  The preview pane renders the tab it holds for the view on screen, so the tab's
 *  owner is that view (`viewKey`): resolve from the viewed bucket, not a scan of
 *  every profile's. (A popped-out renderer force-re-homes `viewKey` onto the
 *  bucket the persisted tab lives in via `adoptPersistedBrowserTab` before this
 *  is read, so `viewKey` is the authoritative owner there too.)
 *
 *  The one tab rendered for another view is a Browser kept alive off screen
 *  (`backgroundBrowserTab`); its unique id names its own profile. */
export function previewTabOwnerProfile(tabId: string | null | undefined): string {
  return (tabId && backgroundBrowserTab(tabId)?.profile) || viewKey
}

$rightRailActiveTabId.listen(tabId => {
  const tab = tabId ? $mountedPreviewTabs.get().find(item => item.id === tabId) : undefined

  if (tab) {
    rememberActiveTab((!tab.pinned && tab.sessionId) || $focusedStoredSessionId.get(), tab.id)
  }
})

/** What the focused drawer fronts; a tab `reveal()` cannot show is skipped. */
export function preferredVisibleTabId(): RightRailTabId | null {
  const frontable = $visiblePreviewTabs.get().filter(tab => !$poppedBrowserTabIds.get().has(tab.id) && !previewPaneAway(tab.id))
  const active = $rightRailActiveTabId.get()

  if (active && frontable.some(tab => tab.id === active)) {
    return active
  }

  const key = currentSessionId($focusedStoredSessionId.get())
  const remembered = key ? activeTabBySession.get(key) : undefined

  if (remembered && frontable.some(tab => tab.id === remembered)) {
    return remembered
  }

  return frontable[0]?.id ?? null
}

/** A fresh draft has no session yet, so tabs opened there are ownerless (the
 *  drawer of every draft shows them). Called where the draft's first send
 *  assigns its stored id — beside the composer draft's own hand-over — so the
 *  tabs follow it into the conversation. Never on a focus change: clicking an
 *  existing session or a side tile must leave the draft's tabs in the draft.
 *  `chat` is the agent the new chat was made for: a draft page of another agent,
 *  or of the same name on another machine, stays in that agent's own draft. */
export function adoptDraftPreviewTabs(
  storedSessionId: string,
  chat?: null | { connectionId: string; profile: string }
): void {
  const machine = chat?.connectionId.trim() || sessionConnectionId(storedSessionId) || chatMachine(null)

  if (chat && (normalizeProfileKey(chat.profile) || 'default') !== viewKey) {
    return
  }

  const pending = $pendingRuntimeByTab.get()
  // A tab a live runtime opened before its stored id is that runtime's, not
  // the draft's.
  const draftOwned = (tab: PreviewTab) =>
    tab.sessionId == null && !tab.pinned && !pending.has(tab.id) && !onOtherMachine(tab, machine)

  const tabs = $previewTabs.get()

  if (tabs.some(draftOwned)) {
    $previewTabs.set(tabs.map(tab => (draftOwned(tab) ? { ...tab, sessionId: storedSessionId } : tab)))
  }

  adoptClosedPages(storedSessionId, page => page.profile === viewKey && !page.runtimeId && draftOwned(page.tab))
}

/** Drop the runtime notes of tabs no profile bucket holds any more (closed,
 *  pruned, or their profile dropped). */
function forgetGonePendingTabs(): void {
  const pending = $pendingRuntimeByTab.get()

  if (pending.size === 0) {
    return
  }

  const alive = new Set<string>([...tabsByProfile.values()].flatMap(tabs => tabs.map(tab => tab.id)))

  if ([...pending.keys()].some(id => !alive.has(id))) {
    $pendingRuntimeByTab.set(new Map([...pending].filter(([id]) => alive.has(id))))
  }
}

/** `runtimeId`'s stored id was just bound (its session state went from no
 *  stored id to `storedSessionId`): the tabs it opened before then are that
 *  session's. Called by the session-state layer at that transition — never on
 *  a selection change, which is also what resuming another session looks
 *  like. Every profile bucket: the runtime may not be the one in view. */
export function adoptPendingRuntimeTabs(runtimeId: string, storedSessionId: string): void {
  adoptClosedPages(storedSessionId, page => page.runtimeId === runtimeId)
  const ids = new Set([...$pendingRuntimeByTab.get()].filter(([, runtime]) => runtime === runtimeId).map(([id]) => id))

  if (ids.size === 0) {
    return
  }

  const adopt = (tabs: PreviewTab[]) =>
    tabs.some(tab => ids.has(tab.id) && tab.sessionId == null)
      ? tabs.map(tab => (ids.has(tab.id) && tab.sessionId == null ? { ...tab, sessionId: storedSessionId } : tab))
      : null

  let backgroundChanged = false

  for (const [key, tabs] of tabsByProfile) {
    const next = key === viewKey ? null : adopt(tabs)

    if (next) {
      tabsByProfile.set(key, next)
      backgroundChanged = true
    }
  }

  if (backgroundChanged) {
    persistTabs()
  }

  const view = adopt($previewTabs.get())

  // Owner first, then the note: the other order leaves a beat where the tab
  // is neither owned nor pending and drops out of the drawer.
  if (view) {
    $previewTabs.set(view)
  }

  $pendingRuntimeByTab.set(new Map([...$pendingRuntimeByTab.get()].filter(([id]) => !ids.has(id))))
}

/** The tab the rail actually shows. A stale or missing selection falls back to
 *  the first tab, so the strip, `⌘W`, and the pane never disagree about which
 *  tab is on screen. */
function resolveActiveTab(tabs: PreviewTab[], activeTabId: RightRailTabId | null): PreviewTab | null {
  return tabs.find(tab => tab.id === activeTabId) ?? tabs[0] ?? null
}

// A restored active id whose tab didn't survive validation would leave the rail
// pointing at nothing. Checked against every tab, not the visible ones: at
// boot no session is focused yet, and re-homing onto the focused session's
// tabs is the preview tiles' job once one is.
selectRightRailTab(resolveActiveTab($previewTabs.get(), $rightRailActiveTabId.get())?.id ?? null)

/** The target the rail is currently showing, or null when it has no tabs. */
export const $previewTarget = computed(
  [$mountedPreviewTabs, $visiblePreviewTabs, $rightRailActiveTabId],
  (mounted, visible, activeTabId) =>
    (activeTabId ? mounted.find(tab => tab.id === activeTabId)?.target : undefined) ??
    resolveActiveTab(visible, activeTabId)?.target ??
    null
)

/** Raw `source` strings of every tab the active session sees, for the composer
 *  rows that toggle a preview open and closed by the target they were handed. */
export const $previewTabSources = computed($visiblePreviewTabs, tabs => tabs.map(tab => tab.target.source))

/** Write the page a Browser is showing back onto its persisted tab. The
 *  webview is built from `target.url`, so this is for hand-off (pop-out /
 *  dock-back), not for every in-page hop — that would tear the guest down. */
export function commitBrowserTabLocation(tabId: string, url: string, title?: string) {
  const nextUrl = addressToSave(url.trim())

  if (!tabId || !nextUrl) {
    return
  }

  // The outgoing pane can unmount after the rail has switched profiles.
  const inView = $previewTabs.get().findIndex(item => item.id === tabId)
  const found = inView === -1 ? backgroundBrowserTab(tabId) : { index: inView, profile: viewKey, tabs: $previewTabs.get() }

  if (!found) {
    return
  }

  const { index, profile, tabs } = found
  const tab = tabs[index]
  const nextTitle = title?.trim()

  if (tab.target.kind !== 'url' || (tab.target.url === nextUrl && (!nextTitle || tab.target.label === nextTitle))) {
    return
  }

  const next = tabs.slice()
  next[index] = {
    ...tab,
    target: { ...tab.target, ...(nextTitle ? { label: nextTitle } : {}), url: nextUrl }
  }

  savingAddress = true

  try {
    if (profile === viewKey) {
      $previewTabs.set(next)
    } else {
      tabsByProfile.set(profile, next)
    }
  } finally {
    savingAddress = false
  }

  savePageAddress(tabId, nextUrl, nextTitle)
}

/** Pull one tab out of shared storage into this renderer's view. Two callers,
 *  two shapes (#119850):
 *
 *  - The docked mirror when a pop-out closes (`onBrowserPopoutClosed`): the
 *    tab is already in this view, so adopt the newer URL/label the sibling
 *    window committed — every bucket is fair game, because the sibling writes
 *    through its own scoped view, which is not necessarily this one.
 *  - A fresh pop-out renderer (`PreviewTilePane` in `?win=browser`): no
 *    session ever pushes a scope there, so the scoped view starts empty. Find
 *    the bucket that owns the tab and re-home the view onto it. Re-homing
 *    rather than splicing the tab into the current bucket keeps this window's
 *    later writes (address-bar navigation) in the OWNER's bucket — a splice
 *    would duplicate the tab into the primary profile's rail.
 *
 *  Reads every profile bucket plus the pre-scoping single-array shape. */
export function adoptPersistedBrowserTab(tabId: string) {
  if (!tabId) {
    return
  }

  try {
    const stored = readJson<unknown>(TABS_STORAGE_KEY)

    if (!stored) {
      return
    }

    const buckets: Array<[string, PreviewTab[]]> = Array.isArray(stored)
      ? [['default', parseTabList(stored)]]
      : Object.entries(stored as Record<string, unknown>).map(
          ([key, value]) => [normalizeProfileKey(key), parseTabList(value)] as [string, PreviewTab[]]
        )

    if ($previewTabs.get().some(tab => tab.id === tabId)) {
      const persisted = buckets.flatMap(([, tabs]) => tabs).find(tab => tab.id === tabId)

      if (persisted?.target.kind === 'url') {
        noteBrowserPage(tabId, { title: persisted.target.label, url: persisted.target.url })
        commitBrowserTabLocation(tabId, persisted.target.url, persisted.target.label)
      }

      return
    }

    for (const [key, tabs] of buckets) {
      if (tabs.some(tab => tab.id === tabId)) {
        applyPreviewScope(key || 'default')

        return
      }
    }
  } catch {
    // Storage can throw; the in-memory tab stays as it was.
  }
}

/** Pop the in-app Browser into its own OS window. Shared by the address-bar
 *  glyph and the tab context menu so they cannot drift. */
export function popOutBrowserTab(tabId: string) {
  if (tabId && canOpenBrowserWindow()) {
    movePage(tabId, () => popOutPage(tabId))
  }
}

function popOutPage(tabId: string) {
  const tab = $previewTabs.get().find(item => item.id === tabId)

  if (!tab || tab.target.kind !== 'url') {
    return
  }

  const page = $browserPages.get()[tabId]

  // Pin the exact chat/group surface that owns this Browser before the new
  // renderer opens. Comment Mode in the pop-out uses this route to hand its
  // saved batch back without guessing from whichever composer is active later.
  const anchor =
    typeof document !== 'undefined' && document.activeElement instanceof Element ? document.activeElement : null

  rememberPreviewAnnotateDestination(tabId, capturePreviewAnnotateDestination(anchor, previewCommentOwner(tab)))
  markBrowserTabPopped(tabId, true)
  commitBrowserTabLocation(tabId, page?.url || tab.target.url, page?.title)
  savePoppedTab(viewKey, tab)
  void openBrowserInNewWindow(tabId).then(ok => {
    if (!ok) {
      markBrowserTabPopped(tabId, false)
    }
  })
}

/** Tabs currently shown in a popped-out Browser window. The docked tree
 *  hides them so the page isn't in two places; closing the window docks
 *  them again. Memory-only — a relaunch with no pop-out window restores. */
export const $poppedBrowserTabIds = atom<ReadonlySet<string>>(new Set())

export function markBrowserTabPopped(tabId: string, popped: boolean) {
  const current = $poppedBrowserTabIds.get()

  if (current.has(tabId) === popped) {
    return
  }

  const next = new Set(current)

  if (popped) {
    next.add(tabId)
  } else {
    next.delete(tabId)
    clearPreviewAnnotateDestination(tabId)
  }

  $poppedBrowserTabIds.set(next)
}

/** Mounted tabs that stay in the docked tree (a popped-out Browser leaves it). */
export const $dockedVisiblePreviewTabs = computed([$mountedPreviewTabs, $poppedBrowserTabIds], (tabs, popped) =>
  popped.size === 0 ? tabs : tabs.filter(tab => !popped.has(tab.id))
)

/** Reload requests per tab id, so a kept page of another agent never sees one. */
export const $previewReloadRequests = atom<Record<string, number>>({})
export const $previewServerRestart = atom<PreviewServerRestart | null>(null)
export const $previewServerRestartStatus = computed($previewServerRestart, restart => restart?.status ?? 'idle')

/** The tab that owns `target`. Files and artifacts are keyed by IDENTITY —
 *  the same file is always the same tab, reopening it re-fronts the one it
 *  already has. A URL has no identity here: a Browser tab is a vessel you
 *  navigate, so it is picked (`browserTabId`) rather than derived.
 *
 *  A FILE tab is additionally owned by a session — the same file opened in
 *  two conversations is two tabs (#73890) — so a session-owned file tab's id
 *  carries the owner it was opened by. The id is identity only: lookups match
 *  a file by its canonical path and owner (`fileTabFor`), so an id never needs
 *  rekeying when the owner changes (draft adoption, compression rotation). */
export function previewTabId(target: PreviewTarget, sessionId?: null | string): RightRailTabId {
  if (target.kind === 'file' && sessionId) {
    return `file:${sessionId}:${target.url}`
  }

  return `${target.kind}:${target.url}`
}

/** A file's identity independent of entry point: a `file://` URL and a plain
 *  path name the same file. */
function canonicalFileKey(target: Pick<PreviewTarget, 'path' | 'url'>): string {
  return (target.path || target.url).replace(/^file:\/\//, '')
}

/** The tab already showing `target`'s file in `tabs` (a session's visible set). */
function fileTabFor(tabs: readonly PreviewTab[], target: PreviewTarget): PreviewTab | undefined {
  const key = canonicalFileKey(target)

  return tabs.find(tab => tab.target.kind === 'file' && canonicalFileKey(tab.target) === key)
}

/** `base`, suffixed until no tab holds it: a file's owner-derived id can be
 *  taken by a same-path tab whose owner later changed. */
function unusedTabId(base: RightRailTabId, tabs: readonly PreviewTab[]): RightRailTabId {
  let id = base

  for (let n = 2; tabs.some(tab => tab.id === id); n++) {
    id = `${base}#${n}` as RightRailTabId
  }

  return id
}

const isBrowserTab = (tab: PreviewTab): boolean => tab.target.kind === 'url'

/** A Browser tab's id, minted the way a terminal's is — there is no identity to
 *  derive one from. Random rather than the lowest free slot: an id is never
 *  handed out twice, so per-tab state keyed by it (`$browserPages`, the console
 *  buffer) cannot resurface under a later tab if a close ever fails to wipe it. */
export function mintBrowserTabId(): RightRailTabId {
  const unique = randomUuid()

  return `url:browser-${unique}`
}

/** The Browser a URL should open in: the one you're looking at, else the one
 *  you used last. A link from chat navigates the browser you already have
 *  rather than stacking another identical tab — new tabs are something you
 *  ask for (the strip's "+"), the way they are in a real browser. `tabs` is
 *  the opening session's visible set: another session's Browser is never
 *  taken over. */
export function browserTabFor(tabs: readonly PreviewTab[], activeTabId: RightRailTabId | null): PreviewTab | undefined {
  const active = tabs.find(tab => tab.id === activeTabId)

  return active && isBrowserTab(active) ? active : tabs.findLast(isBrowserTab)
}

function browserTabId(tabs: readonly PreviewTab[]): RightRailTabId {
  return browserTabFor(tabs, $rightRailActiveTabId.get())?.id ?? mintBrowserTabId()
}

/** HTML files open rendered unless the caller asks for a mode. A re-open keeps
 *  the mode the tab is already in, so refreshing the target never undoes a
 *  user's Source pick. */
function withRenderMode(target: PreviewTarget, existing?: PreviewTarget): PreviewTarget {
  if (target.kind !== 'file' || target.previewKind !== 'html' || target.renderMode) {
    return target
  }

  return { ...target, renderMode: existing?.renderMode ?? 'preview' }
}

/** An agent hand-over means "show the page": an HTML file opens rendered even
 *  when its tab is sitting in Source, unlike a re-open from the Files pane. */
export function renderedHtmlTarget(target: PreviewTarget): PreviewTarget {
  return target.kind === 'file' && target.previewKind === 'html' && !target.renderMode
    ? { ...target, renderMode: 'preview' }
    : target
}

/** Flip a tab between live Render and Source in place. Same tab id. */
export function setPreviewRenderMode(tabId: string, renderMode: PreviewRenderMode) {
  const current = $previewTabs.get()
  const index = current.findIndex(tab => tab.id === tabId)

  if (index === -1 || current[index]?.target.renderMode === renderMode) {
    return
  }

  $previewTabs.set(current.map((item, i) => (i === index ? { ...item, target: { ...item.target, renderMode } } : item)))
}

const TAB_INSTANCE_KEY = Symbol('previewTabInstance')
const TAB_LEGACY_ORIGIN_KEY = Symbol('previewTabLegacyOrigin')

type TrackedPreviewTab = PreviewTab & {
  [TAB_INSTANCE_KEY]?: symbol
  [TAB_LEGACY_ORIGIN_KEY]?: string
}

function legacyConnectionOriginKey(connection = $connection.get()): string {
  if (!connection) {
    return 'local'
  }

  const target =
    connection.remoteKind === 'ssh'
      ? connection.remoteIdentity || connection.remoteHost || ''
      : connection.baseUrl || ''

  return `${connection.mode || 'local'}:${connection.remoteKind || ''}:${target}`
}

function tabInstanceToken(tab: PreviewTab): symbol {
  const tracked = tab as TrackedPreviewTab
  let token = tracked[TAB_INSTANCE_KEY]

  if (!token) {
    token = Symbol('previewTab')
    tracked[TAB_INSTANCE_KEY] = token
  }

  return token
}

export interface PreviewRenameOwnerScope {
  /** Non-reusable per-open-tab identity tokens captured for an ambiguous legacy
   *  origin scope (no `connectionId`) before the rename request was sent.
   *  Survives in-place tab updates (e.g. `setPreviewRenderMode`) but is never
   *  reused after closing and reopening the same path on another connection. */
  allowedTabTokens?: ReadonlySet<symbol>
  connectionId?: string
  /** True only when the renamed connection/profile is still the window's active
   *  foreground scope. When false (the user switched away while the rename was
   *  in flight), retargeting updates the original owner's stored tabs silently
   *  and fails closed on unstamped tabs so the new foreground connection is
   *  never touched. */
  isActiveScope?: boolean
  profile?: string
  remote?: boolean
}

export interface RetargetedHtmlTab {
  id: RightRailTabId
  sessionId?: string
  target: PreviewTarget
}

let silentPreviewTabUpdate = false

/** Records the previous file path for targets created by `retargetPreviewTabsForRename`
 *  so a mounted `LocalFilePreview` can keep its active spot-editor draft and baseline
 *  intact across an in-place rename instead of discarding unsaved text. */
const renamedFromByTarget = new WeakMap<PreviewTarget, string>()

/** Tracks specific old `PreviewTarget` instances replaced by `retargetPreviewTabsForRename`
 *  so an in-flight `LocalFilePreview` save can detect that its own tab was retargeted
 *  even before React commits the re-render, without invalidating same-path saves on
 *  other connections or profiles. */
const retargetedOldTargets = new WeakSet<PreviewTarget>()

export function isPreviewTargetRetargeted(target: PreviewTarget): boolean {
  return retargetedOldTargets.has(target)
}

/** True while a background rewrite (retargeting an open file tab after an
 *  in-place rename, an agent's open or close in a chat off screen) is updating `$previewTabs` without intending
 *  to steal focus away from the active pane (e.g. the File Browser). */
export function isSilentPreviewTabUpdate(): boolean {
  return silentPreviewTabUpdate
}

/** Run a tab write, `silent` when it is not about the chat on screen. */
export function updateTabs(silent: boolean, write: () => void) {
  silentPreviewTabUpdate = silent

  try {
    write()
  } finally {
    silentPreviewTabUpdate = false
  }
}

let previewSelectionHeld = false

/** True while a close owns the rail selection: the tree fronts its own close
 *  choice, so neither the visible-list re-home nor a selection reveal may front
 *  another preview over it. */
export function isPreviewSelectionHeld(): boolean {
  return previewSelectionHeld
}

function holdPreviewSelection(hold: boolean, run: () => void) {
  previewSelectionHeld = hold

  try {
    run()
  } finally {
    previewSelectionHeld = false
  }
}

export function isRenamedPreviewTarget(target: PreviewTarget, previousPath: string): boolean {
  const from = renamedFromByTarget.get(target)

  if (!from) {
    return false
  }

  return from === previousPath || stripTrailingRenameSeparator(from) === stripTrailingRenameSeparator(previousPath)
}

function stripTrailingRenameSeparator(path: string): string {
  const cleaned = path.replace(/^file:\/\//, '')

  return isWindowsAbsolutePath(cleaned) ? cleaned.replace(/[\\/]+$/, '') : cleaned.replace(/\/+$/, '')
}

function tabMatchesRenameConnection(
  tab: PreviewTab,
  targetConnectionId: string | undefined,
  allowUnownedForeground: boolean,
  allowedTabTokens?: ReadonlySet<symbol>
): boolean {
  const ownerConnection = sessionConnectionId(tab.sessionId)
  const stamped = tab.connectionId?.trim()

  if (targetConnectionId) {
    // Authoritative owner always decides first — even when a child tab was
    // opened while a folder rename was in flight and before switching away.
    if (ownerConnection) {
      return ownerConnection === targetConnectionId
    }

    if (stamped) {
      return stamped === targetConnectionId
    }

    // Switched-away rename: fail closed on unstamped tabs so a background
    // gateway's completion never retargets the new foreground connection's tabs.
    if (!allowUnownedForeground) {
      return false
    }

    // Unresolved background session or pending background runtime tab: fail closed so
    // a foreground gateway's rename never retargets another gateway's unowned tab.
    if (tab.sessionId && currentSessionId(tab.sessionId) !== currentSessionId($focusedStoredSessionId.get())) {
      return false
    }

    const pendingRuntime = $pendingRuntimeByTab.get().get(tab.id)

    if (pendingRuntime && pendingRuntime !== $activeSessionId.get()) {
      return false
    }

    return true
  }

  const tracked = tab as TrackedPreviewTab

  if (allowUnownedForeground) {
    const tabLegacyOrigin = tracked[TAB_LEGACY_ORIGIN_KEY]

    return tabLegacyOrigin === undefined || tabLegacyOrigin === legacyConnectionOriginKey()
  }

  // Switched-away legacy connection (no connectionId): match only the captured
  // open-tab instance tokens (survives render-mode flips, never reused after close+reopen).
  const token = tracked[TAB_INSTANCE_KEY]

  return Boolean(token && allowedTabTokens?.has(token)) && !ownerConnection && !stamped
}

/** Snapshot non-reusable open-tab instance tokens currently matching `oldPath`
 *  (or its descendants) for an un-identified legacy origin scope before issuing
 *  an async rename request. */
export function findPreviewTabTokensForRename(
  oldPath: string,
  ownerScope?: Pick<PreviewRenameOwnerScope, 'connectionId' | 'profile'>
): ReadonlySet<symbol> {
  const tokens = new Set<symbol>()
  const oldNorm = stripTrailingRenameSeparator(oldPath)

  if (!oldNorm) {
    return tokens
  }

  const targetProfileKey = ownerScope?.profile ? normalizeProfileKey(ownerScope.profile) || 'default' : viewKey
  const isViewBucket = targetProfileKey === viewKey
  const targetConnectionId = ownerScope?.connectionId?.trim() || undefined
  const originLegacyKey = targetConnectionId ? undefined : legacyConnectionOriginKey()
  const tabs = isViewBucket ? $previewTabs.get() : (tabsByProfile.get(targetProfileKey) ?? [])

  for (const tab of tabs) {
    if (tab.target.kind !== 'file') {
      continue
    }

    const tracked = tab as TrackedPreviewTab

    if (!targetConnectionId) {
      if (sessionConnectionId(tab.sessionId) || tab.connectionId?.trim()) {
        continue
      }

      if (tracked[TAB_LEGACY_ORIGIN_KEY] !== undefined && tracked[TAB_LEGACY_ORIGIN_KEY] !== originLegacyKey) {
        continue
      }
    }

    if (!tabMatchesRenameConnection(tab, targetConnectionId, isViewBucket)) {
      continue
    }

    const key = canonicalFileKey(tab.target)

    if (key === oldNorm || isRenamedDescendantPath(key, oldNorm)) {
      if (originLegacyKey !== undefined && tracked[TAB_LEGACY_ORIGIN_KEY] === undefined) {
        tracked[TAB_LEGACY_ORIGIN_KEY] = originLegacyKey
      }

      tokens.add(tabInstanceToken(tab))
    }
  }

  return tokens
}

/** Apply asynchronously prepared metadata (such as a remote HTML `dataUrl` fetched
 *  after renaming `.txt` to `.html`) onto a still-matching, non-dirty preview tab
 *  without stealing focus from the active pane. */
export function applyPreparedPreviewTarget(
  tabId: RightRailTabId,
  expectedUrl: string,
  prepared: Pick<PreviewTarget, 'dataUrl' | 'renderMode' | 'transient'>
): void {
  if ($dirtyPreviewUrls.get()[tabId]) {
    return
  }

  const current = $previewTabs.get()
  const index = current.findIndex(tab => tab.id === tabId && tab.target.url === expectedUrl)

  if (index < 0) {
    return
  }

  silentPreviewTabUpdate = true

  try {
    $previewTabs.set(
      current.map((tab, i) =>
        i === index
          ? {
              ...tab,
              target: {
                ...tab.target,
                dataUrl: prepared.dataUrl,
                renderMode: prepared.renderMode,
                transient: prepared.transient
              }
            }
          : tab
      )
    )
  } finally {
    silentPreviewTabUpdate = false
  }
}

function resolveOpenPreviewConnectionId(
  owner: null | string,
  focusedOwner: null | string,
  runtimeId: null | string,
  activeRuntimeId: null | string,
  existingConnectionId: string | undefined,
  explicitConnectionId: null | string | undefined
): string | undefined {
  const explicit = explicitConnectionId?.trim()

  if (explicit) {
    return explicit
  }

  const ownerConnectionId = sessionConnectionId(owner)

  if (ownerConnectionId) {
    return ownerConnectionId
  }

  const isForeground = owner !== null ? owner === focusedOwner : !runtimeId || runtimeId === activeRuntimeId

  if (isForeground) {
    return existingConnectionId ?? ((owner === null && chatMachine(null)) || $connection.get()?.connectionId?.trim() || undefined)
  }

  return existingConnectionId
}

function retargetSinglePreviewTab(
  tab: PreviewTab,
  oldNorm: string,
  newNorm: string,
  dirtyTabs: Record<string, boolean>,
  remote: boolean
): { nextTab: PreviewTab; pendingHtml?: RetargetedHtmlTab } | null {
  const key = canonicalFileKey(tab.target)
  const exact = key === oldNorm
  const descendant = !exact && isRenamedDescendantPath(key, oldNorm)

  if (!exact && !descendant) {
    return null
  }

  const nextPath = exact ? newNorm : `${newNorm}${key.slice(oldNorm.length)}`
  const nextUrl = /^file:\/\//i.test(tab.target.url) ? pathToFileUrl(nextPath) : nextPath
  const nextSource =
    tab.target.source === tab.target.url
      ? nextUrl
      : tab.target.source === oldNorm || isRenamedDescendantPath(tab.target.source, oldNorm)
        ? nextPath
        : tab.target.source
  const extChanged = exact && fileExtension(key) !== fileExtension(nextPath)
  const reclassified = extChanged ? classifyLocalPreviewFile(nextPath) : null
  const keepSourceWhileEditing = Boolean(dirtyTabs[tab.id])
  const deferRemoteHtml = Boolean(remote && reclassified?.previewKind === 'html')

  const nextTarget: PreviewTarget = {
    ...tab.target,
    ...(reclassified
      ? {
          dataUrl: undefined,
          language: reclassified.language,
          mimeType: undefined,
          previewKind: reclassified.previewKind,
          renderMode: keepSourceWhileEditing || deferRemoteHtml ? ('source' as const) : undefined,
          transient: deferRemoteHtml ? true : undefined
        }
      : {}),
    label: exact ? fileBasename(nextPath) : tab.target.label,
    missing: undefined,
    path: nextPath,
    source: nextSource,
    url: nextUrl
  }

  renamedFromByTarget.set(nextTarget, tab.target.path || key)
  retargetedOldTargets.add(tab.target)

  return {
    nextTab: { ...tab, target: nextTarget },
    pendingHtml: deferRemoteHtml && !keepSourceWhileEditing ? { id: tab.id, sessionId: tab.sessionId, target: nextTarget } : undefined
  }
}

/** Retarget open file preview tabs after an in-place file or folder rename so
 *  tab titles, reloads, and subsequent spot-editor saves follow the new path
 *  without duplicating or tombstoning the tab. Returns any non-dirty tabs newly
 *  reclassified as HTML so remote/browser mode can prepare their sanitized dataUrl. */
export function retargetPreviewTabsForRename(
  oldPath: string,
  newPath: string,
  ownerScope?: PreviewRenameOwnerScope
): RetargetedHtmlTab[] {
  const oldNorm = stripTrailingRenameSeparator(oldPath)
  const newNorm = stripTrailingRenameSeparator(newPath)

  if (!oldNorm || !newNorm || oldNorm === newNorm) {
    return []
  }

  const targetProfileKey = ownerScope?.profile ? normalizeProfileKey(ownerScope.profile) || 'default' : viewKey
  const isViewBucket = targetProfileKey === viewKey
  const isActiveScope = ownerScope?.isActiveScope ?? isViewBucket
  const allowUnownedForeground = isViewBucket && isActiveScope
  const targetConnectionId = ownerScope?.connectionId?.trim() || undefined
  const dirtyTabs = isViewBucket ? $dirtyPreviewUrls.get() : {}
  const remote = Boolean(ownerScope?.remote)
  const current = isViewBucket ? $previewTabs.get() : (tabsByProfile.get(targetProfileKey) ?? [])
  const pendingHtml: RetargetedHtmlTab[] = []
  let changed = false

  const next = current.map(tab => {
    if (
      tab.target.kind !== 'file' ||
      !tabMatchesRenameConnection(tab, targetConnectionId, allowUnownedForeground, ownerScope?.allowedTabTokens)
    ) {
      return tab
    }

    const retargeted = retargetSinglePreviewTab(tab, oldNorm, newNorm, dirtyTabs, remote)

    if (!retargeted) {
      return tab
    }

    changed = true

    if (allowUnownedForeground && retargeted.pendingHtml) {
      pendingHtml.push(retargeted.pendingHtml)
    }

    return retargeted.nextTab
  })

  if (changed) {
    if (isViewBucket) {
      silentPreviewTabUpdate = true

      try {
        $previewTabs.set(next)
      } finally {
        silentPreviewTabUpdate = false
      }
    } else {
      tabsByProfile.set(targetProfileKey, next)
      persistTabs()
    }
  }

  return pendingHtml
}

function trackedPreviewTabMeta(
  existing: PreviewTab | undefined,
  tabConnectionId: string | undefined
): Pick<TrackedPreviewTab, typeof TAB_INSTANCE_KEY | typeof TAB_LEGACY_ORIGIN_KEY> {
  const legacyOrigin = tabConnectionId ? undefined : legacyConnectionOriginKey()
  const existingLegacyOrigin = existing ? (existing as TrackedPreviewTab)[TAB_LEGACY_ORIGIN_KEY] : undefined
  const sameOrigin = Boolean(
    existing && (tabConnectionId || (existingLegacyOrigin !== undefined && existingLegacyOrigin === legacyOrigin))
  )

  return {
    [TAB_INSTANCE_KEY]: sameOrigin && existing ? tabInstanceToken(existing) : Symbol('previewTab'),
    ...(legacyOrigin !== undefined ? { [TAB_LEGACY_ORIGIN_KEY]: legacyOrigin } : {})
  }
}

/** Open (or re-front) the tab for `target`. Re-opening an existing tab refreshes
 *  its target so a stale label/path can't outlive the thing it points at. The
 *  only way anything reaches a preview.
 *
 *  The tab belongs to `owner` — the stored id of the session that asked for
 *  it, the focused one unless the caller knows better (an agent turn in a
 *  side tile). Reuse is decided among the tabs `owner` can see (its own plus
 *  the pinned ones), so one session's open never takes over another
 *  session's tab; a reused tab keeps its owner and pin. Opening for a session
 *  that is not focused does not touch the focused drawer's selection — the
 *  tab is fronted when that session's drawer shows.
 *
 *  An address of one of the account's hosted artifacts opens in its own view (`hosted`), whoever
 *  asked: it is never a page of the Browser. */
export function openPreview(
  asked: PreviewTarget,
  requestedOwner: null | string = $focusedStoredSessionId.get(),
  /** The runtime asking: an ownerless tab is handed to it once its stored id
   *  binds. An agent event passes its own session id; anything else is the
   *  user's own gesture, on the primary's runtime. */
  agentRuntimeId?: null | string,
  /** The asking agent's profile, when it is not the chat on screen: only that
   *  profile's pins may be reused. Omitted = the viewed profile. */
  profile?: null | string,
  /** Explicit gateway connection owning `runtimeId` (e.g. a pooled background tile
   *  whose stored session id has not bound yet). */
  ownerConnectionId?: null | string,
  /** Pin the tab, so a file of another chat shows in the one on screen. */
  pin = false
) {
  const target = hostedArtifactTarget(asked) ?? asked
  // Stamp the tip, not an alias: the alias map is memory-only, so a tab
  // stamped with a rotated-away id would be orphaned by the next relaunch.
  const owner = currentSessionId(requestedOwner)
  const runtimeId = agentRuntimeId === undefined ? $activeSessionId.get() : agentRuntimeId
  const { offscreen, ownOnly } = agentReach(owner, agentRuntimeId)
  const current = $previewTabs.get()
  const focusedOwner = currentSessionId($focusedStoredSessionId.get())

  // Reuse never crosses runtimes: with no stored id yet, the runtime decides
  // which ownerless tabs are this opener's (its own pending ones, or the
  // draft's when it is the draft on screen).
  const who = ownerIdentity({ connectionId: ownerConnectionId, ownOnly, profile, runtimeId: owner === null ? runtimeId : null, sessionId: owner })
  const visible = bucketTabsFor(current, who, viewKey, viewKey)

  const existing =
    target.kind === 'url'
      ? agentPageOr(turnAgent(agentRuntimeId, who), visible, () => browserTabFor(visible, offscreen ? offscreenFrontTabId(owner) : $rightRailActiveTabId.get()))
      : target.kind === 'file'
        ? fileTabFor(tabsOnSameMachine(visible, owner ?? agentRuntimeId), target)
        : current.find(tab => tab.id === previewTabId(target))

  const id =
    existing?.id ?? (target.kind === 'url' ? mintBrowserTabId() : unusedTabId(previewTabId(target, owner), current))

  const tabConnectionId = resolveOpenPreviewConnectionId(
    owner,
    focusedOwner,
    runtimeId,
    $activeSessionId.get(),
    existing?.connectionId,
    ownerConnectionId
  )
  const tab: TrackedPreviewTab = {
    ...(tabConnectionId ? { connectionId: tabConnectionId } : {}),
    ...trackedPreviewTabMeta(existing, tabConnectionId),
    id,
    pinned: pin || Boolean(existing?.pinned),
    ...(who.room && { room: who.room }),
    // Showing a tab again, with the page it has, opens nothing new.
    openedInRoom: roomOfOpen(agentRuntimeId == null && existing?.target !== target, existing),
    // An artifact is one tab per artifact; opening it from another session
    // re-owns it, or the session that just asked for it would not see it.
    sessionId: (existing?.pinned ? existing.sessionId : owner) ?? undefined,
    target: withRenderMode(target, existing?.target)
  }

  keepAgentTab(turnAgent(agentRuntimeId, who), tab)
  forgetReplacedPage(existing, target.url)

  // An explicit open in the wide redesign is an intent to SEE the page in the
  // side panel: restore that column BEFORE the mirror docks the new pane, so
  // dismissed side panes are back in place to receive it. Background owners
  // (a tile's tab, a hidden session) never open someone else's side.
  if (!offscreen && (tab.pinned || owner === focusedOwner)) {
    $previewOpening.set({ browser: target.kind === 'url', tabId: id })

    if ($portalShell.get() && !$narrowViewport.get()) {
      setTreeSideCollapsed(fileBrowserSide(), false)
    }
  }

  // One open for opener tracking: the tab write re-shows the rail's current
  // selection before `id` is selected (a stale one while a non-preview tab is in
  // front), and that pass must not become the new tab's opener.
  holdTabOpeners(() => {
    updateTabs(offscreen, () => {
      $previewTabs.set(existing ? current.map(item => (item === existing ? tab : item)) : [...current, tab])
      setPendingRuntime(id, tab.sessionId == null && !tab.pinned ? runtimeId : null)
    })

    if (offscreen || !$visiblePreviewTabs.get().some(item => item.id === id)) {
      rememberActiveTab(owner, id)
      $offscreenPreviewOpen.set({ id })

      return
    }

    noteExplicitPreviewOpen(id)
    selectRightRailTab(id)
    $previewReveal.set({ id, seq: ($previewReveal.get()?.seq ?? 0) + 1 })
  }, () => $layoutTree.get())
}

/** The same for an agent, which slides no narrow sheet over the message box. */
export const openAgentPreview: typeof openPreview = (...open) => withoutPaneOverlays(() => openPreview(...open))

/** Signaled by an `openPreview` for a chat that is not on screen, so
 *  `preview-tile.tsx` can start the page without showing it: the agent's next
 *  call acts on a live page, not on one waiting for the user to come back. */
export const $offscreenPreviewOpen = atom<null | { id: string }>(null)

/** Signaled by every explicit `openPreview` so `preview-tile.tsx` can surface
 *  a narrow overlay sheet even when the tab was already selected. */
export const $previewReveal = atom<null | { id: string; seq: number }>(null)

const blankPage = (): PreviewTarget => ({ kind: 'url', label: 'Browser', source: 'about:blank', url: 'about:blank' })

/** Tombstone the tabs for a confirmed-missing file: keep them open this
 *  session (the pane shows "file no longer exists"), but flag the target so
 *  the next restore drops them instead of re-probing the dead path on every
 *  boot. Takes a tab id or the file's url/path; a file that is gone is gone
 *  for every session showing it. */
export function markPreviewTabMissing(tabIdOrUrl: string) {
  const current = $previewTabs.get()
  const key = canonicalFileKey({ url: tabIdOrUrl.replace(/^file:(?!\/\/)/, '') })

  const hit = (tab: PreviewTab) =>
    tab.target.kind === 'file' &&
    !tab.target.missing &&
    (tab.id === tabIdOrUrl || tab.target.url === tabIdOrUrl || canonicalFileKey(tab.target) === key)

  if (!current.some(hit)) {
    return
  }

  $previewTabs.set(current.map(tab => (hit(tab) ? { ...tab, target: { ...tab.target, missing: true } } : tab)))
}

/** Show the Browser — the surface, not a page. Keeps whatever it was last
 *  showing so the hotkey re-fronts your page instead of wiping it; with no
 *  browser open it lands on `about:blank`, where the pane's empty state
 *  invites an address. */
export function openBrowserTab() {
  const current = browserTabFor($visiblePreviewTabs.get(), $rightRailActiveTabId.get())

  recordFeatureUse('browser_pane')
  // A pending runtime's Browser reopens as the draft's own, never a duplicate.
  openPreview(current?.target ?? blankPage(), current && current.sessionId == null && $pendingRuntimeByTab.get().has(current.id) ? null : undefined)
}

/** ⌘⇧L is a TOGGLE: show the Browser when it's away, fold it away when it's
 *  the thing on screen. "Away" includes dismissed (Close/⌘W), hidden, or
 *  parked behind a sibling tab — each re-opens through openBrowserTab's reveal
 *  path with the page it was last showing. "On screen" means the mirrored
 *  preview-tile pane the layout tree keeps is actually visible, i.e. not
 *  dismissed/hidden/minimized AND holding its zone's active slot. */
export function toggleBrowserTab() {
  const id = browserTabFor($visiblePreviewTabs.get(), $rightRailActiveTabId.get())?.id ?? mintBrowserTabId()

  const paneId = `${PREVIEW_TILE_PREFIX}:${id}`
  const inSheet = $portalShell.get() && $narrowViewport.get()

  if (inSheet ? $shownOverlayPane.get() === paneId : isPaneVisible(paneId)) {
    // Below wide only the sheet goes: the page keeps its place in the layout.
    if (inSheet) {
      togglePaneReveal(paneId, 'close')
    } else {
      dismissTreePane(paneId)
    }

    return
  }

  openBrowserTab()
}

/** Another Browser, always — the strip's "+". */
export function newBrowserTab() {
  const id = mintBrowserTabId()
  const sessionId = currentSessionId($focusedStoredSessionId.get()) ?? undefined
  const connectionId = chatMachine(sessionId) || $connection.get()?.connectionId?.trim()

  recordFeatureUse('browser_pane')
  $previewOpening.set({ browser: true, tabId: id })
  $previewTabs.set([
    ...$previewTabs.get(),
    { ...(connectionId ? { connectionId } : {}), id, openedInRoom: roomInFront(), pinned: false, sessionId, target: blankPage() }
  ])
  noteExplicitPreviewOpen(id)
  selectRightRailTab(id)
}

/** A link's "Open in in-app browser": a NEW Browser tab, like a browser's
 *  "Open link in new tab". A plain click and every agent open still navigate
 *  the Browser you are looking at (`browserTabFor`) so tool calls never stack
 *  tabs, but picking the menu row is asking for another one: it used to
 *  replace the page already open. The fresh tab is the active Browser, so the
 *  open lands in it. */
export function openUrlInNewBrowserTab(url: string, label: string, target?: PreviewTarget) {
  newBrowserTab()
  openPreview({ kind: 'url', source: url, ...target, label, url })
}

/** Pin or unpin a preview tab. Pinned tabs render in EVERY session — the
 *  explicit cross-session workspace; unpinning returns it to its session
 *  (adopting the current one when the tab never had an owner). */
export function setPreviewTabPinned(tabId: string, pinned: boolean): void {
  const currentSession = currentSessionId($focusedStoredSessionId.get()) ?? undefined

  $previewTabs.set(
    $previewTabs
      .get()
      .map(tab =>
        tab.id === tabId ? { ...tab, pinned, sessionId: tab.sessionId ?? (pinned ? undefined : currentSession) } : tab
      )
  )
}

/** Drop the tabs a deleted session opened. Pinned tabs survive — they belong
 *  to the workspace, not the session that opened them. Every profile bucket,
 *  not just the view: a session can be deleted while another profile's chat
 *  is on screen, and its tabs live in its own profile's bucket. */
export function prunePreviewTabsForSession(sessionId: string): void {
  const doomed = currentSessionId(sessionId)
  const keep = (tab: PreviewTab) => tab.pinned || currentSessionId(tab.sessionId) !== doomed
  let backgroundChanged = false

  for (const [key, tabs] of tabsByProfile) {
    if (key !== viewKey && !tabs.every(keep)) {
      tabsByProfile.set(key, tabs.filter(keep))
      backgroundChanged = true
    }
  }

  if (backgroundChanged) {
    persistTabs()
    forgetGonePendingTabs()
  }

  $previewTabs.set($previewTabs.get().filter(keep))
  forgetOrphanedDrafts()
}

/** A draft whose tab is gone from every profile has nothing to come back to;
 *  drop it so reopening that file later starts from disk. */
function forgetOrphanedDrafts() {
  prunePreviewDrafts(new Set([...tabsByProfile.values()].flatMap(tabs => tabs.map(tab => tab.id))))
}

export function closeRightRailTab(tabId: string) {
  closeRightRailTabs(new Set([tabId]))
}

/** Close a tab that holds an unsaved spot-editor draft, throwing the draft
 *  away — the discard confirmation's answer. */
export function discardDraftAndCloseTab(tabId: string) {
  closeRightRailTabs(new Set([tabId]), { discardDrafts: true })
}

/** Take a Browser tab out of a profile that has left the view since its close was asked for. */
function closeBackgroundTab(tabId: string) {
  const found = backgroundBrowserTab(tabId)

  if (found) {
    forgetBrowserPage(tabId)
    tabsByProfile.set(found.profile, found.tabs.filter(tab => tab.id !== tabId))
    // A new list: the page kept for that profile ends when it is read again.
    updateTabs(true, () => $previewTabs.set([...$previewTabs.get()]))
  }
}

/** Puts a closed page back exactly as it was, in its own agent's list, on screen or not. False when it is open. */
export function restorePreviewTab(profile: string, tab: PreviewTab, index: number): boolean {
  if (previewTabInAnyProfile(tab.id)) {
    return false
  }

  if (profile === viewKey) {
    $previewTabs.set($previewTabs.get().toSpliced(index, 0, tab))
  } else {
    tabsByProfile.set(profile, (tabsByProfile.get(profile) ?? []).toSpliced(index, 0, tab))
    persistTabs()
  }

  return true
}

/** Close the `requested` tabs in one write, then re-home the selection once. A
 *  tab with an unsaved spot-editor draft never closes silently, whoever asks
 *  (the tab ✕, ⌘W, Close others/all, an agent's close_preview): it stays open
 *  and joins the discard confirmation queue. */
function closeRightRailTabs(requested: ReadonlySet<string>, { byAgent = isAgentClosing(), discardDrafts = false } = {}) {
  const current = $previewTabs.get()
  // A page answers later: by then another chat or profile may be in front.
  const silent = silentPreviewTabUpdate
  const finish = (tabId: string) => updateTabs(silent, () => closeRightRailTabs(new Set([tabId]), { byAgent }))
  const tabIds = discardDrafts ? requested : holdPagesToAsk(holdDraftedTabs(requested), finish)
  tabIds.forEach(closeBackgroundTab)

  if (!current.some(tab => tabIds.has(tab.id))) {
    return
  }

  if (!byAgent) {
    rememberClosedPages(viewKey, current, tabIds)
  }

  const next = current.filter(tab => !tabIds.has(tab.id))
  // The neighbour comes from the focused drawer: a hidden session's tab
  // must not become the selection.
  const activeId = $rightRailActiveTabId.get()
  const visible = $visiblePreviewTabs.get()
  const visibleIndex = visible.findIndex(tab => tab.id === activeId)
  const remaining = visible.filter(tab => !tabIds.has(tab.id))

  const closedPane = activeId ? `${PREVIEW_TILE_PREFIX}:${activeId}` : null
  const tree = $layoutTree.get()
  const zoneId = closedPane && tree ? findGroupOfPane(tree, closedPane)?.id : undefined

  for (const tabId of tabIds) {
    forgetBrowserPage(tabId)
    setPreviewDraft(tabId, null)
  }

  const closesActive = Boolean(activeId && tabIds.has(activeId))

  holdPreviewSelection(closesActive, () => $previewTabs.set(next))

  if (closesActive) {
    // The mirror has dropped the pane by now and the tree fronted its own close
    // choice in that zone (the tab it was opened from, else its neighbour); the
    // hold kept the visible-list re-home from revealing another tab over it.
    // One rule: select that tab when it is a visible preview; else the slot
    // neighbour, which a non-preview tab the tree fronted (tool, Overview)
    // keeps behind it instead of being revealed.
    const after = $layoutTree.get()
    const fronted = zoneId && after ? findGroup(after, zoneId)?.active : undefined
    const treeChoice = remaining.find(tab => `${PREVIEW_TILE_PREFIX}:${tab.id}` === fronted)?.id
    const nextId = treeChoice ?? remaining[Math.min(Math.max(visibleIndex, 0), remaining.length - 1)]?.id ?? null
    const keepsFront = Boolean(fronted && !fronted.startsWith(`${PREVIEW_TILE_PREFIX}:`))

    if (nextId) {
      noteExplicitPreviewOpen(nextId)
    } else {
      clearExplicitPreviewOpen()
    }

    holdPreviewSelection(keepsFront, () => selectRightRailTab(nextId))
  }

  if (next.length === 0) {
    selectRightRailTab(null)
  }
}

/** Close the tab showing `source` in the CURRENT session, if one is open.
 *  Returns whether it closed. */
export function closePreviewForSource(source: string): boolean {
  return closePreviewMatching(source)
}

/** Close the first docked Browser tab whose current page URL matches.
 *  Browsers keep navigation state outside their persisted target so matching
 *  only target.url misses redirects and in-page navigation. */
export function closeBrowserPreviewMatchingLiveUrl(...candidates: string[]): boolean {
  return closeBrowserMatchingLiveUrlIn($visiblePreviewTabs.get(), candidates)
}

function closeBrowserMatchingLiveUrlIn(tabs: readonly PreviewTab[], candidates: string[]): boolean {
  const queries = new Set(
    candidates
      .map(value => {
        try {
          const url = new URL(value.trim())

          return url.protocol === 'http:' || url.protocol === 'https:' ? url.href : ''
        } catch {
          return ''
        }
      })
      .filter(Boolean)
  )

  if (queries.size === 0) {
    return false
  }

  const pages = $browserPages.get()
  const popped = $poppedBrowserTabIds.get()
  const activeId = $rightRailActiveTabId.get()
  const ordered = [...tabs.filter(tab => tab.id === activeId), ...tabs.filter(tab => tab.id !== activeId)]

  const tab = ordered.find(item => {
    if (item.target.kind !== 'url' || popped.has(item.id)) {
      return false
    }

    const liveUrl = pages[item.id]?.url

    if (!liveUrl) {
      return false
    }

    try {
      return queries.has(new URL(liveUrl).href)
    } catch {
      return false
    }
  })

  if (!tab) {
    return false
  }

  closeRightRailTab(tab.id)

  return true
}

function closePreviewMatchingTabs(tabs: readonly PreviewTab[], candidates: string[]): boolean {
  const queries = [...new Set(candidates.map(value => value.trim()).filter(Boolean))]

  if (queries.length === 0) {
    return false
  }

  const tab = tabs.find(item => {
    const fields = [item.target.source, item.target.url, item.target.label]

    return queries.some(query => fields.includes(query))
  })

  if (!tab) {
    return false
  }

  closeRightRailTab(tab.id)

  return true
}

/** Close the first tab whose source, url, or label matches any candidate.
 *  Empty candidates are a no-op so a missed match cannot wipe the rail —
 *  closing the whole pane is `closeRightRail`. */
export function closePreviewMatching(...candidates: string[]): boolean {
  return closePreviewMatchingTabs($visiblePreviewTabs.get(), candidates)
}

/** Agent-driven close is scoped to the docked rail; an independent Browser
 *  window owns popped tabs and must not lose its backing state here. */
export function closeDockedPreviewMatching(...candidates: string[]): boolean {
  return closePreviewMatchingTabs(dockedTabs($visiblePreviewTabs.get()), candidates)
}

function dockedTabs(tabs: readonly PreviewTab[]): PreviewTab[] {
  const popped = $poppedBrowserTabIds.get()

  return tabs.filter(tab => !popped.has(tab.id))
}

/** An agent's `close_preview` for the session that ran it (`owner`). With
 *  candidates it closes the first matching tab that session can see (live
 *  Browser page first, then source/url/label); without, it closes every tab
 *  that session owns. Never another session's tabs (another runtime's pending
 *  ones included), never another profile's pin, never a pin the agent did not
 *  name. */
export function closeAgentPreview(owner: PreviewOwner, candidates: string[]): Promise<boolean> {
  const who = ownerIdentity(owner)
  const { offscreen, ownOnly } = agentReach(who.sessionId, who.runtimeId)
  const visible = bucketTabsFor($previewTabs.get(), { ...who, ownOnly }, viewKey, viewKey)

  return closingForAgent(() =>
    updateTabs(offscreen, () => {
      if (candidates.length === 0) {
        closeRightRailTabs(new Set(visible.filter(tab => !tab.pinned).map(tab => tab.id)))
      } else if (!closeBrowserMatchingLiveUrlIn(visible, candidates)) {
        closePreviewMatchingTabs(dockedTabs(visible), candidates)
      }
    })
  )
}

/** Artifact tabs can't outlive the registry they read from, so clearing it
 *  closes them. File and URL tabs re-read from their source and are left alone. */
export function closeArtifactPreviewTabs() {
  for (const tab of $previewTabs.get()) {
    if (tab.target.kind === 'artifact') {
      closeRightRailTab(tab.id)
    }
  }
}

/** Close every tab so the rail's panes leave the tree. */
export function closeRightRail() {
  clearExplicitPreviewOpen()
  $previewTabs.set([])
  selectRightRailTab(null)
}

/** Reload the web pages of `profile`, whose agent just changed a file. */
export function requestPreviewReload(profile: string) {
  const requests = $previewReloadRequests.get()
  const pages = (tabsByProfile.get(profile) ?? []).filter(tab => tab.target.kind === 'url')
  $previewReloadRequests.set({ ...requests, ...Object.fromEntries(pages.map(({ id }) => [id, (requests[id] ?? 0) + 1])) })
}

export function beginPreviewServerRestart(taskId: string, url: string) {
  $previewServerRestart.set({ status: 'running', taskId, url })
}

export function completePreviewServerRestart(taskId: string, text: string) {
  const current = $previewServerRestart.get()

  if (current?.taskId !== taskId) {
    return
  }

  $previewServerRestart.set({
    ...current,
    message: text,
    status: normalize(text).startsWith('error:') ? 'error' : 'complete'
  })
}

export function progressPreviewServerRestart(taskId: string, text: string) {
  const current = $previewServerRestart.get()

  if (current?.taskId !== taskId || current.status !== 'running') {
    return
  }

  $previewServerRestart.set({
    ...current,
    message: text
  })
}

export function failPreviewServerRestart(taskId: string, message: string) {
  const current = $previewServerRestart.get()

  if (current?.taskId !== taskId || current.status !== 'running') {
    return
  }

  $previewServerRestart.set({
    ...current,
    message,
    status: 'error'
  })
}
