import { atom, computed, type ReadableAtom, type WritableAtom } from 'nanostores'

import { createLayoutPersistence, type LayoutScope } from '@/lib/layout-persistence'
import { type Codec, Codecs, persistentAtom } from '@/lib/persisted'
import { recordIaAction } from '@/store/ia-metrics'
import type { SidebarRowMeta } from '@/store/layout'
import { $shellChoice, rendersPortalShell } from '@/store/shell-variant'
import type { ToolViewMode } from '@/store/tool-view'
import { isBrowserWindow, isHudWindow, isSecondaryWindow } from '@/store/windows'

// Interface mode: does this window show the machinery, or just the
// conversation? Two answers. ADVANCED is the app as it has always been — every
// preference the user set, honoured. SIMPLE is chat-first: the standing
// developer instrumentation (statusbar, profile rail, terminal / files / review
// panes, technical tool payloads, the artifacts / scheduled-jobs rows) rests
// out of the way. Mode changes what is SHOWN, never what Hermes can do: every
// route still answers ⌘K, every pane still answers its keybind and the agent's
// `focus_pane`.
//
// A mode is a RESOLVER INPUT, not a preset that writes preferences. Three
// layers, one precedence, one place:
//
//   effective(surface) = sessionReveal ?? policy[mode] ?? userPreference
//
// `policy.advanced` is empty, so Advanced falls through to the user's own
// atoms by construction. Simple SHADOWS a display preference rather than
// overwriting it; modeLayout separately owns the arrangement's storage scope.
// A toggle pressed while a surface is shadowed (⌃` in Simple) lands in the session
// layer — the terminal appears now, and the next launch is Simple's resting
// state again — so a mode is a default, not a lock, and no session reveal can
// pollute a preference the user set in the other mode.
//
// Consumers never learn the word "mode". A preference store wraps its own atom
// in `modeBound` and exports the EFFECTIVE atom under the name everything
// already reads; list surfaces (titlebar tools, sidebar nav rows) tag items
// with a `tier` and run one `shownInMode` filter at the site they already
// filter. Both keep the policy table below the single owner of the answer.

export type InterfaceMode = 'advanced' | 'simple'

/** Picker order — the quiet option first. */
export const INTERFACE_MODES: readonly InterfaceMode[] = ['simple', 'advanced']

export const DEFAULT_INTERFACE_MODE: InterfaceMode = 'advanced'

const INTERFACE_MODE_STORAGE_KEY = 'hermes.desktop.interfaceMode.v1'

// Advanced is the ABSENCE of a mode: encoded as "no key" so a user who never
// touched the picker never gains a record, and clearing the key means Advanced.
const modeCodec: Codec<InterfaceMode> = {
  decode: raw => (raw === 'simple' ? 'simple' : DEFAULT_INTERFACE_MODE),
  encode: mode => (mode === DEFAULT_INTERFACE_MODE ? null : mode)
}

/** The stored choice. Only {@link setInterfaceMode} writes it. */
const $interfaceModePreference = persistentAtom<InterfaceMode>(
  INTERFACE_MODE_STORAGE_KEY,
  DEFAULT_INTERFACE_MODE,
  modeCodec
)

/** A transient override, in this window's memory only: the developer-view offer previews Advanced
 *  through it (store/developer-view-offer.ts). Never stored, so closing the window mid-preview, or
 *  another window of the machine, never sees it. */
const $interfaceModePreview = atom<InterfaceMode | null>(null)

/** The mode this window shows: the preview while there is one, else the stored choice. The one source
 *  every reader resolves through, so nothing reads the raw preference by mistake. */
export const $interfaceMode: ReadableAtom<InterfaceMode> = computed(
  [$interfaceModePreference, $interfaceModePreview],
  (preference, preview) => preview ?? preference
)

/** Show `mode` without storing it, or end the preview (null). */
export function previewInterfaceMode(mode: InterfaceMode | null) {
  $interfaceModePreview.set(mode)
}

const layoutScope = (): LayoutScope => ({
  mode: $interfaceMode.get(),
  shell: rendersPortalShell($shellChoice.get()) ? 'portal' : 'classic'
})

/** The arrangement is scoped by mode × shell, so neither the picker nor the redesign switch
 *  can rewrite the other scope's layout. */
export const modeLayout = createLayoutPersistence(
  layoutScope(),
  !isSecondaryWindow() && !isBrowserWindow() && !isHudWindow()
)

/** Store the choice; a preview in progress gives way to it. */
export function setInterfaceMode(mode: InterfaceMode) {
  const publish = () => {
    $interfaceModePreview.set(null)
    $interfaceModePreference.set(mode)
  }

  // Previewing `mode` already moved the layout to its scope, where a change is a no-op that would
  // never publish: store the choice directly.
  if (modeLayout.scope.mode === mode) {
    publish()

    return
  }

  modeLayout.change({ ...modeLayout.scope, mode }, publish)
}

// Both inputs are machine-wide preferences that also change from another window (a storage
// event sets the atom directly), and the mode also follows a preview. Follow every change here so
// the scope never lags its inputs; a change already made through `setInterfaceMode` is a no-op by then.
$interfaceMode.listen(() => modeLayout.change(layoutScope()))
$shellChoice.listen(() => modeLayout.change(layoutScope()))

/** The user's own shell-mode pick (the picker, the Settings segment, the shortcut). Records the
 *  change only; programmatic switches (the agent's layout choice, the onboarding demo) keep using
 *  `setInterfaceMode` and claim no user action. */
export function selectInterfaceMode(mode: InterfaceMode): void {
  const previous = $interfaceMode.get()

  setInterfaceMode(mode)

  if (mode !== previous) {
    recordIaAction(mode === 'simple' ? 'ia.interface_mode.simple' : 'ia.interface_mode.advanced')
  }
}

/** The ⌘K row and the rebindable `view.toggleSimpleMode` action. */
export function toggleSimpleMode() {
  selectInterfaceMode($interfaceMode.get() === 'simple' ? 'advanced' : 'simple')
}

// ---------------------------------------------------------------------------
// Policy: every preference a mode may shadow, typed by what it holds.
// ---------------------------------------------------------------------------

/** What a policy may look at when its answer depends on the install. */
export interface ModeContext {
  connectionCount: number
  /** A signed-out free-tier user with no setup in progress: the statusbar's
   *  Sign in chip is their standing way to sign in. */
  freeTierSignInOpen: boolean
  /** The first-run onboarding is open; its account and download progress live in the statusbar. */
  onboardingOpen: boolean
  profileCount: number
  /** The user's "Status bar in Simple mode" setting ({@link $simpleStatusbar}): Simple keeps the
   *  bottom bar, with the user's own item choices, instead of resting it. */
  simpleStatusbar: boolean
}

export interface ModePolicy {
  chatItemsOpen: boolean
  fileBrowserOpen: boolean
  hideCodeDiffs: boolean
  portalStatusBarOpen: boolean
  profileRailVisible: boolean
  reasoningCollapsedByDefault: boolean
  reviewOpen: boolean
  sidebarRowMeta: SidebarRowMeta[]
  statusbarVisible: boolean
  terminalOpen: boolean
  toolViewMode: ToolViewMode
}

export type ModePolicyKey = keyof ModePolicy

type PolicyEntry<K extends ModePolicyKey> = ((context: ModeContext) => ModePolicy[K]) | ModePolicy[K]

type PolicyTable = { readonly [K in ModePolicyKey]?: PolicyEntry<K> }

const SIMPLE_POLICY: PolicyTable = {
  // The chat's items open on click (its "N items" button), never by default.
  chatItemsOpen: false,
  // Hide-style panes rest closed; their keybinds and the agent still reveal them.
  fileBrowserOpen: false,
  // Inline diffs are the review pane's job; the changed-files summary stays.
  hideCodeDiffs: true,
  // The redesign's status bar rests collapsed; its toggle stays in the corner. The user's
  // "Status bar in Simple mode" setting opens it.
  portalStatusBarOpen: context => context.simpleStatusbar,
  // Without the statusbar, multi-gateway installs still need the rail even
  // when the active gateway has only one profile.
  profileRailVisible: context => context.profileCount > 1 || context.connectionCount > 1,
  // A quiet "Thought for Ns" row instead of a live reasoning stream.
  reasoningCollapsedByDefault: true,
  reviewOpen: false,
  // What was said and when — cost, tokens, PR and profile chips are readouts.
  sidebarRowMeta: ['preview', 'updated'],
  // The bar carries the free tier's Sign in chip, the one standing way in to a
  // sign-in, and onboarding's account progress. It rests hidden otherwise,
  // unless the user asked Simple to keep it ("Status bar in Simple mode").
  statusbarVisible: context => context.simpleStatusbar || context.freeTierSignInOpen || context.onboardingOpen,
  terminalOpen: false,
  // Product summaries; the technical payload view is the instrumentation itself.
  toolViewMode: 'product'
}

// Advanced is deliberately `{}`: anything added here would stop being the
// user's own preference the moment they opened the picker.
const POLICY: Record<InterfaceMode, PolicyTable> = {
  advanced: {},
  simple: SIMPLE_POLICY
}

// "Status bar in Simple mode": a machine-wide preference, off by default so Simple keeps resting
// the bar. It feeds the policy through ModeContext rather than writing `statusbarVisible`, so turning
// it off returns Simple to its resting state and Advanced never sees it.
const SIMPLE_STATUSBAR_STORAGE_KEY = 'hermes.desktop.simpleStatusbar.v1'

const $simpleStatusbarPref = persistentAtom(SIMPLE_STATUSBAR_STORAGE_KEY, false, Codecs.bool)

/** The "Status bar in Simple mode" setting. Only {@link setSimpleStatusbar} writes it. */
export const $simpleStatusbar: ReadableAtom<boolean> = $simpleStatusbarPref

export function setSimpleStatusbar(on: boolean) {
  $simpleStatusbarPref.set(on)
}

/** Does this window show the status bar's chrome at all (the redesign's bar and its toggle)?
 *  Advanced always does; Simple only when the user kept the bar. */
export const $showsStatusbarChrome: ReadableAtom<boolean> = computed(
  [$interfaceMode, $simpleStatusbarPref],
  (mode, kept) => mode === 'advanced' || kept
)

/** Does this mode have an opinion about the surface at all? */
const shadows = (key: ModePolicyKey, mode: InterfaceMode) => key in POLICY[mode]

// The install facts a policy may consult. Fed by the app shell (profiles, gateways, free tier),
// kept off this module's imports so preference stores can depend on it without
// dragging the session graph in.
export const $modeContext = atom<ModeContext>({
  connectionCount: 1,
  freeTierSignInOpen: false,
  onboardingOpen: false,
  profileCount: 1,
  simpleStatusbar: $simpleStatusbarPref.get()
})

export function setModeContext(patch: Partial<ModeContext>) {
  $modeContext.set({ ...$modeContext.get(), ...patch })
}

// The setting is a preference this module owns, so it feeds the context itself (another window's
// storage event sets the atom directly and lands here too).
$simpleStatusbarPref.listen(simpleStatusbar => setModeContext({ simpleStatusbar }))

// ---------------------------------------------------------------------------
// Session layer: reveals made while a surface is shadowed. In memory only, so
// a restart returns to the mode's resting state; cleared on mode change so a
// reveal cannot leak into the other mode.
// ---------------------------------------------------------------------------

const $modeReveals = atom<Partial<ModePolicy>>({})

$interfaceMode.listen(() => $modeReveals.set({}))

function resolvePolicy<K extends ModePolicyKey>(
  key: K,
  mode: InterfaceMode,
  context: ModeContext
): ModePolicy[K] | undefined {
  const entry = POLICY[mode][key] as PolicyEntry<K> | undefined

  return typeof entry === 'function' ? entry(context) : entry
}

/**
 * Wrap a preference in the mode resolver. Reads give the EFFECTIVE value;
 * writes route to the session layer while the surface is shadowed and to the
 * preference otherwise, so every existing toggle keeps working unchanged.
 */
export function modeBound<K extends ModePolicyKey>(
  key: K,
  $preference: ReadableAtom<ModePolicy[K]>,
  setPreference: (value: ModePolicy[K]) => void
): WritableAtom<ModePolicy[K]> {
  const $effective = computed(
    [$interfaceMode, $modeReveals, $modeContext, $preference],
    (mode, reveals, context, preference): ModePolicy[K] => {
      const policy = resolvePolicy(key, mode, context)

      if (policy === undefined) {
        return preference
      }

      return key in reveals ? (reveals[key] as ModePolicy[K]) : policy
    }
  )

  // A computed store updates itself through its own `set`, so the routed write
  // cannot live on it. Mirror it into a plain atom and route that atom's `set`.
  const $bound = atom<ModePolicy[K]>($effective.get())
  const mirror = $bound.set

  $effective.subscribe(value => mirror(value as ModePolicy[K]))

  $bound.set = value => {
    if (!shadows(key, $interfaceMode.get())) {
      setPreference(value)
    } else if (!layoutIntent) {
      $modeReveals.set({ ...$modeReveals.get(), [key]: value })
    }
  }

  return $bound
}

// A layout pick opens and closes the panes it places through these same
// setters. That is LAYOUT intent, not "show me this": while a surface is
// shadowed the mode already decides what rests, so inside `asLayoutIntent`
// a shadowed write is dropped rather than turned into a session reveal — and
// Simple still never writes a preference.
let layoutIntent = false

export function asLayoutIntent(run: () => void) {
  layoutIntent = true

  try {
    run()
  } finally {
    layoutIntent = false
  }
}

const shadowedCache = new Map<ModePolicyKey, ReadableAtom<boolean>>()

/** Is the surface's value the mode's, not the user's? Settings rows read it to
 *  say who set their value. Cached per key so `useStore` keeps one subscription. */
export function $modeShadowed(key: ModePolicyKey): ReadableAtom<boolean> {
  let cached = shadowedCache.get(key)

  if (!cached) {
    cached = computed($interfaceMode, mode => shadows(key, mode))
    shadowedCache.set(key, cached)
  }

  return cached
}

// ---------------------------------------------------------------------------
// Tiers: list surfaces declare which items are instrumentation.
// ---------------------------------------------------------------------------

/** A tier names the one mode an item belongs to; an item with no tier shows in every mode. */
export type InterfaceTier = InterfaceMode

export interface Tiered {
  tier?: InterfaceTier
}

/** Predicate for the filter a list already runs: `items.filter(shownInMode(mode))`. */
export function shownInMode(mode: InterfaceMode): (item: Tiered) => boolean {
  return item => item.tier === undefined || item.tier === mode
}

/** The one derived boolean for surfaces that are a single element, not a list. */
export const $showsAdvancedChrome: ReadableAtom<boolean> = computed($interfaceMode, mode => mode === 'advanced')
