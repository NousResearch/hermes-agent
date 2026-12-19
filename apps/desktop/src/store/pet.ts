import { atom, computed } from 'nanostores'

import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import { persistBoolean, storedBoolean } from '@/lib/storage'
import { $focusedAgentOwner, $focusedAgentProfile } from '@/store/focused-agent'
import { $activeGatewayProfile, normalizeProfileKey } from '@/store/profile'
import { $connection } from '@/store/session'

/**
 * Petdex mascot state for the desktop floating pet.
 *
 * The spritesheet payload comes from the gateway `pet.info` RPC (shared with
 * the TUI). The animation *state* is derived here from the same activity
 * signals the chat already tracks, mirroring the priority order documented in
 * `agent/pet/state.py` so the Python and TS surfaces never drift.
 */

export type PetState = 'idle' | 'wave' | 'run' | 'failed' | 'review' | 'jump' | 'waiting'

export interface PetInfo {
  enabled: boolean
  slug?: string
  displayName?: string
  renderer?: 'sprite' | 'vrm'
  modelRevision?: string
  mime?: string
  spritesheetBase64?: string
  // Stable sheet revision (`mtime_ns:size`) from the gateway; lets the desktop
  // skip full sprite payload refreshes when the active pet hasn't changed.
  spritesheetRevision?: string
  frameW?: number
  frameH?: number
  framesPerState?: number
  // Real (padding-trimmed) frame count per state row, from the engine. Lets the
  // canvas step only frames that exist instead of a fixed framesPerState, which
  // would animate into the transparent padding of ragged sheets (blank flash).
  framesByState?: Record<string, number>
  // Concrete Codex row counts (e.g. running-right may have 8 frames even though
  // the Hermes "run" activity state uses the in-place running row).
  framesByRow?: Record<string, number>
  loopMs?: number
  scale?: number
  stateRows?: string[]
}

export function petFrameWidth(info: PetInfo): number {
  return (info.frameW ?? 192) * (info.renderer === 'vrm' ? 0.95 : 1)
}

export interface PetInfoMeta {
  enabled: boolean
  slug?: string
  displayName?: string
  scale?: number
  renderer?: 'sprite' | 'vrm'
  spritesheetRevision?: string
  modelRevision?: string
}

export interface PetModelAsset {
  profile: string
  modelRevision: string
  mime: 'model/gltf-binary'
  modelBase64: string
}

export const $petModel = atom<PetModelAsset | null>(null)

const petModelCache = new Map<string, PetModelAsset>()

function petModelCacheKey(profile: string, revision: string): string {
  return `${profile}\u0000${revision}`
}

export function cachedPetModel(profile: string, revision: string): PetModelAsset | null {
  return petModelCache.get(petModelCacheKey(profile, revision)) ?? null
}

export function setPetModel(profile: string, asset: Omit<PetModelAsset, 'profile'>): void {
  const model = { ...asset, profile }
  petModelCache.set(petModelCacheKey(profile, asset.modelRevision), model)

  while (petModelCache.size > 4) {
    const oldest = petModelCache.keys().next()

    if (oldest.done) {
      break
    }

    petModelCache.delete(oldest.value)
  }

  $petModel.set(model)
}

export function activatePetModel(profile: string, revision?: string): PetModelAsset | null {
  const asset = revision ? cachedPetModel(profile, revision) : null
  $petModel.set(asset)

  return asset
}

export function hasPetSpriteForMeta(info: PetInfo, meta: PetInfoMeta): boolean {
  return (
    meta.enabled &&
    info.enabled &&
    Boolean(info.spritesheetBase64) &&
    info.slug === meta.slug &&
    Boolean(info.spritesheetRevision) &&
    info.spritesheetRevision === meta.spritesheetRevision
  )
}

export function hasPetRendererForMeta(info: PetInfo, meta: PetInfoMeta, modelLoaded = false): boolean {
  if (!meta.enabled || !info.enabled || info.slug !== meta.slug) {
    return false
  }

  if ((meta.renderer ?? 'sprite') === 'vrm') {
    return info.renderer === 'vrm' && Boolean(meta.modelRevision) && info.modelRevision === meta.modelRevision && modelLoaded
  }

  return hasPetSpriteForMeta(info, meta)
}

export function mergePetInfoMeta(info: PetInfo, meta: PetInfoMeta): PetInfo {
  if (!meta.enabled) {
    return info.enabled ? { enabled: false } : info
  }

  // Fast-path: nothing changed — return the same reference so callers can
  // skip the store update (nanostores fires on .set() regardless of deep
  // equality; returning `info` avoids a redundant re-render on every poll).
  if (
    info.enabled &&
    info.slug === meta.slug &&
    info.displayName === meta.displayName &&
    info.scale === meta.scale &&
    (info.renderer ?? 'sprite') === (meta.renderer ?? 'sprite') &&
    info.spritesheetRevision === meta.spritesheetRevision &&
    info.modelRevision === meta.modelRevision
  ) {
    return info
  }

  return {
    ...info,
    enabled: true,
    slug: meta.slug,
    displayName: meta.displayName,
    scale: meta.scale,
    renderer: meta.renderer ?? 'sprite',
    spritesheetRevision: meta.spritesheetRevision,
    modelRevision: meta.modelRevision
  }
}

export interface PetActivity {
  busy?: boolean
  awaitingInput?: boolean
  toolRunning?: boolean
  reasoning?: boolean
  error?: boolean
  justCompleted?: boolean
  celebrate?: boolean
}

/**
 * Resolve the animation state from coarse activity signals.
 *
 * Priority (highest first) mirrors `agent.pet.state.derive_pet_state`:
 * error → celebrate → justCompleted → awaitingInput → toolRunning → reasoning →
 * busy → idle. `awaitingInput` (a clarify/approval blocking on the user) outranks
 * the in-flight signals because the turn is paused on you, not working.
 */
export function derivePetState(activity: PetActivity): PetState {
  if (activity.error) {
    return 'failed'
  }

  if (activity.celebrate) {
    return 'jump'
  }

  if (activity.justCompleted) {
    return 'wave'
  }

  if (activity.awaitingInput) {
    return 'waiting'
  }

  if (activity.toolRunning) {
    return 'run'
  }

  if (activity.reasoning) {
    return 'review'
  }

  if (activity.busy) {
    return 'run'
  }

  return 'idle'
}

export const $petInfo = atom<PetInfo>({ enabled: false })
export const $petActivity = atom<PetActivity>({})

/** Pet installed + enabled with a renderer asset advertised by the gateway. */
export const $petActive = computed($petInfo, info =>
  info.enabled && (info.renderer === 'vrm' ? Boolean(info.modelRevision) : Boolean(info.spritesheetBase64))
)

/**
 * Profile the pet RPCs should resolve against. Pets are per-profile — the active
 * pet (`display.pet.*`) and the installed sprites live under each profile's
 * HERMES_HOME — so every pet RPC carries this. The gateway no-ops it for the
 * launch profile (own-profile backends already resolve it) and rebinds for any
 * other profile, which is what makes per-profile pets work in app-global remote
 * mode (one backend serving every profile).
 *
 * The pet follows the agent whose chat is on screen (`$focusedAgentProfile`: the
 * focused chat's owner, or for a draft the agent its Send goes to), not the
 * window socket's home: one multiplexed backend serves every local agent, so
 * opening another agent's chat never moves `$activeGatewayProfile`. Pet RPCs go
 * out on the window's own connection, so a chat owned by ANOTHER connection
 * keeps the window's agent rather than asking this backend for a same-named
 * local profile's pet.
 */
export const $petProfile = computed(
  [$focusedAgentOwner, $focusedAgentProfile, $activeGatewayProfile, $connection],
  (owner, focusedProfile, activeProfile, connection): string => {
    const windowConnection = String(connection?.connectionId || (connection?.mode === 'local' ? 'local' : '')).trim()
    const ownerConnection = (owner?.connectionId ?? '').trim()
    const foreign = Boolean(ownerConnection && windowConnection && ownerConnection !== windowConnection)

    return normalizeProfileKey(foreign ? activeProfile : focusedProfile)
  }
)

export function petProfile(): string {
  return $petProfile.get()
}

/**
 * Pet-local "you have a new message" flag, surfaced as the overlay's mail icon.
 * Deliberately not real unread tracking: it flips on when a turn finishes while
 * the app isn't focused, and off when the user opens the app via the mail icon
 * (or returns to the window). No persistence — it's a glance hint, not state.
 */
export const $petUnread = atom(false)
export const markPetUnread = () => $petUnread.set(true)
export const clearPetUnread = () => $petUnread.set(false)

/** Steady activity flags (toolRunning / reasoning) set + cleared by the stream.
 *
 * The reasoning/tool flags are re-asserted on EVERY delta of those streams
 * (dozens per second). Spreading into a fresh object each time notified every
 * pet subscriber — and made `useStore($petActivity)` re-render the overlay —
 * even though the flag it reads was already set. Only publish a genuinely
 * changed value.
 */
export const setPetActivity = (next: Partial<PetActivity>) => {
  const current = $petActivity.get()

  for (const key in next) {
    if (current[key as keyof PetActivity] !== next[key as keyof PetActivity]) {
      $petActivity.set({ ...current, ...next })

      return
    }
  }
}

let flashTimer: ReturnType<typeof setTimeout> | undefined

/** Fire a transient reaction beat (error / celebrate / justCompleted) that
 *  decays back to the steady state after `ms`.
 *
 *  Each beat first clears its siblings so a stale one can't win the priority
 *  race: without this, a completion beat (`celebrate`) would merge on top of a
 *  lingering `error`, and `derivePetState` checks `error` first — so a clean
 *  finish would render the sad/failed pose. */
export const flashPetActivity = (next: Partial<PetActivity>, ms = 1600) => {
  setPetActivity({ celebrate: false, error: false, justCompleted: false, ...next })
  clearTimeout(flashTimer)
  flashTimer = setTimeout(() => setPetActivity({ celebrate: false, error: false, justCompleted: false }), ms)
}

export const setPetInfo = (info: PetInfo) => $petInfo.set(info)

/**
 * Resolve the live activity state from the dedicated activity atom, falling back
 * to the primary session view's turn-busy so the pet reacts out of the box.
 *
 * `awaitingInput` (a clarify/approval blocking on the user) is an explicit flag
 * on `$petActivity` — set by the controller from `$attentionSessionIds` and
 * mirrored to the pop-out overlay through the same atom, so both surfaces agree
 * without the overlay needing the session list.
 */
function deriveLivePetState(activity: PetActivity, busy: boolean): PetState {
  const live = activity.busy ?? busy

  return derivePetState({
    busy: live,
    awaitingInput: activity.awaitingInput,
    // Steady flags only count mid-turn — ignore stale ones once at rest so an
    // interrupted turn can't pin the pet on `run`/`review`.
    toolRunning: live && activity.toolRunning,
    reasoning: live && activity.reasoning,
    error: activity.error,
    justCompleted: activity.justCompleted,
    celebrate: activity.celebrate
  })
}

/**
 * Opt-in: let the floating mascot wander around the window on its own while
 * idle. Pure desktop-client behavior (no agent/config dependency), so it lives
 * in localStorage like the pet's drag position — per-device, not per-profile.
 */
const ROAM_KEY = 'hermes.desktop.pet-roam.v1'
export const $petRoam = atom<boolean>(storedBoolean(ROAM_KEY, false))

export const setPetRoam = (on: boolean) => {
  $petRoam.set(on)
  persistBoolean(ROAM_KEY, on)
}

/**
 * The pose the roam loop is currently driving: `run` while walking a surface,
 * `jump` while hopping/falling between surfaces, or `null` at rest. Surfaced
 * through `$petState` (below) so the canvas animates the wander without any prop
 * change or re-render — it already subscribes to `$petState`.
 */
export const $petMotion = atom<PetState | null>(null)

/**
 * Horizontal travel direction while roaming: -1 left, 1 right, 0 not walking.
 * The floating pet maps this to the directional run row + mirror, keeping the
 * wander loop free of sprite-row knowledge.
 */
export const $petRoamDir = atom<-1 | 0 | 1>(0)

/**
 * Whether the agent-driven state is at rest (plain `idle`). The roam loop gates
 * on this — never on `$petState` itself, which would feed back on its own
 * `$petMotion`-driven pose and stall the wander.
 */
// Turn-busy comes from the active runtime's own slice (`$primaryBusy` in
// session-view.tsx explains why the global `$busy` mirror can't be trusted:
// #84434 / #84438). The pop-out overlay push reads the same atom so both
// surfaces derive the pose from one signal.
export const $petAtRest = computed(
  [$petActivity, PRIMARY_SESSION_VIEW.$busy],
  (activity, busy): boolean => deriveLivePetState(activity, busy) === 'idle'
)

/**
 * The live pet state. Activity always wins; only when the agent is at rest does
 * a roam pose (walking → `run`, hopping → `jump`) show through, so the wander
 * reads as deliberate movement.
 */
export const $petState = computed(
  [$petActivity, PRIMARY_SESSION_VIEW.$busy, $petMotion],
  (activity, busy, motion): PetState => {
    const base = deriveLivePetState(activity, busy)

    return base === 'idle' && motion ? motion : base
  }
)
