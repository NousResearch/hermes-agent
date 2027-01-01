import { atom } from 'nanostores'

import { PRIMARY_SESSION_VIEW } from '@/app/chat/session-view'
import { persistBoolean, persistString, storedBoolean, storedString } from '@/lib/storage'
import {
  $petActivity,
  $petChatLayout,
  $petInfo,
  $petRoamMode,
  $petUnread,
  clearPetUnread,
  parsePetChatLayout,
  type PetActivity,
  type PetChatLayout,
  type PetInfo,
  type PetRoamMode,
  setPetChatLayout
} from '@/store/pet'
import { $petChatBySession, type PetChatMessage } from '@/store/pet-chat'
import { $petPluginMessages, type PetPluginMessage, sayPetMessage } from '@/store/pet-plugin-messages'
import { currentSessionId } from '@/store/preview-ownership'
import { $focusedStoredSessionId } from '@/store/session-focus'

/**
 * Controller for the pop-out pet overlay (main-renderer side).
 *
 * Shift-clicking the in-window pet "pops it out" into a transparent,
 * always-on-top OS window (created in electron/main.ts) that can leave the
 * app's bounds and stays visible while Hermes is minimized. That window carries
 * NO gateway connection — this renderer remains the single source of truth and
 * pushes the live pet state to it over IPC. Control flows back (pop the pet back
 * in, submit a composer message) via `onControl`.
 *
 * The overlay renders the same `PetSprite` / `PetBubble` as the in-window pet by
 * mirroring the reactive inputs of `$petState` (`$petInfo`, `$petActivity`, the
 * primary view's turn-busy and awaiting-response) into its own copies of those atoms — so the
 * popped-out mascot is pixel-identical and needs zero bespoke render logic.
 */

export interface PetOverlayBounds {
  x: number
  y: number
  width: number
  height: number
  /** Local rect of the pet sprite inside the transparent overlay window; used by
   *  the main process so clamping keeps the pet on-screen without turning empty
   *  bubble padding into invisible walls at screen edges/corners. */
  petRect?: {
    x: number
    y: number
    width: number
    height: number
  }
}

/**
 * Desktop geometry for roaming, answered by the main process (`desktop-info`):
 * every display's work area and the Hermes window's content rect. Absolute
 * screen DIPs, same space as the overlay's `bounds`.
 */
export interface PetDesktopInfo {
  displays: Array<{ id: number; workArea: { x: number; y: number; width: number; height: number } }>
  host: { bounds: { x: number; y: number; width: number; height: number }; minimized: boolean; visible: boolean } | null
}

/**
 * Request to open the overlay window. `screen` says whether `bounds` are already
 * in absolute screen coordinates (a remembered/dragged spot) or in the main
 * window's viewport space (a fresh shift-click pop-out, which main.ts converts
 * by adding the content origin).
 */
export interface PetOverlayOpenRequest {
  bounds: PetOverlayBounds
  screen?: boolean
}

/** Everything the overlay needs to reproduce the live mascot. */
export interface PetOverlayStatePayload {
  info: PetInfo
  activity: PetActivity
  busy: boolean
  awaiting: boolean
  /** Drives the overlay's mail icon: a finish landed while you were away. */
  unread: boolean
  /** Latest reaction — bumping its id forwards a burst to the overlay. */
  reaction: PetReaction | null
  /** Live plugin bubble lines (`ctx.pet.say`); this renderer owns their expiry. */
  pluginMessages?: PetPluginMessage[]
  /** The companion chatbox is open (main-renderer-owned; the puppet mirrors it). */
  chatOpen?: boolean
  /** The focused session whose companion thread the panel shows. */
  chatSessionId?: string
  /** That session's companion thread (chatbox history mirror). */
  chatMessages?: PetChatMessage[]
  /** Roaming mode (off / window / desktop) — main-renderer-owned, the puppet obeys. */
  roamMode?: PetRoamMode
  /** Chatbox layout (pixel / hermes) — main-renderer-owned, mirrored to the puppet. */
  chatLayout?: PetChatLayout
  /** Monotonic counter bumped on each openOverlay; lets a warm-reused overlay
   *  re-seed its screen anchor from the new window bounds. */
  openSeq?: number
}

export type PetOverlayControl =
  | { type: 'pop-in' }
  | { type: 'ready' }
  | { type: 'submit'; text: string }
  | { type: 'bounds'; bounds: PetOverlayBounds }
  | { type: 'open-app' }
  | { type: 'toggle-app' }
  | { type: 'scale'; scale: number }
  | { type: 'pet-ask'; text: string }
  | { type: 'chat-open' }
  | { type: 'chat-minimize' }
  | { type: 'chat-close' }
  | { type: 'chat-layout'; layout: PetChatLayout }

// Persisted across restarts: was the pet popped out, and where on the desktop
// did the user leave it. Keyed v1; bump if the bounds shape ever changes.
const OVERLAY_ACTIVE_KEY = 'hermes.desktop.pet-overlay-active.v1'
const OVERLAY_BOUNDS_KEY = 'hermes.desktop.pet-overlay-bounds.v1'

export const $petOverlayActive = atom(storedBoolean(OVERLAY_ACTIVE_KEY, false))

/**
 * True once the OS overlay window is actually painted/visible on screen. Keeping
 * this separate from `$petOverlayActive` lets `FloatingPet` remain visible while
 * a cold overlay window finishes loading, eliminating any blank vanish gap when
 * switching from Hermes window to Desktop mode.
 */
export const $petOverlayVisible = atom(false)

// Persist the in/out choice so a popped-out pet comes back popped out.
$petOverlayActive.subscribe(active => persistBoolean(OVERLAY_ACTIVE_KEY, active))

/**
 * Reaction signal forwarded to the popped-out overlay window via the state
 * mirror below. `id` is a monotonic nonce so the overlay fires once per bump;
 * `kind` selects the renderer (today only `vibe` → hearts). Generic on purpose
 * so future reactions (emoji, etc.) ride the same channel.
 */
export interface PetReaction {
  id: number
  kind: string
}

export const $petReaction = atom<PetReaction | null>(null)

export const forwardPetReaction = (kind: string) => $petReaction.set({ id: ($petReaction.get()?.id ?? 0) + 1, kind })

/**
 * The companion chatbox open flag — main-renderer-owned (the overlay is a
 * puppet): the pet double-click asks for it via `chat-open`, minimize/close
 * controls turn it off, and the state push carries it back. Deliberately NOT
 * persisted: the chatbox opens on demand; a restart starts with the pet and
 * no open panel (approved plan D3).
 */
export const $petChatOpen = atom(false)

export const setPetChatOpen = (open: boolean): void => {
  $petChatOpen.set(open)
}

/**
 * Close the companion chatbox and settle the pet into a resting pose (the
 * transient bubble cue, retired on its own TTL). History survives.
 */
export function closePetChatWithRest(): void {
  setPetChatOpen(false)
  sayPetMessage('pet', $petInfo.get().displayName?.trim() || 'Pet', PET_REST_LINE, { tone: 'wait' })
}

/** The session the companion panel follows: the focused chat's stored id. */
function focusedChatSessionId(): string {
  return currentSessionId($focusedStoredSessionId.get()) ?? ''
}

// The approved D1 "close settles the pet into a resting pose" cue: a transient
// bubble line — no sleep sprite state exists — retired on its own TTL.
const PET_REST_LINE = 'resting… click me to chat again'

function loadSavedBounds(): null | PetOverlayBounds {
  try {
    const raw = storedString(OVERLAY_BOUNDS_KEY)

    if (!raw) {
      return null
    }

    const parsed = JSON.parse(raw) as Partial<PetOverlayBounds>

    if (
      typeof parsed.x === 'number' &&
      typeof parsed.y === 'number' &&
      typeof parsed.width === 'number' &&
      typeof parsed.height === 'number'
    ) {
      return { height: parsed.height, width: parsed.width, x: parsed.x, y: parsed.y }
    }
  } catch {
    // fall through to null
  }

  return null
}

function saveBounds(bounds: PetOverlayBounds): void {
  persistString(OVERLAY_BOUNDS_KEY, JSON.stringify(bounds))
}

// The overlay window is padded around the sprite so the bubble (above), the
// drag area, and the pop-up composer all have room; the pet sits near the
// bottom and the rest of the rectangle is transparent + click-through.
const OVERLAY_PAD_X = 100
const OVERLAY_PAD_Y = 200
const OVERLAY_MIN_W = 240
const OVERLAY_MIN_H = 300

/**
 * Window bounds (width/height) that fully contain the pet at a given scale, plus
 * the padding for its bubble/composer/drag margins. The single source of truth
 * for both the initial pop-out size and the live wheel-to-scale resize, so the
 * sprite is never cropped by the window edge no matter how big it's scaled.
 */
export function overlayWindowSize(frameW: number, frameH: number, scale: number): { width: number; height: number } {
  return {
    width: Math.max(OVERLAY_MIN_W, Math.round(frameW * scale + OVERLAY_PAD_X)),
    height: Math.max(OVERLAY_MIN_H, Math.round(frameH * scale + OVERLAY_PAD_Y))
  }
}

let stateUnsubs: Array<() => void> = []
let controlUnsub: (() => void) | null = null
let openSeq = 0
let submitHandler: ((text: string) => void) | null = null
let petAskHandler: ((text: string) => void) | null = null
let openAppHandler: (() => void) | null = null
let scaleHandler: ((scale: number) => void) | null = null

function currentPayload(): PetOverlayStatePayload {
  const chatSessionId = focusedChatSessionId()

  return {
    info: $petInfo.get(),
    activity: $petActivity.get(),
    busy: PRIMARY_SESSION_VIEW.$busy.get(),
    awaiting: PRIMARY_SESSION_VIEW.$awaitingResponse.get(),
    unread: $petUnread.get(),
    reaction: $petReaction.get(),
    pluginMessages: $petPluginMessages.get(),
    chatOpen: $petChatOpen.get(),
    chatSessionId,
    chatMessages: $petChatBySession.get()[chatSessionId] ?? [],
    roamMode: $petRoamMode.get(),
    chatLayout: $petChatLayout.get(),
    openSeq
  }
}

function pushNow(): void {
  window.hermesDesktop?.petOverlay?.pushState(currentPayload())
}

/**
 * Open the overlay window and start mirroring live state into it. The main
 * process echoes back the actual screen bounds it used, which we persist so the
 * pet reopens exactly where the user left it.
 */
function openOverlay(request: PetOverlayOpenRequest): void {
  const api = window.hermesDesktop?.petOverlay

  if (!api || stateUnsubs.length) {
    return
  }

  openSeq += 1
  $petOverlayActive.set(true)
  void api.open(request).then(res => {
    if (!$petOverlayActive.get()) {
      return
    }

    if (res?.bounds) {
      saveBounds(res.bounds)
    }

    pushNow()

    if (res?.warm) {
      $petOverlayVisible.set(true)
    }
  })

  // Mirror live state into the overlay. subscribe() fires immediately, so the
  // overlay also gets a first frame the moment it's ready (it asks via 'ready').
  stateUnsubs = [
    $petInfo.subscribe(pushNow),
    $petActivity.subscribe(pushNow),
    PRIMARY_SESSION_VIEW.$busy.subscribe(pushNow),
    PRIMARY_SESSION_VIEW.$awaitingResponse.subscribe(pushNow),
    $petUnread.subscribe(pushNow),
    $petReaction.subscribe(pushNow),
    $petPluginMessages.subscribe(pushNow),
    $petChatOpen.subscribe(pushNow),
    $petChatBySession.subscribe(pushNow),
    $focusedStoredSessionId.subscribe(pushNow),
    $petRoamMode.subscribe(pushNow),
    $petChatLayout.subscribe(pushNow)
  ]
}

/**
 * Pop the pet out of the window. `petRect` is the in-window sprite's viewport
 * rect; we grow it to the padded overlay size and center the window on the
 * pet's current spot (main.ts adds the window's screen origin) so double-clicking
 * or popping out never teleports the pet away to a stale desktop spot.
 * (`restorePetOverlay` still uses `loadSavedBounds` across app restarts.)
 */
export function popOutPet(petRect: PetOverlayBounds): void {
  if ($petOverlayActive.get() || stateUnsubs.length) {
    return
  }

  // Size the window off the pet's scale (not the measured rect, which includes
  // the shadow) so it matches the live resize math exactly — no jump on open.
  const pet = $petInfo.get()
  const { width, height } = overlayWindowSize(pet.frameW ?? 192, pet.frameH ?? 208, pet.scale ?? 0.33)
  const x = Math.round(petRect.x - (width - petRect.width) / 2)
  const y = Math.round(petRect.y - (height - petRect.height) / 2)

  openOverlay({ bounds: { height, width, x, y }, screen: false })
}

/**
 * Restore the overlay on boot ONLY when Desktop roaming is active. In Hermes
 * window / Off modes the pet is strictly locked inside the Hermes window, so a
 * stale popped-out flag from an earlier session is cleared instead of spawning
 * an always-on-top overlay over other apps.
 */
export function restorePetOverlay(): void {
  if ($petRoamMode.get() !== 'desktop') {
    if ($petOverlayActive.get()) {
      $petOverlayActive.set(false)
    }

    return
  }

  if (!window.hermesDesktop?.petOverlay || !$petOverlayActive.get() || stateUnsubs.length) {
    return
  }

  const saved = loadSavedBounds()

  if (!saved) {
    $petOverlayActive.set(false)

    return
  }

  openOverlay({ bounds: saved, screen: true })
}

/** Pop the pet back into the window (hides the warm overlay window). */
export function popInPet(): void {
  const wasActive = $petOverlayActive.get() || stateUnsubs.length > 0

  for (const off of stateUnsubs) {
    off()
  }

  stateUnsubs = []
  $petOverlayVisible.set(false)
  $petOverlayActive.set(false)

  if (wasActive) {
    // Pause the warm hidden overlay's roam loop immediately (0% idle CPU).
    window.hermesDesktop?.petOverlay?.pushState({ ...currentPayload(), roamMode: 'off' })
  }

  void window.hermesDesktop?.petOverlay?.close()
}

/** Register the handler that turns an overlay composer submit into a real send. */
export function setPetOverlaySubmitHandler(fn: ((text: string) => void) | null): void {
  submitHandler = fn
}

/** Register the handler that turns a chatbox question into a pet side-question send. */
export function setPetOverlayPetAskHandler(fn: ((text: string) => void) | null): void {
  petAskHandler = fn
}

/** Register the handler that opens the app to the most recent thread (mail icon). */
export function setPetOverlayOpenAppHandler(fn: (() => void) | null): void {
  openAppHandler = fn
}

/** Register the handler that persists a scale resized via the overlay's Alt+wheel gesture. */
export function setPetOverlayScaleHandler(fn: ((scale: number) => void) | null): void {
  scaleHandler = fn
}

/**
 * Wire the overlay→renderer control channel once. Returns a disposer. Idempotent
 * — a second call while already wired is a no-op.
 */
export function initPetOverlayBridge(): () => void {
  const api = window.hermesDesktop?.petOverlay

  if (!api || controlUnsub) {
    return () => {}
  }

  controlUnsub = api.onControl(payload => {
    if (payload?.type === 'pop-in') {
      popInPet()
    } else if (payload?.type === 'ready') {
      // The overlay just mounted — hand it the current frame and complete the
      // seamless handoff from the in-window pet.
      pushNow()

      if ($petOverlayActive.get()) {
        $petOverlayVisible.set(true)
      }
    } else if (payload?.type === 'submit' && typeof payload.text === 'string') {
      submitHandler?.(payload.text)
    } else if (payload?.type === 'pet-ask' && typeof payload.text === 'string') {
      petAskHandler?.(payload.text)
    } else if (payload?.type === 'chat-open') {
      // Double-click on the popped-out pet toggles the companion panel.
      setPetChatOpen(!$petChatOpen.get())
    } else if (payload?.type === 'chat-minimize') {
      // D1: minimize hides the panel; the pet stays fully active.
      setPetChatOpen(false)
    } else if (payload?.type === 'chat-close') {
      // D1: close hides the panel AND settles the pet into a resting pose —
      // the transient bubble cue, retired on its TTL. History survives both.
      closePetChatWithRest()
    } else if (payload?.type === 'chat-layout') {
      // The overlay header's layout toggle: the main renderer owns + persists the
      // setting (same store the Settings page edits), then echoes it back via push.
      setPetChatLayout(parsePetChatLayout(payload.layout))
    } else if (payload?.type === 'bounds' && payload.bounds) {
      // The user dragged the overlay to a new desktop spot — remember it.
      saveBounds(payload.bounds)
    } else if (payload?.type === 'scale' && typeof payload.scale === 'number') {
      // The user resized the popped-out pet (Alt+wheel) — persist it through
      // the main renderer's gateway; the new scale rides $petInfo back to the
      // overlay on the next push, keeping both surfaces in sync.
      scaleHandler?.(payload.scale)
    } else if (payload?.type === 'open-app') {
      // Mail icon: surface the app on the most recent thread (main.ts already
      // focused the window before forwarding this) and mark it read.
      clearPetUnread()
      openAppHandler?.()
    }
  })

  return () => {
    controlUnsub?.()
    controlUnsub = null
  }
}
