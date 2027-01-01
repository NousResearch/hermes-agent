import '@/components/pet/pet-pixel-ui.css'

import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useRef, useState } from 'react'

import { PetHeartField, playVibeHearts } from '@/components/chat/vibe-hearts'
import { PetBubble } from '@/components/pet/pet-bubble'
import {
  COMPACT_PANEL_H,
  COMPACT_PANEL_W,
  EXPANDED_PANEL_H,
  EXPANDED_PANEL_W,
  PANEL_GAP,
  PetChatPanel
} from '@/components/pet/pet-chat-panel'
import { PetClickEffects } from '@/components/pet/pet-click-effects'
import {
  type BubbleSide,
  computeOverlayLayout,
  loadPetChatStyle,
  type PetChatStyle
} from '@/components/pet/pet-pixel-chrome'
import { PetSprite, roamWalkRow } from '@/components/pet/pet-sprite'
import { type Rect, roamAreasFor } from '@/components/pet/roam-desktop'
import { useDesktopPetRoam } from '@/components/pet/use-desktop-pet-roam'
import {
  CHAT_CUE_TTL_MS,
  DOUBLE_CLICK_WINDOW_MS,
  EXPRESSION_TTL_MS,
  usePetCompanion
} from '@/components/pet/use-pet-companion'
import { type PetZoomAnchor, usePetZoomGesture } from '@/components/pet/use-pet-zoom-gesture'
import { Mail } from '@/lib/icons'
import {
  $petActivity,
  $petAtRest,
  $petInfo,
  $petRoamDir,
  $petState,
  parsePetChatLayout,
  type PetRoamMode,
  type PetRoamScope,
  type PetState,
  setPetInfo
} from '@/store/pet'
import { $petChatBySession, $petChatFocus, mirrorPetChatThread } from '@/store/pet-chat'
import { $petChatOpen, setPetChatOpen } from '@/store/pet-overlay'
import { $petPluginMessage, mirrorPetPluginMessages } from '@/store/pet-plugin-messages'
import { $busy, setAwaitingResponse, setBusy } from '@/store/session'

export { CHAT_CUE_TTL_MS, DOUBLE_CLICK_WINDOW_MS, EXPRESSION_TTL_MS }

// Fallbacks mirror pet-sprite's defaults; the gateway normally sends real values.
const DEFAULT_FRAME_W = 192
const DEFAULT_FRAME_H = 208
const DEFAULT_SCALE = 0.33

// Tight edge padding so the pet can reach extreme screen corners & edges.
const PET_EDGE_PAD = 8

// A sprite pixel counts as "solid" (interactive) at/above this alpha (0-255).
const ALPHA_HIT_THRESHOLD = 16

// Below this much pointer travel, a press counts as a click, not a drag.
const CLICK_SLOP_PX = 3

interface DragState {
  startX: number
  startY: number
  offX: number
  offY: number
  /** Cursor offset relative to the pet sprite's top-left (invariant across window resizes/flips). */
  petGrabOffX: number
  petGrabOffY: number
  width: number
  height: number
  petRect: { x: number; y: number; width: number; height: number }
  moved: boolean
}

function readScreenArea() {
  const s = window.screen as Screen & { availLeft?: number; availTop?: number }

  return {
    availLeft: typeof s?.availLeft === 'number' ? s.availLeft : 0,
    availTop: typeof s?.availTop === 'number' ? s.availTop : 0,
    availWidth: typeof s?.availWidth === 'number' && s.availWidth > 0 ? s.availWidth : 1920,
    availHeight: typeof s?.availHeight === 'number' && s.availHeight > 0 ? s.availHeight : 1080
  }
}

/**
 * Wanderable rectangles for the roam loop, asked of the main process (it knows
 * every display and the Hermes window; this renderer only sees its own monitor).
 * Desktop scope degrades to this monitor's work area if the IPC is unavailable;
 * window scope never does (see `roamAreasFor`).
 */
async function readRoamAreas(scope: PetRoamScope): Promise<Rect[]> {
  let info = null

  try {
    info = (await window.hermesDesktop?.petOverlay?.getDesktopInfo?.()) ?? null
  } catch {
    info = null
  }

  const screen = readScreenArea()

  return roamAreasFor(scope, info, {
    height: screen.availHeight,
    width: screen.availWidth,
    x: screen.availLeft,
    y: screen.availTop
  })
}

/**
 * The Desktop-mode overlay view: a transparent, draggable companion with
 * position-aware Pixel Art / Default Hermes speech, thought, and exclamation
 * bubbles and an expandable companion chat panel.
 *
 * Shares the exact `usePetCompanion` state machine and `PetChatPanel` with the
 * in-window `FloatingPet`, keeping both hosts behaviorally identical.
 */
export function PetOverlayApp() {
  const info = useStore($petInfo)
  const petState = useStore($petState)
  const petActivity = useStore($petActivity)
  const atRest = useStore($petAtRest)
  const roamDir = useStore($petRoamDir)
  const pluginMessage = useStore($petPluginMessage)
  const chatOpen = useStore($petChatOpen)
  const chatFocus = useStore($petChatFocus)
  const chatMessages = useStore($petChatBySession)[chatFocus] ?? []
  const busy = useStore($busy)
  const [petStyle, setPetStyle] = useState<PetChatStyle>(() => loadPetChatStyle())
  // Roaming mode is owned by the main renderer's settings and pushed here; the
  // overlay only obeys it. `off` until the first push so nothing moves early.
  const [roamMode, setRoamMode] = useState<PetRoamMode>('off')
  const [side, setSide] = useState<BubbleSide>('above')
  const [tailPx, setTailPx] = useState<number | undefined>(undefined)
  const [petLocal, setPetLocal] = useState<{ x: number; y: number }>(() => ({
    x: PET_EDGE_PAD,
    y: PET_EDGE_PAD
  }))
  const [boxLocal, setBoxLocal] = useState<{ x: number; y: number }>(() => ({
    x: PET_EDGE_PAD,
    y: PET_EDGE_PAD
  }))
  const [isDragging, setIsDragging] = useState(false)
  const [dropPending, setDropPending] = useState(false)
  const [openSeq, setOpenSeq] = useState(0)
  const petName = info.displayName?.trim() || 'Companion'
  // Mirrored from the main renderer: a main-session finish landed while away.
  const [unread, setUnread] = useState(false)

  const dragRef = useRef<DragState | null>(null)
  const zoomAnchorRef = useRef<PetZoomAnchor | null>(null)
  const petRef = useRef<HTMLDivElement | null>(null)
  const bubbleSlotRef = useRef<HTMLDivElement | null>(null)
  const lastReactionRef = useRef<number | null>(null)
  const lastOpenSeqRef = useRef<number | null>(null)
  const ignoreRef = useRef(true)
  const sideRef = useRef<BubbleSide>('above')
  // Single source of truth for the pet's absolute screen coordinates.
  // ONLY updated by user drags and roam/fall steps (never by async window resizes),
  // so rapid open / close / chat-icon / resting transitions never drift or jump.
  const petScreenRef = useRef<{ x: number; y: number } | null>(null)

  const petW = Math.round((info.frameW ?? DEFAULT_FRAME_W) * (info.scale ?? DEFAULT_SCALE))
  const petH = Math.round((info.frameH ?? DEFAULT_FRAME_H) * (info.scale ?? DEFAULT_SCALE))

  const handleAsk = useCallback((text: string) => {
    window.hermesDesktop?.petOverlay?.control({ text, type: 'pet-ask' })
  }, [])

  const handleOpenChat = useCallback(() => {
    window.hermesDesktop?.petOverlay?.control({ type: 'chat-open' })
  }, [])

  const handleMinimizeChat = useCallback(() => {
    window.hermesDesktop?.petOverlay?.control({ type: 'chat-minimize' })
  }, [])

  const handleCloseChat = useCallback(() => {
    window.hermesDesktop?.petOverlay?.control({ type: 'chat-close' })
  }, [])

  const companion = usePetCompanion({
    busy,
    chatFocus,
    chatMessages,
    chatOpen,
    onAsk: handleAsk,
    onOpenChat: handleOpenChat,
    pluginMessage
  })

  const setIgnore = (ignore: boolean) => {
    if (ignoreRef.current !== ignore) {
      ignoreRef.current = ignore
      window.hermesDesktop?.petOverlay?.setIgnoreMouse(ignore)
    }
  }

  // Mirror pushed state into the shared atoms so PetSprite/PetBubble just work.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const off = window.hermesDesktop?.petOverlay?.onState(payload => {
      setPetInfo(payload.info)
      $petActivity.set(payload.activity ?? {})
      setBusy(Boolean(payload.busy))
      setAwaitingResponse(Boolean(payload.awaiting))
      setUnread(Boolean(payload.unread))
      setRoamMode(payload.roamMode ?? 'off')

      // Warm-reused overlay: re-seed screen coordinates from the fresh window
      // origin placed at the pet's current Hermes-window position.
      if (typeof payload.openSeq === 'number' && payload.openSeq !== lastOpenSeqRef.current) {
        lastOpenSeqRef.current = payload.openSeq
        petScreenRef.current = null
        setOpenSeq(payload.openSeq)
      }

      if (payload.chatLayout) {
        setPetStyle(parsePetChatLayout(payload.chatLayout))
      }

      mirrorPetPluginMessages(payload.pluginMessages)

      const nextChatOpen = Boolean(payload.chatOpen)
      const sessionId = String(payload.chatSessionId ?? '')
      const messages = payload.chatMessages ?? []

      setPetChatOpen(nextChatOpen)
      mirrorPetChatThread(sessionId, messages)

      const reaction = payload.reaction ?? null

      if (lastReactionRef.current === null) {
        lastReactionRef.current = reaction?.id ?? 0
      } else if (reaction && reaction.id > lastReactionRef.current) {
        lastReactionRef.current = reaction.id

        if (reaction.kind === 'vibe') {
          playVibeHearts()
        }
      }
    })

    window.hermesDesktop?.petOverlay?.control({ type: 'ready' })

    return off
  }, [])

  // Click-through: make only solid sprite pixels (plus bubbles / buttons / open
  // chat panel) interactive — clicks on transparent margins pass through.
  useEffect(() => {
    setIgnore(true)

    const isInteractiveAt = (x: number, y: number): boolean => {
      const pet = petRef.current
      const bubbleSlot = bubbleSlotRef.current
      const target = document.elementFromPoint(x, y)

      if (!target) {
        return false
      }

      const inPet = Boolean(pet && pet.contains(target))
      const inBubble = Boolean(bubbleSlot && bubbleSlot.contains(target) && target !== bubbleSlot)

      if (!inPet && !inBubble) {
        return false
      }

      if (!(target instanceof HTMLCanvasElement)) {
        return true
      }

      const rect = target.getBoundingClientRect()

      if (rect.width === 0 || rect.height === 0) {
        return true
      }

      const ctx = target.getContext('2d')

      if (!ctx) {
        return true
      }

      const px = Math.floor((x - rect.left) * (target.width / rect.width))
      const py = Math.floor((y - rect.top) * (target.height / rect.height))

      try {
        return ctx.getImageData(px, py, 1, 1).data[3] >= ALPHA_HIT_THRESHOLD
      } catch {
        return true
      }
    }

    const onMove = (ev: MouseEvent) => {
      if (dragRef.current || companion.chatOpenRef.current) {
        setIgnore(false)

        return
      }

      setIgnore(!isInteractiveAt(ev.clientX, ev.clientY))
    }

    window.addEventListener('mousemove', onMove)

    return () => {
      window.removeEventListener('mousemove', onMove)
    }
  }, [companion.chatOpenRef])

  // Flip the overlay window focusable while the chat panel needs keyboard input.
  useEffect(() => {
    window.hermesDesktop?.petOverlay?.setFocusable(chatOpen)

    if (chatOpen) {
      setIgnore(false)
    }
  }, [chatOpen])

  const measurePetRect = useCallback(() => {
    const rect = petRef.current?.getBoundingClientRect()

    if (rect && rect.width > 0 && rect.height > 0) {
      return {
        x: Math.round(rect.left),
        y: Math.round(rect.top),
        width: Math.round(rect.width),
        height: Math.round(rect.height)
      }
    }

    return {
      x: Math.round((window.outerWidth - petW) / 2),
      y: Math.round(window.outerHeight - PET_EDGE_PAD - petH),
      width: petW,
      height: petH
    }
  }, [petH, petW])

  const hasCoreStatusBubble =
    petState === 'run' ||
    petState === 'review' ||
    petState === 'failed' ||
    petState === 'waiting' ||
    (petState === 'idle' && Boolean(petActivity.awaitingInput))
  const hasVisibleBubble = Boolean(
    !chatOpen &&
      !isDragging &&
      (companion.chatCue || companion.petPending || companion.hasUnreadAnswer || pluginMessage || hasCoreStatusBubble)
  )

  const layoutAtPet = useCallback(
    (petScreenX: number, petScreenY: number, persist: boolean) => {
      const boxW = chatOpen ? (companion.chatExpanded ? EXPANDED_PANEL_W : COMPACT_PANEL_W) : companion.bubbleSize.w
      const boxH = chatOpen ? (companion.chatExpanded ? EXPANDED_PANEL_H : COMPACT_PANEL_H) : companion.bubbleSize.h
      const layout = computeOverlayLayout({
        petScreenX,
        petScreenY,
        petW,
        petH,
        boxW,
        boxH,
        screen: readScreenArea(),
        gap: PANEL_GAP,
        petEdgePad: PET_EDGE_PAD
      })

      sideRef.current = layout.side
      setSide(layout.side)
      setTailPx(layout.tailPx)
      setPetLocal({ x: layout.petLocalX, y: layout.petLocalY })
      setBoxLocal({ x: layout.boxLocalX, y: layout.boxLocalY })

      const bounds = {
        ...layout.bounds,
        petRect: { x: layout.petLocalX, y: layout.petLocalY, width: petW, height: petH }
      }

      window.hermesDesktop?.petOverlay?.setBounds(bounds)

      if (persist && !chatOpen) {
        window.hermesDesktop?.petOverlay?.control({ bounds, type: 'bounds' })
      }
    },
    [chatOpen, companion.bubbleSize.h, companion.bubbleSize.w, companion.chatExpanded, petH, petW]
  )

  const onPetPointerDown = (e: React.PointerEvent) => {
    if (e.button !== 0) {
      return
    }

    ;(e.target as Element).setPointerCapture?.(e.pointerId)
    const petRect = measurePetRect()
    const currentScreenX = window.screenX + petRect.x
    const currentScreenY = window.screenY + petRect.y
    petScreenRef.current = { x: currentScreenX, y: currentScreenY }
    dragRef.current = {
      height: window.outerHeight,
      moved: false,
      offX: e.screenX - window.screenX,
      offY: e.screenY - window.screenY,
      petGrabOffX: e.screenX - currentScreenX,
      petGrabOffY: e.screenY - currentScreenY,
      petRect,
      startX: e.screenX,
      startY: e.screenY,
      width: window.outerWidth
    }
  }

  const onPetPointerMove = (e: React.PointerEvent) => {
    const drag = dragRef.current

    if (!drag) {
      return
    }

    if (Math.hypot(e.screenX - drag.startX, e.screenY - drag.startY) > CLICK_SLOP_PX) {
      if (!drag.moved) {
        setIsDragging(true)
        setDropPending(false)
        companion.cancelPendingClick()

        // When dragging with chat closed, immediately collapse the dragged window
        // to the tight pet-only footprint so stale bubble padding (e.g. 250px to the
        // right from a prior bubble) never creates a wall on any edge.
        if (!companion.chatOpenRef.current) {
          const tightW = Math.max(80, petW + PET_EDGE_PAD * 2)
          const tightH = Math.max(80, petH + PET_EDGE_PAD * 2)
          const localX = Math.round((tightW - petW) / 2)
          const localY = Math.round((tightH - petH) / 2)
          drag.width = tightW
          drag.height = tightH
          drag.petRect = { x: localX, y: localY, width: petW, height: petH }
          setPetLocal({ x: localX, y: localY })
        }
      }

      drag.moved = true
    }

    if (!drag.moved) {
      return
    }

    const screen = readScreenArea()
    const petTargetX = Math.round(e.screenX - drag.petGrabOffX)
    // Clamp Y to the display's workArea (excluding the Windows taskbar) so dragging
    // the cursor onto the taskbar lets the pet slide smoothly along the border right
    // above the taskbar instead of entering the taskbar or freezing.
    const petTargetY = Math.round(
      Math.max(screen.availTop, Math.min(e.screenY - drag.petGrabOffY, screen.availTop + screen.availHeight - petH))
    )
    petScreenRef.current = { x: petTargetX, y: petTargetY }

    // Never clamp X to `window.screen` in the renderer during drag — that lets the
    // pet glide freely across side-by-side monitors while staying above the taskbar.
    window.hermesDesktop?.petOverlay?.setBounds({
      height: drag.height,
      petRect: drag.petRect,
      width: drag.width,
      x: Math.round(petTargetX - drag.petRect.x),
      y: Math.round(petTargetY - drag.petRect.y)
    })
  }

  const onPetPointerUp = (e: React.PointerEvent) => {
    const drag = dragRef.current
    dragRef.current = null
    setIsDragging(false)
    ;(e.target as Element).releasePointerCapture?.(e.pointerId)

    if (!drag) {
      return
    }

    if (drag.moved) {
      const screen = readScreenArea()
      const petTargetX = Math.round(e.screenX - drag.petGrabOffX)
      const petTargetY = Math.round(
        Math.max(screen.availTop, Math.min(e.screenY - drag.petGrabOffY, screen.availTop + screen.availHeight - petH))
      )
      petScreenRef.current = { x: petTargetX, y: petTargetY }

      if (companion.chatOpenRef.current || hasVisibleBubble) {
        layoutAtPet(petTargetX, petTargetY, false)
      } else {
        window.hermesDesktop?.petOverlay?.control({
          bounds: {
            height: drag.height,
            petRect: drag.petRect,
            width: drag.width,
            x: Math.round(petTargetX - drag.petRect.x),
            y: Math.round(petTargetY - drag.petRect.y)
          },
          type: 'bounds'
        })
      }

      // Trigger gravity fall if dropped in mid-air while roaming is enabled,
      // even when the chatbox or a bubble is open (it follows the pet down).
      if (roamMode !== 'off') {
        setDropPending(true)
      }

      return
    }

    companion.recordPetClick()
  }

  const openApp = () => {
    setUnread(false)
    window.hermesDesktop?.petOverlay?.control({ type: 'open-app' })
  }

  const onScale = useCallback((next: number, anchor: PetZoomAnchor) => {
    zoomAnchorRef.current = anchor
    setPetInfo({ ...$petInfo.get(), scale: next })
    window.hermesDesktop?.petOverlay?.control({ scale: next, type: 'scale' })
  }, [])

  usePetZoomGesture(petRef, onScale, Boolean(info.enabled && info.spritesheetBase64))

  // Resize the transparent OS overlay window tightly to the pet sprite when idle,
  // and expand only when a bubble or chat panel is visible — ALWAYS pinning the pet
  // at its exact `(petScreenX, petScreenY)` screen coordinates (0px movement!).
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (!info.enabled || !info.spritesheetBase64) {
      return
    }

    const curW = window.outerWidth
    const curH = window.outerHeight
    const screen = readScreenArea()
    const anchor = zoomAnchorRef.current
    zoomAnchorRef.current = null

    if (!petScreenRef.current) {
      const livePetRect = measurePetRect()
      petScreenRef.current = {
        x: Math.round(window.screenX + livePetRect.x),
        y: Math.round(window.screenY + livePetRect.y)
      }
    }

    const petScreenX = petScreenRef.current.x
    const petScreenY = petScreenRef.current.y

    if (!chatOpen && !hasVisibleBubble) {
      const width = Math.max(80, petW + PET_EDGE_PAD * 2)
      const height = Math.max(80, petH + PET_EDGE_PAD * 2)
      const rawX = Math.round(petScreenX - (width - petW) / 2)
      const rawY = Math.round(petScreenY - (height - petH) / 2)
      const x = Math.max(screen.availLeft, Math.min(rawX, screen.availLeft + screen.availWidth - width))
      const y = Math.max(screen.availTop, Math.min(rawY, screen.availTop + screen.availHeight - height))
      const localX = Math.round(Math.max(0, Math.min(petScreenX - x, width - petW)))
      const localY = Math.round(Math.max(0, Math.min(petScreenY - y, height - petH)))

      setPetLocal({ x: localX, y: localY })

      if (width === curW && height === curH && !anchor) {
        return
      }

      const bounds = {
        width,
        height,
        x,
        y,
        petRect: { x: localX, y: localY, width: petW, height: petH }
      }

      window.hermesDesktop?.petOverlay?.setBounds(bounds)
      window.hermesDesktop?.petOverlay?.control({ bounds, type: 'bounds' })

      return
    }

    const boxW = chatOpen ? (companion.chatExpanded ? EXPANDED_PANEL_W : COMPACT_PANEL_W) : companion.bubbleSize.w
    const boxH = chatOpen ? (companion.chatExpanded ? EXPANDED_PANEL_H : COMPACT_PANEL_H) : companion.bubbleSize.h
    const layout = computeOverlayLayout({
      petScreenX,
      petScreenY,
      petW,
      petH,
      boxW,
      boxH,
      screen,
      gap: PANEL_GAP,
      petEdgePad: PET_EDGE_PAD
    })

    sideRef.current = layout.side
    setSide(layout.side)
    setTailPx(layout.tailPx)
    setPetLocal({ x: layout.petLocalX, y: layout.petLocalY })
    setBoxLocal({ x: layout.boxLocalX, y: layout.boxLocalY })

    const targetBounds = layout.bounds

    if (targetBounds.width === curW && targetBounds.height === curH && !anchor) {
      return
    }

    const bounds = {
      ...targetBounds,
      petRect: { x: layout.petLocalX, y: layout.petLocalY, width: petW, height: petH }
    }

    window.hermesDesktop?.petOverlay?.setBounds(bounds)

    if (!chatOpen) {
      window.hermesDesktop?.petOverlay?.control({ bounds, type: 'bounds' })
    }
  }, [
    chatOpen,
    companion.bubbleSize.h,
    companion.bubbleSize.w,
    companion.chatExpanded,
    hasVisibleBubble,
    info.enabled,
    info.spritesheetBase64,
    info.scale,
    info.frameW,
    info.frameH,
    measurePetRect,
    openSeq,
    petH,
    petW
  ])

  const allowWander = Boolean(!chatOpen && !hasVisibleBubble && !companion.clickExpression)
  const canExplore = Boolean(
    roamMode !== 'off' &&
      info.enabled &&
      info.spritesheetBase64 &&
      !isDragging &&
      atRest &&
      (allowWander || dropPending)
  )

  const handleRoamPushBounds = useCallback(
    (pos: { x: number; y: number }, persist: boolean): boolean => {
      if (!chatOpen && !hasVisibleBubble) {
        return false
      }

      layoutAtPet(pos.x, pos.y, persist)

      return true
    },
    [chatOpen, hasVisibleBubble, layoutAtPet]
  )

  const handleDropSettled = useCallback(() => {
    setDropPending(false)
  }, [])

  const { roamPose, glanceMirror } = useDesktopPetRoam({
    allowWander,
    enabled: canExplore,
    scope: roamMode === 'desktop' ? 'desktop' : 'window',
    petW,
    petH,
    petEdgePad: PET_EDGE_PAD,
    loopMs: info.loopMs ?? 1100,
    onDropSettled: handleDropSettled,
    onPushBounds: handleRoamPushBounds,
    readAreas: readRoamAreas,
    petScreenRef
  })

  if (!info.enabled || !info.spritesheetBase64) {
    return null
  }

  const walk = roamWalkRow(roamDir, info.stateRows)
  // Avatar-agnostic pose: a hop/fall plays the pet's jump state (PetSprite resolves
  // the `jump`/`jumping` aliases per sheet, falling back to idle if a sheet has
  // none); walking uses a dedicated left/right row when the sheet ships one and
  // the in-place `run` state (mirrored) when it doesn't.
  const spriteRow = roamPose === 'jump' ? undefined : walk.row
  const spriteState: PetState | undefined =
    roamPose === 'jump' ? 'jump' : roamDir !== 0 && !walk.row ? 'run' : undefined
  const spriteMirror = roamDir !== 0 ? walk.mirror : Boolean(glanceMirror)

  return (
    <div
      className="pet-px-root"
      data-dragging={isDragging || dropPending ? 'true' : 'false'}
      data-pet-style={petStyle}
      onPointerDown={e => {
        if (companion.chatCue && e.target === e.currentTarget) {
          companion.setChatCue(false)
        }
      }}
      style={{
        background: 'transparent',
        height: '100vh',
        position: 'relative',
        width: '100vw'
      }}
    >
      {chatOpen && (
        <PetChatPanel
          chatDraft={companion.chatDraft}
          chatExpanded={companion.chatExpanded}
          chatMessages={chatMessages}
          greeting={companion.greeting}
          inlineError={companion.inlineError}
          inputRef={companion.chatInputRef}
          onChatDraftChange={companion.setChatDraft}
          onClose={handleCloseChat}
          onMinimize={handleMinimizeChat}
          onSend={companion.sendChat}
          onToggleExpand={companion.toggleExpand}
          optimisticUserText={companion.optimisticUserText}
          panelAnim={companion.panelAnim}
          petName={petName}
          petPending={companion.petPending}
          petStyle={petStyle}
          side={side}
          style={{
            left: boxLocal.x,
            position: 'absolute',
            top: boxLocal.y
          }}
          tailPx={tailPx}
          threadRef={companion.threadRef}
        />
      )}

      {!chatOpen && hasVisibleBubble && (
        <div
          className="pet-px-bubble-slot"
          ref={bubbleSlotRef}
          style={
            side === 'above'
              ? {
                  bottom: `calc(100% - ${Math.max(0, petLocal.y - PANEL_GAP)}px)`,
                  left: petLocal.x + petW / 2,
                  position: 'absolute',
                  transform: 'translateX(-50%)'
                }
              : side === 'below'
                ? {
                    left: petLocal.x + petW / 2,
                    position: 'absolute',
                    top: petLocal.y + petH + PANEL_GAP,
                    transform: 'translateX(-50%)'
                  }
                : side === 'left'
                  ? {
                      position: 'absolute',
                      right: `calc(100% - ${Math.max(0, petLocal.x - PANEL_GAP)}px)`,
                      top: petLocal.y + petH / 2,
                      transform: 'translateY(-50%)'
                    }
                  : {
                      left: petLocal.x + petW + PANEL_GAP,
                      position: 'absolute',
                      top: petLocal.y + petH / 2,
                      transform: 'translateY(-50%)'
                    }
          }
        >
          <PetBubble
            chatCue={companion.chatCue}
            chatCueMode={companion.clickExpression}
            exclaim={companion.hasUnreadAnswer}
            onChatCueClick={companion.openChatFromBubble}
            onChatCueHoverChange={companion.setChatCueHovered}
            onExclaimClick={companion.openChatFromBubble}
            onThinkingClick={companion.openChatFromBubble}
            petStyle={petStyle}
            side={side}
            thinking={companion.petPending}
          />
        </div>
      )}

      <div
        onDoubleClick={e => {
          e.preventDefault()
          e.stopPropagation()
        }}
        onPointerDown={onPetPointerDown}
        onPointerMove={onPetPointerMove}
        onPointerUp={onPetPointerUp}
        ref={petRef}
        style={{
          alignItems: 'center',
          cursor: 'grab',
          display: 'flex',
          flexDirection: 'column',
          left: petLocal.x,
          position: 'absolute',
          top: petLocal.y,
          touchAction: 'none',
          userSelect: 'none'
        }}
      >
        <div
          className={
            companion.clickExpression === 'dizzy'
              ? 'pet-anim-dizzy'
              : companion.clickExpression === 'attention'
                ? 'pet-anim-perk'
                : companion.petHopSeq > 0
                  ? 'pet-anim-hop'
                  : undefined
          }
          style={{
            lineHeight: 0,
            position: 'relative',
            transform: spriteMirror ? 'scaleX(-1)' : undefined
          }}
        >
          <PetSprite info={info} pauseWhenUnfocused={false} rowOverride={spriteRow} stateOverride={spriteState} />

          <PetClickEffects expression={chatOpen ? null : companion.clickExpression} />

          <PetHeartField petH={petH} petW={petW} />

          {unread && (
            <button
              aria-label="Open in Hermes"
              onClick={openApp}
              onPointerDown={e => e.stopPropagation()}
              onPointerUp={e => e.stopPropagation()}
              style={{
                alignItems: 'center',
                background: 'var(--ui-bg-elevated)',
                border: '1px solid var(--ui-stroke-secondary)',
                borderRadius: 999,
                boxShadow: '0 4px 14px rgba(0,0,0,0.22)',
                color: 'var(--foreground)',
                cursor: 'pointer',
                display: 'inline-flex',
                height: 24,
                justifyContent: 'center',
                padding: 0,
                position: 'absolute',
                right: 0,
                top: 0,
                width: 24
              }}
              type="button"
            >
              <Mail style={{ height: 13, width: 13 }} />
            </button>
          )}
        </div>
      </div>
    </div>
  )
}
