import { useStore } from '@nanostores/react'
import { atom } from 'nanostores'
import {
  type ComponentType,
  type CSSProperties,
  lazy,
  Suspense,
  useEffect,
  useLayoutEffect,
  useRef,
  useState
} from 'react'

import { isElementInHiddenPane, PANE_HIDDEN_ATTR } from '@/components/pane-shell/pane-visibility'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { markRightPanePerf } from '@/debug/right-pane-events'
import { browserUiScale } from '@/lib/browser-zoom'
import { createRendererLoopPauseController } from '@/lib/renderer-loop-pause'
import { $paneStates } from '@/store/panes'

import { $terminalTakeover } from '../store'

import { ensureTerminal } from './terminals'
import type { TerminalWorkspace } from './workspace'

interface WorkspaceModule {
  TerminalWorkspace: typeof TerminalWorkspace
}

type WorkspaceComponent = ComponentType<{ onAddSelectionToChat: (text: string, label?: string) => void }>

let workspaceModule: WorkspaceModule | null = null
let workspaceLoad: Promise<WorkspaceModule> | null = null

function loadTerminalWorkspace(): Promise<WorkspaceModule> {
  workspaceLoad ??= import('./workspace').then(mod => (workspaceModule = mod))

  return workspaceLoad
}

const LazyTerminalWorkspace = lazy(async () => ({ default: (await loadTerminalWorkspace()).TerminalWorkspace }))

/** Fetch the workspace chunk once the window is idle after boot. It stays out of the startup
 *  bundle, and a first reveal after this has run mounts xterm in its own commit instead of
 *  suspending on the chunk. */
export function scheduleTerminalWorkspacePreload(): void {
  const run = () => void loadTerminalWorkspace()

  if (typeof window.requestIdleCallback === 'function') {
    window.requestIdleCallback(run, { timeout: 5000 })
  } else {
    window.setTimeout(run, 2000)
  }
}

/** Mounted when the terminal first opens. The component is chosen once: the preloaded module
 *  renders in this commit, and a reveal that beats the preload suspends on the chunk. */
function WorkspaceHost({ onAddSelectionToChat }: { onAddSelectionToChat: (text: string, label?: string) => void }) {
  const [Workspace] = useState<WorkspaceComponent>(() => workspaceModule?.TerminalWorkspace ?? LazyTerminalWorkspace)

  return (
    <Suspense fallback={null}>
      <Workspace onAddSelectionToChat={onAddSelectionToChat} />
    </Suspense>
  )
}

/**
 * One xterm Terminal mounted at the layout root and CSS-overlayed onto
 * whichever `<TerminalSlot />` is active. Moving the host DOM detaches xterm's
 * WebGL renderer (it observes its own attachment) and resets the screen, so
 * the host stays put and we chase the slot's bounding rect with position:fixed.
 */

const $slot = atom<HTMLElement | null>(null)

const SLOT_CLASS = 'relative flex min-h-0 min-w-0 flex-1 flex-col'

export function TerminalSlot({ className = SLOT_CLASS }: { className?: string }) {
  const ref = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const el = ref.current

    if (!el) {
      return
    }

    $slot.set(el)

    return () => {
      if ($slot.get() === el) {
        $slot.set(null)
      }
    }
  }, [])

  return <div className={className} data-terminal-slot="" ref={ref} />
}

interface PersistentTerminalProps {
  onAddSelectionToChat: (text: string, label?: string) => void
}

interface Rect {
  hidden: boolean
  top: number
  left: number
  width: number
  height: number
}

const sameRect = (a: Rect | null, b: Rect) =>
  !!a && a.hidden === b.hidden && a.top === b.top && a.left === b.left && a.width === b.width && a.height === b.height

export function PersistentTerminal({ onAddSelectionToChat }: PersistentTerminalProps) {
  const boot = (window as Window & { __TERMINAL_BOOT__?: Record<string, number> }).__TERMINAL_BOOT__

  if (boot?.mounted !== undefined && boot.shell === undefined) {
    boot.shell = performance.now()
  }

  const slot = useStore($slot)
  const terminalTakeover = useStore($terminalTakeover)
  const [rect, setRect] = useState<Rect | null>(null)
  const [ready, setReady] = useState(false)

  // VS Code parity: once the pane has ever been opened, keep the terminals
  // mounted — and their shells alive — even while hidden. Hiding the pane just
  // collapses the slot, so the overlay below goes invisible; nothing is torn
  // down. Only an explicit per-tab close kills a PTY. Re-opening re-ensures one
  // terminal exists (covers having closed the last tab).
  const [mounted, setMounted] = useState(false)

  useEffect(() => {
    if (terminalTakeover && ready) {
      const boot = ((window as Window & { __TERMINAL_BOOT__?: Record<string, number> }).__TERMINAL_BOOT__ ??= {})

      if (boot.mounted === undefined) {
        boot.mounted = performance.now()
      }

      setMounted(true)
      ensureTerminal()
    }
  }, [terminalTakeover, ready])

  useLayoutEffect(() => {
    if (!slot) {
      setRect(null)

      return
    }

    let prev: Rect | null = null
    let frame = 0
    let stopped = false
    let pendingReason = 'initial'
    let pauseController: ReturnType<typeof createRendererLoopPauseController> | null = null

    const rendererPaused = () => pauseController?.isPaused() ?? document.visibilityState === 'hidden'

    const cancelFrame = () => {
      if (frame !== 0) {
        window.cancelAnimationFrame(frame)
        frame = 0
      }
    }

    // Visibility is CORRECTNESS, not perf. The rect chase below forces layout,
    // so it stays gated on the renderer pause — but `hidden` is a cheap
    // attribute walk, and skipping it while paused strands the overlay over a
    // tab the user has already switched away from: the terminal keeps covering
    // the chat, opaque and pointer-interactive, until something refocuses the
    // window. Sample it on every wake, paused or not.
    const syncHidden = () => {
      const hidden = isElementInHiddenPane(slot)

      if (prev && prev.hidden !== hidden) {
        prev = { ...prev, hidden }
        setRect(prev)
      }
    }

    const measure = (reason: string): boolean => {
      // The overlay is visibility:hidden while the terminal is closed. Reading
      // the slot's box on a chat-tab switch flushed the transcript layout for
      // a position nothing on screen was using.
      if (!$terminalTakeover.get()) {
        syncHidden()

        return false
      }

      if (rendererPaused()) {
        syncHidden()

        return false
      }

      markRightPanePerf('terminal-measure', reason)
      const r = slot.getBoundingClientRect()
      const scale = browserUiScale(slot, r)
      // floor top/left + ceil right/bottom in layout (CSS) px: overlay always
      // covers the slot's full pixel footprint without double-scaling under
      // Webapp CSS zoom. A tiny epsilon absorbs IEEE-754 division jitter
      // (e.g. 110 / 1.1 = 99.99999999999999) while keeping half-pixel coverage.
      const eps = 1e-4
      const top = Math.floor(r.top / scale + eps)
      const left = Math.floor(r.left / scale + eps)

      // Inactive keep-alive panes deliberately retain the same rect as the
      // foreground pane, so visibility must be sampled independently.
      const next: Rect = {
        hidden: isElementInHiddenPane(slot),
        top,
        left,
        width: Math.max(0, Math.ceil(r.right / scale - eps) - left),
        height: Math.max(0, Math.ceil(r.bottom / scale - eps) - top)
      }

      if (!sameRect(prev, next)) {
        prev = next
        setRect(next)

        if (next.width > 0 && next.height > 0) {
          setReady(true)

          // Same update as the rect. Waiting for the passive effect to set
          // mounted left the shell out of this commit for several hundred
          // milliseconds on the first reveal.
          if ($terminalTakeover.get()) {
            setMounted(true)
            ensureTerminal()
          }
        }

        return true
      }

      return false
    }

    const scheduleMeasure = (reason = 'unknown') => {
      if (stopped) {
        return
      }

      // Paused: no frame is coming (and none is wanted — the rect chase is the
      // expensive half). Still settle visibility synchronously so a tab switch
      // while the window is unfocused can't leave the overlay stranded.
      if (rendererPaused()) {
        syncHidden()

        return
      }

      if (frame !== 0) {
        // A zoom that lands behind a queued frame keeps its settle pass below.
        if (reason === 'zoom') {
          pendingReason = reason
        }

        return
      }

      pendingReason = reason
      frame = window.requestAnimationFrame(() => {
        frame = 0
        const reason = pendingReason

        // Blink lags `currentCSSZoom` and `getBoundingClientRect()` by one
        // frame after `documentElement.style.zoom` changes, so a zoom trigger
        // always takes a settle pass even when the first frame matches `prev`.
        if (measure(reason) || reason === 'zoom') {
          scheduleMeasure('settle')
        }
      })
    }

    const handleVisibilityChange = () => {
      if (rendererPaused()) {
        cancelFrame()
        syncHidden()

        return
      }

      scheduleMeasure('visibility')
    }

    const observer =
      typeof ResizeObserver === 'undefined'
        ? null
        : new ResizeObserver(() => {
            scheduleMeasure('resize-observer')
          })

    const positionObserver =
      typeof MutationObserver === 'undefined'
        ? null
        : new MutationObserver(() => {
            scheduleMeasure('ancestor-mutation')
          })

    pauseController = createRendererLoopPauseController(handleVisibilityChange, { pauseWhenUnfocused: true })

    const unsubscribeTakeover = $terminalTakeover.listen(open => {
      if (!open) {
        cancelFrame()
        syncHidden()

        return
      }

      cancelFrame()

      if (measure('takeover')) {
        scheduleMeasure('settle')
      }
    })

    if (measure('initial')) {
      scheduleMeasure('settle')
    }

    observer?.observe(slot)

    const handleScroll = () => scheduleMeasure('scroll')
    const scrollTargets: Array<HTMLElement | Window> = [window]
    window.addEventListener('scroll', handleScroll)

    for (let node: HTMLElement | null = slot; node; node = node.parentElement) {
      positionObserver?.observe(node, {
        attributeFilter: ['class', 'style', 'hidden', 'aria-hidden', 'data-state', PANE_HIDDEN_ATTR],
        attributes: true,
        childList: true,
        subtree: false
      })
      // Scroll does not bubble. Listen only on the slot's own ancestor chain,
      // so a transcript/file-tree/xterm viewport scroll elsewhere cannot wake
      // terminal positioning.
      node.addEventListener('scroll', handleScroll)
      scrollTargets.push(node)
    }

    // Nested layout-tree and pane-state commits can move the slot without
    // changing its own size. Subscribe to the actual layout authorities instead
    // of observing every descendant mutation under every ancestor (chat stream
    // and file-tree updates are unrelated and used to wake this tracker).
    const unsubscribeLayout = $layoutTree.listen(() => scheduleMeasure('layout-tree'))
    const unsubscribePanes = $paneStates.listen(() => scheduleMeasure('pane-state'))
    const unsubscribeZoom = window.hermesDesktop?.zoom?.onChanged?.(() => scheduleMeasure('zoom'))

    const handleResize = () => scheduleMeasure('window-resize')

    window.addEventListener('resize', handleResize)

    return () => {
      stopped = true
      cancelFrame()
      observer?.disconnect()
      positionObserver?.disconnect()
      unsubscribeLayout()
      unsubscribePanes()
      unsubscribeZoom?.()
      unsubscribeTakeover()
      window.removeEventListener('resize', handleResize)
      scrollTargets.forEach(target => target.removeEventListener('scroll', handleScroll))
      pauseController?.dispose()
    }
  }, [slot])

  const visible = Boolean(terminalTakeover && rect && !rect.hidden && rect.width > 0 && rect.height > 0)

  const style: CSSProperties = {
    position: 'fixed',
    top: rect?.top ?? 0,
    left: rect?.left ?? 0,
    width: rect?.width ?? 0,
    height: rect?.height ?? 0,
    display: 'flex',
    flexDirection: 'column',
    visibility: visible ? 'visible' : 'hidden',
    // Electron may keep xterm's WebGL canvas visually composited after an
    // ancestor becomes visibility:hidden. Opacity clears that compositor layer
    // while preserving the mounted DOM, terminal dimensions, and live PTY.
    opacity: visible ? 1 : 0,
    pointerEvents: visible ? 'auto' : 'none',
    zIndex: 4,
    // Match the live skin surface so the header strip (transparent) and body
    // read as one cohesive pane instead of revealing a near-black slab behind.
    backgroundColor: 'var(--ui-terminal-surface-background)',
    contain: 'layout size paint'
  }

  // Defer the FIRST mount until the pane is open and the slot has real dims —
  // booting xterm/node-pty at 0×0 starts the shell at 80×24 and spawns a visible
  // conhost on Windows. After that `mounted` latches: shells persist while hidden.
  return (
    <div aria-hidden={!visible} data-persistent-terminal="" inert={!visible} style={style}>
      {mounted && <WorkspaceHost onAddSelectionToChat={onAddSelectionToChat} />}
    </div>
  )
}
