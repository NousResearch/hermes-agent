import { FitAddon } from '@xterm/addon-fit'
import { SerializeAddon } from '@xterm/addon-serialize'
import { Unicode11Addon } from '@xterm/addon-unicode11'
import { WebglAddon } from '@xterm/addon-webgl'
import { Terminal } from '@xterm/xterm'
import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { CSSProperties } from 'react'

import { fileSelectionOwnsChord } from '@/app/chat/composer/selection-chord'
import { triggerHaptic } from '@/lib/haptics'
import { isComposerChord } from '@/lib/keybinds/chords'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { $previewTarget } from '@/store/preview'
import { useTheme } from '@/themes/context'

import { $terminalInjection, $terminalTakeover } from '../store'

import { observeActiveTerminalResize } from './active-resize'
import { makeTerminalReader, registerTerminalReader } from './buffer'
import { mirrorSelection } from './clipboard'
import { trackTerminalCwd } from './cwd-tracking'
import { registerTerminalFileLinks } from './file-links'
import { terminalFocusHeld } from './focus-hold'
import { terminalLinkHandler, terminalWebLinksAddon } from './links'
import { PTY_TERMINAL_LINE_OPTIONS } from './pty-output'
import { terminalApiFor, unavailableTerminalApi } from './remote-terminal-api'
import { createReviveHistory } from './revive-history'
import { createBootGapFilter } from './revive-snapshot'
import {
  resolveSurfaceColor,
  shouldOwnAddSelectionShortcut,
  terminalSelectionAnchor,
  terminalSelectionLabel,
  terminalTheme
} from './selection'
import { createSnapshotPersister } from './snapshot-persister'
import { useTerminalApiStage } from './terminal-api-stage'
import { bindTerminalDrop } from './terminal-drop'
import { prepareTerminalFontFamily, scaledTerminalFontSize } from './terminal-font'
import { defaultTerminalGateway, runsElsewhere, terminalGatewayOf } from './terminal-gateway'
import { bindTerminalActivity, bindTerminalClipboard } from './terminal-input-bindings'
import { createSessionAttemptController } from './terminal-session-attempt'
import type { TerminalStatus } from './terminal-session-attempt'
import { $terminals, redrawAllTerminals, registerWebglRefresh } from './terminals'
import { useTerminalFontController } from './use-terminal-font'

// ⌘/Ctrl+L is a global shortcut, so a text selection in the file preview pane
// lands in this handler with no xterm selection. Label those with the previewed
// file's name instead of the shell, so the composer ref reads as a file quote
// rather than a bogus "zsh:N lines".
function previewSelectionLabel(): string {
  const target = $previewTarget.get()
  const source = target?.path || target?.url || ''

  return source.split(/[\\/]/).filter(Boolean).pop() || target?.label?.trim() || ''
}

interface UseTerminalSessionOptions {
  /** Renderer-side terminal id (the tab handle), used to key the agent reader. */
  id: string
  cwd: string
  /** Only the active tab is visible, owns the agent reader, and runs injections. */
  active: boolean
  onAddSelectionToChat: (text: string, label?: string) => void
  /** Last observed shell cwd from the previous session; the fresh PTY starts
   *  here (falling back to `cwd`) so a prior `cd` survives a relaunch. */
  restoreCwd?: string
  /** Serialized scrollback from the previous session, replayed once on mount. */
  reviveBuffer?: string
  /** Reports the resolved shell name once the PTY is live (for the tab label). */
  onShell?: (shell: string) => void
}

// Bind the palette to the live skin surface so the terminal blends with the app
// (and the contrast clamp has a real background to work against).
function withSurface(theme: ReturnType<typeof terminalTheme>) {
  const surface = resolveSurfaceColor(theme.background ?? '#ffffff')

  return { ...theme, background: surface, cursorAccent: surface }
}

export function useTerminalSession({
  id,
  cwd,
  active,
  onAddSelectionToChat,
  restoreCwd,
  reviveBuffer,
  onShell
}: UseTerminalSessionOptions) {
  const bootMark = (window as Window & { __TERMINAL_BOOT__?: Record<string, number> }).__TERMINAL_BOOT__

  if (bootMark && bootMark.hook === undefined) {
    bootMark.hook = performance.now()
  }

  const apiStage = useTerminalApiStage(id)

  // Key off renderedMode (the painted surface type), not resolvedMode (the
  // clicked switch) — a skin can keep a light surface in "dark" mode, and we
  // must match the surface or the ANSI palette inverts against it. themeName
  // re-resolves the canvas surface on skin switches (same mode, new tint).
  const { renderedMode, theme, themeName } = useTheme()
  // Adopt the skin's ANSI palette when it ships one (imported VS Code themes do),
  // matched to the painted variant; built-in skins carry none, so the terminal
  // keeps its VS Code defaults. withSurface still owns the background, so this
  // never touches transparency.
  const ansiPalette = renderedMode === 'dark' ? (theme.darkTerminal ?? theme.terminal) : theme.terminal
  const activeTheme = useMemo(() => terminalTheme(renderedMode, ansiPalette), [renderedMode, ansiPalette])
  const initialThemeRef = useRef(activeTheme)
  const hostRef = useRef<HTMLDivElement | null>(null)
  const termRef = useRef<Terminal | null>(null)
  const webglRef = useRef<WebglAddon | null>(null)
  const sessionIdRef = useRef<string | null>(null)
  const terminalApiRef = useRef<Window['hermesDesktop']['terminal'] | undefined>(undefined)
  // Snapshot the revive buffer once: live snapshots feed updateTerminalReviveBuffer
  // and would otherwise re-arm replay on every store-driven re-render.
  const initialReviveBufferRef = useRef(reviveBuffer)
  // The cwd to boot the fresh PTY in — the last dir the prior session observed
  // (survives a `cd`), captured once so store-driven re-renders don't move it.
  const initialRestoreCwdRef = useRef(restoreCwd)
  // Latest cwd seen this session; de-dupes redundant store writes.
  const lastObservedCwdRef = useRef<string | null>(null)
  // Whether the user ever fed input into this session (keystrokes, paste,
  // drag-and-drop paths, or an injected command). Gates idle-buffer handling in
  // persistSnapshot so an untouched tab never re-saves an accumulating snapshot.
  const hasSessionActivityRef = useRef(false)
  const shellNameRef = useRef('shell')
  const selectionLabelRef = useRef('')
  const selectionRef = useRef('')
  const onAddSelectionToChatRef = useRef(onAddSelectionToChat)
  const onShellRef = useRef(onShell)
  // Re-fit on activation: a tab hidden via display:none has a 0×0 host, so its
  // last fit is stale by the time it's shown again.
  const fitRef = useRef<(() => void) | null>(null)
  // Start-or-fit for a box change. Inactive tabs never observe their box; the
  // one active tab (and activation itself) drives this.
  const resizeRef = useRef<(() => void) | null>(null)
  // The deferred WebGL attach lives inside the mount effect. A reveal that
  // hides the pane before that frame runs has to resume it from here.
  const scheduleWebglRef = useRef<(() => void) | null>(null)
  const webglPendingRef = useRef(false)
  const activeRef = useRef(active)

  useLayoutEffect(() => {
    activeRef.current = active

    if (active && webglPendingRef.current) {
      scheduleWebglRef.current?.()
    }
  }, [active])

  // Only the visible tab observes its own box. A ResizeObserver per mounted tab
  // meant a four-tab strip ran four FitAddons and sent four SIGWINCHes to four
  // PTYs for every sash or window drag — the background shells had no reason to
  // refit and their grids are refitted when they are fronted. The helper absorbs
  // the observer's initial delivery (activation fits the current box) and
  // coalesces later bursts to one fit per frame.
  useEffect(() => {
    const host = hostRef.current

    if (!active || !host) {
      return
    }

    return observeActiveTerminalResize(host, {
      // Activation *is* the first resize, and the helper already runs it on
      // the activation frame. Calling back directly (instead of a scheduler)
      // is what keeps that fit on frame 1 and inside the helper's cancellation
      // when the tab is switched away before the frame runs.
      fitOnActivate: false,
      onActivate: () => resizeRef.current?.(),
      onFit: () => resizeRef.current?.()
    })
  }, [active])

  const { latestFontFamilyRef, mountedRef } = useTerminalFontController({ fitRef, termRef, webglRef })
  const [status, setStatus] = useState<TerminalStatus>('starting')
  const [selection, setSelection] = useState('')
  const [selectionStyle, setSelectionStyle] = useState<CSSProperties | null>(null)
  const [shellName, setShellName] = useState('shell')

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    onAddSelectionToChatRef.current = onAddSelectionToChat
    onShellRef.current = onShell
  }, [onAddSelectionToChat, onShell])

  // Live selection at call time. A redraw-heavy TUI (spinners, clocks) outruns
  // onSelectionChange, so trust xterm directly — fall back to the native
  // selection — rather than the cached ref / React state.
  const readSelection = useCallback(
    () => termRef.current?.getSelection() || window.getSelection()?.toString() || '',
    []
  )

  const addSelectionToChat = useCallback(() => {
    const termSelection = (termRef.current?.getSelection() || selectionRef.current).trim()
    const selectedText = termSelection || window.getSelection()?.toString() || ''
    const trimmed = selectedText.trim()

    if (!trimmed) {
      return
    }

    // Terminal selection → shell-anchored label; anything else came from the
    // preview pane sharing this global shortcut → label it with the file.
    const label = termSelection
      ? selectionLabelRef.current ||
        (termRef.current ? terminalSelectionLabel(termRef.current, shellNameRef.current, selectedText) : 'selection')
      : previewSelectionLabel() || 'selection'

    onAddSelectionToChatRef.current(trimmed, label)
    termRef.current?.clearSelection()
    selectionRef.current = ''
    selectionLabelRef.current = ''
    setSelection('')
    setSelectionStyle(null)
    triggerHaptic('selection')
  }, [])

  // Only the active tab owns the global ⌘/Ctrl+L listener. Every open tab
  // stays mounted, so registering the capture handler on every session
  // fired N identical add-selection calls for a single keypress (#76116).
  // Still do not gate on React selection state — TUI redraw races can
  // clear that while xterm / window still have live text.
  // Only swallow ⌘/Ctrl+L when there's text to send; otherwise it must
  // reach the shell as clear-screen.
  useEffect(() => {
    if (!active) {
      return
    }

    const onKeyDown = (event: KeyboardEvent) => {
      // A file on screen sends its own selection, as lines.
      if (!isComposerChord(event) || event.defaultPrevented || fileSelectionOwnsChord()) {
        return
      }

      const hasSelection = Boolean(readSelection().trim())

      if (!shouldOwnAddSelectionShortcut(event, { active: true, hasSelection })) {
        return
      }

      event.preventDefault()
      event.stopPropagation()
      addSelectionToChat()
    }

    window.addEventListener('keydown', onKeyDown, { capture: true })

    return () => window.removeEventListener('keydown', onKeyDown, { capture: true })
  }, [active, addSelectionToChat, readSelection])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const host = hostRef.current

    // A remote tab binds nothing until the connection list says what its machine is.
    if (apiStage === 'pending') {
      setStatus('starting')

      return
    }

    // The tab's machine picks the API: a URL or Cloud gateway's host terminal, else Electron's PTYs.
    const tab = $terminals.get().find(entry => entry.id === id)
    const gateway = terminalGatewayOf(tab) ?? defaultTerminalGateway()

    const terminalApi =
      apiStage === 'unresolved' && gateway
        ? unavailableTerminalApi('unresolved', gateway.connectionId)
        : terminalApiFor(gateway, $connectionsRegistry.get())

    terminalApiRef.current = terminalApi

    if (!host || !terminalApi) {
      setStatus('closed')

      return
    }

    const boot = (window as Window & { __TERMINAL_BOOT__?: Record<string, number> }).__TERMINAL_BOOT__

    if (boot && boot.session === undefined) {
      boot.session = performance.now()
    }

    let disposed = false
    const cleanup: Array<() => void> = []
    let lastSentSize: { cols: number; rows: number } | null = null

    const term = new Terminal({
      allowProposedApi: true,
      // ⌥-drag is our force-selection gesture (below), and xterm's default
      // alt-click-moves-cursor claims the same click, emitting one cursor
      // left/right escape per column of travel — shells that don't consume them
      // echo the raw `^[[D` burst into the buffer. One gesture, one meaning.
      altClickMovesCursor: false,
      // Opaque canvas = WebGL's crisp fast-path. allowTransparency instead bakes
      // glyphs as grayscale-alpha for compositing over a see-through canvas, which
      // reads soft on every platform; VS Code keeps it off and our surface
      // (--ui-bg-chrome) is opaque anyway, so withSurface paints it solid.
      allowTransparency: false,
      ...PTY_TERMINAL_LINE_OPTIONS,
      cursorBlink: true,
      fontFamily: latestFontFamilyRef.current,
      fontSize: scaledTerminalFontSize(),
      // VS Code's terminal renders 'normal'/'bold' (400/700); we were using Medium
      // (500) as the base, which reads a touch heavy at this size.
      fontWeight: 'normal',
      fontWeightBold: 'bold',
      letterSpacing: 0,
      lineHeight: 1.12,
      // OSC 8 hyperlinks (gh, cargo, npm, ls --hyperlink) activate through this
      // handler; without it xterm shows a raw confirm() and then a window.open
      // Electron denies.
      linkHandler: terminalLinkHandler(gateway ?? null),
      // Full-screen TUIs (hermes --tui, vim) grab the mouse, so a plain drag
      // can't select — ⌥-drag (macOS) / Shift-drag (else) forces a native
      // selection over mouse-mode apps, which ⌘/Ctrl+L then sends to chat.
      macOptionClickForcesSelection: true,
      macOptionIsMeta: true,
      // VS Code/Cursor's secret sauce: terminal.integrated.minimumContrastRatio
      // defaults to 4.5 there. xterm defaults to 1 (off), which paints the raw
      // saturated ANSI palette — vivid green/cyan on white reads as candy.
      // Clamping to 4.5:1 darkens/lightens foregrounds against the background
      // at render time, matching the muted ink-like look of their terminal.
      minimumContrastRatio: 4.5,
      scrollback: 1000,
      theme: withSurface(initialThemeRef.current)
    })

    const fit = new FitAddon()
    const serialize = new SerializeAddon()

    termRef.current = term
    term.loadAddon(fit)
    term.loadAddon(serialize)
    term.loadAddon(new Unicode11Addon())
    term.loadAddon(terminalWebLinksAddon(gateway ?? null))
    term.unicode.activeVersion = '11'

    const stripBootGap = createBootGapFilter()

    // Created first because history replay and snapshots read whether its shell
    // is server-persistent; its callbacks only run once start() is called.
    const session = createSessionAttemptController(id, {
      isDisposed: () => disposed,
      isReplayingHistory: () => history.isReplaying(),
      onStarted: started => {
        // Only a start that succeeded: a failed one leaves the harness to time out.
        if (boot && boot.ptyStarted === undefined) {
          boot.ptyStarted = performance.now()
        }

        lastSentSize = { cols: term.cols, rows: term.rows }
        shellNameRef.current = started.shell || 'shell'
        setShellName(started.shell || 'shell')
        onShellRef.current?.(started.shell || 'shell')

        const initial = term.hasSelection() ? term.getSelection() : ''
        selectionRef.current = initial
        selectionLabelRef.current = initial ? terminalSelectionLabel(term, shellNameRef.current, initial) : ''

        // A fresh shell's output links relative paths from its first prompt,
        // once the shell's own cwd is read back (a platform that can't tell,
        // like Windows without OSC 9;9, gets none). The empty write waits for
        // restored history to land first: those rows came from an older shell.
        if (!started.persistent) {
          term.write('', () => void cwdTracker.current())
        }
      },
      resolveCwd: () => lastObservedCwdRef.current || initialRestoreCwdRef.current || cwd,
      restoreHistory: () => history.restore(),
      sessionIdRef,
      setStatus,
      term,
      terminalApi,
      writeOutput: data => {
        const text = stripBootGap(data)

        if (text !== null) {
          term.write(text, snapshots.schedule)
        }
      }
    })

    const initialReviveBuffer = initialReviveBufferRef.current ?? ''
    const history = createReviveHistory(term, initialReviveBuffer, session.isPersistent)

    if (!terminalApi.detach) {
      history.restore()
    }

    // Paths a shell on another machine prints live on that host, not this one.
    const fileLinks = registerTerminalFileLinks(term, {
      // An unknown owner fails closed: no local lookups until the tab's machine is known.
      isLocal: () => {
        const owner = terminalGatewayOf($terminals.get().find(entry => entry.id === id)) ?? gateway

        return Boolean(owner && !runsElsewhere(owner))
      },
      liveCwd: () => cwdTracker.current()
    })

    cleanup.push(fileLinks.dispose)

    const cwdTracker = trackTerminalCwd(id, {
      getSessionId: () => sessionIdRef.current,
      lastObservedCwdRef,
      onChange: fileLinks.noteCwd,
      term,
      terminalApi
    })

    cleanup.push(cwdTracker.dispose)

    const snapshots = createSnapshotPersister(id, {
      hasSessionActivity: () => hasSessionActivityRef.current,
      isDisposed: () => disposed,
      isPersistent: session.isPersistent,
      probeCwd: cwdTracker.probe,
      reviveBuffer: initialReviveBuffer,
      serialize,
      unusedRows: history.unusedRows
    })

    cleanup.push(snapshots.cancel)

    const markActivity = () => {
      hasSessionActivityRef.current = true

      // A key pressed before the shell is there reaches nothing.
      if (sessionIdRef.current) {
        history.settle()
      }
    }

    cleanup.push(
      bindTerminalDrop(host, {
        getSessionId: () => sessionIdRef.current,
        getShellName: () => shellNameRef.current,
        markActivity,
        term
      })
    )

    const fitAndResize = () => {
      if (disposed || !host.isConnected || host.clientWidth <= 0 || host.clientHeight <= 0) {
        return
      }

      try {
        fit.fit()
      } catch {
        return
      }

      const sessionId = sessionIdRef.current

      if (sessionId && (lastSentSize?.cols !== term.cols || lastSentSize?.rows !== term.rows)) {
        lastSentSize = { cols: term.cols, rows: term.rows }
        void terminalApi.resize(sessionId, { cols: term.cols, rows: term.rows })
      }
    }

    fitRef.current = fitAndResize

    // One live id: the outer callback replaces it with the attach id, and
    // dispose cancels whichever is still pending.
    let webglFrame: number | null = null

    const cancelWebglFrame = () => {
      if (webglFrame !== null) {
        window.cancelAnimationFrame(webglFrame)
        webglFrame = null
      }
    }

    let webglPending = false

    const hostHidden = () =>
      host.clientWidth <= 0 || host.clientHeight <= 0 || host.closest('[aria-hidden="true"]') !== null

    // A keep-alive pane revealed at the same size fires no resize and moves
    // neither takeover nor `active`: only its aria-hidden flips. Watch the
    // element hiding the host while an attach waits on it.
    let revealObserver: MutationObserver | null = null

    const stopRevealWatch = () => {
      revealObserver?.disconnect()
      revealObserver = null
    }

    const watchReveal = () => {
      const hider = host.closest('[aria-hidden="true"]')

      if (!hider || revealObserver) {
        return
      }

      revealObserver = new MutationObserver(() => {
        if (hider.getAttribute('aria-hidden') === 'true') {
          return
        }

        stopRevealWatch()

        if (webglPending && webglFrame === null) {
          scheduleWebgl()
        }
      })
      revealObserver.observe(hider, { attributeFilter: ['aria-hidden'] })
    }

    const attachWebgl = () => {
      webglFrame = null

      if (disposed || !host.isConnected || webglRef.current) {
        return
      }

      // A hidden pane would compile shaders into a host the user has already
      // left; that compile was landing on the chat-return frame. A collapsed
      // pane has no box, but the closed terminal overlay keeps its box and
      // hides with visibility/opacity under aria-hidden. Resume on reveal.
      if (!activeRef.current || hostHidden()) {
        webglPending = true
        webglPendingRef.current = true
        watchReveal()

        return
      }

      webglPending = false
      webglPendingRef.current = false
      stopRevealWatch()

      // WebGL matches the dashboard terminal. The DOM renderer paints SGR with
      // CSS classes that mute against our skins, so it is only the first frame.
      // Context creation and shader compile are the long task on first reveal;
      // they run here, after that frame has painted. The canvas is transparent
      // until xterm draws, so the DOM rows stay visible underneath — then a
      // full refresh queues that draw and the viewport is not left black.
      try {
        const webgl = new WebglAddon()
        webgl.onContextLoss(() => {
          webgl.dispose()
          webglRef.current = null

          // The DOM renderer takes over, but the lost WebGL frame can leave
          // the viewport black while the buffer stays intact: force a fit +
          // full-row repaint so the buffered output shows again (#98273).
          try {
            fitAndResize()
            term.refresh(0, term.rows - 1)
          } catch {
            // Best-effort repaint; the next resize repaints anyway.
          }
        })
        term.loadAddon(webgl)
        webglRef.current = webgl
      } catch (err) {
        console.warn('[hermes-terminal] WebGL unavailable; falling back to DOM', err)

        return
      }

      // The grid was fitted on the DOM renderer before the PTY started. Fit
      // again now that the canvas is in the host, and queue the buffer onto it.
      fitAndResize()

      try {
        term.refresh(0, term.rows - 1)
      } catch {
        // Best-effort; the next resize repaints anyway.
      }
    }

    // A single rAF still runs before the paint of the task that opened the
    // terminal, so the compile would land in the same reveal frame as open.
    // The outer frame only schedules; the inner one is the next paint.
    const scheduleWebgl = () => {
      cancelWebglFrame()
      webglFrame = window.requestAnimationFrame(() => {
        webglFrame = null

        if (disposed || !host.isConnected) {
          return
        }

        webglFrame = window.requestAnimationFrame(attachWebgl)
      })
    }

    scheduleWebglRef.current = scheduleWebgl

    // Reopening the closed overlay changes no box, so no resize fires to
    // resume a deferred attach. The double frame lands after aria-hidden lifts.
    cleanup.push(
      $terminalTakeover.listen(open => {
        if (open && webglPending && webglFrame === null) {
          scheduleWebgl()
        }
      })
    )

    // The PTY starts only after the host has a real box. A 0×0 spawn comes up
    // at 80×24 and opens a visible conhost window on Windows. It also waits for
    // term.open: a pane can get its box while the font is still loading, and
    // a shell started then gets xterm's default size and WebGL fails to attach.
    // mount() schedules the start itself.
    let mounted = false
    let shellStarted = false
    let shellWait = 0
    let shellFrame = 0

    const startShell = () => {
      shellFrame = 0

      if (shellStarted || !mounted || disposed || !host.isConnected) {
        return
      }

      if (host.clientWidth <= 0 || host.clientHeight <= 0) {
        if (shellWait++ < 30) {
          shellFrame = window.requestAnimationFrame(startShell)
        }

        return
      }

      shellStarted = true
      fitAndResize()
      void (terminalApi.detach ? Promise.resolve() : history.ready).then(() => {
        if (disposed || !host.isConnected || host.clientWidth <= 0 || host.clientHeight <= 0) {
          shellStarted = false

          return
        }

        session.start()
      })
      scheduleWebgl()
    }

    // Start-or-fit the active tab's box. observeActiveTerminalResize owns the
    // frame and its cancellation, so this does the work NOW: queueing another
    // frame here fitted one frame late and let a stale fit fire after the tab
    // was switched away. Running fit.fit() inside the helper's frame still
    // keeps siblings mid-transition (e.g. the file browser collapsing to 0px)
    // from crashing the WebGL renderer during an atlas rebuild, and only the
    // ACTIVE tab observes its box at all (see observeActiveTerminalResize).
    const resizeNow = () => {
      if (disposed) {
        return
      }

      if (!shellStarted) {
        startShell()
      } else {
        fitAndResize()
      }

      if (webglPending && webglFrame === null && host.clientWidth > 0 && host.clientHeight > 0) {
        scheduleWebgl()
      }
    }

    resizeRef.current = resizeNow

    cleanup.push(() => {
      if (resizeRef.current === resizeNow) {
        resizeRef.current = null
      }
    })

    cleanup.push(bindTerminalActivity(term, host, markActivity))

    const dataDisposable = term.onData(session.input)

    cleanup.push(() => dataDisposable.dispose())

    const selectionDisposable = term.onSelectionChange(() => {
      const next = term.getSelection()
      selectionRef.current = next
      selectionLabelRef.current = next.trim() ? terminalSelectionLabel(term, shellNameRef.current, next) : ''
      // Mirror into xterm's helper textarea so the OS sees a real selection —
      // that's what makes the Edit menu, ⌘C, and right-click Copy work over a
      // canvas that has no DOM selection of its own.
      mirrorSelection(host, next)
      setSelection(next)
      setSelectionStyle(next.trim() ? terminalSelectionAnchor(host) : null)
    })

    cleanup.push(() => selectionDisposable.dispose())

    cleanup.push(bindTerminalClipboard(term, host, markActivity, session.input, () => Boolean(sessionIdRef.current)))

    // Open + fit + start only once webfonts settle. Fitting with fallback metrics
    // picks the wrong row count, the shell boots at that size, then the real font
    // loads -> refit -> SIGWINCH -> the shell reprints its prompt lower, leaving
    // stale blank rows (and a stray selection) above it.
    let mountWatchFrame = 0

    const cancelMountWatch = () => {
      if (mountWatchFrame) {
        window.cancelAnimationFrame(mountWatchFrame)
        mountWatchFrame = 0
      }
    }

    const mount = () => {
      if (disposed || !host.isConnected) {
        return
      }

      term.options.fontSize = scaledTerminalFontSize()

      if (boot && boot.open === undefined) {
        boot.open = performance.now()
      }

      term.open(host)

      if (boot && boot.opened === undefined) {
        boot.opened = performance.now()
      }

      mountedRef.current = true
      mounted = true

      if (!terminalFocusHeld()) {
        term.focus()
      }

      // Join the shared-atlas refresh fan-out before WebGL exists. The getter
      // reads webglRef, so a sibling clear in the gap is a no-op and the DOM
      // rows still refresh (see redrawAllTerminals in terminals.ts).
      cleanup.push(registerWebglRefresh(term, () => webglRef.current))

      shellFrame = window.requestAnimationFrame(startShell)
      cleanup.push(() => window.cancelAnimationFrame(shellFrame))
    }

    if (boot && boot.font === undefined) {
      boot.font = performance.now()
    }

    void prepareTerminalFontFamily(
      () => latestFontFamilyRef.current,
      () => !disposed && host.isConnected
    ).then(fontFamily => {
      if (boot && boot.fontDone === undefined) {
        boot.fontDone = performance.now()
      }

      if (!fontFamily) {
        // The pane shell can render this host before it's connected to the
        // document (inactive keep-alive tab, a remount race, a reload
        // mid-render) — isCurrent() above goes false at an await boundary and
        // this used to return silently: the pane stayed blank forever, with
        // no spawn attempt and no log line (#118004). Poll frames until the
        // host connects, then retry the wait+mount exactly once; a host that
        // never connects (or a dispose before then) stops the watch.
        const watchForHost = () => {
          if (disposed || mounted) {
            return
          }

          if (host.isConnected) {
            void prepareTerminalFontFamily(
              () => latestFontFamilyRef.current,
              () => !disposed && host.isConnected
            ).then(next => {
              if (next && !disposed && !mounted && host.isConnected) {
                term.options.fontFamily = next
                mount()
              }
            })

            return
          }

          mountWatchFrame = window.requestAnimationFrame(watchForHost)
        }

        mountWatchFrame = window.requestAnimationFrame(watchForHost)

        return
      }

      term.options.fontFamily = fontFamily
      mount()
    })

    return () => {
      disposed = true
      mountedRef.current = false
      scheduleWebglRef.current = null
      webglPendingRef.current = false
      cancelMountWatch()
      cancelWebglFrame()
      stopRevealWatch()
      session.release()
      cleanup.forEach(run => run())
      fitRef.current = null

      term.dispose()
      termRef.current = null
      webglRef.current = null
      shellNameRef.current = 'shell'
      selectionRef.current = ''
      selectionLabelRef.current = ''
    }
    // `id` is stable for the instance's life (keyed by tab id), so listing it
    // doesn't re-create the shell — it just satisfies the deps check for the
    // store writes keyed by it.
    // `apiStage` re-runs it once: when the connection list arrives, or the machine is removed.
  }, [addSelectionToChat, apiStage, cwd, id, latestFontFamilyRef, mountedRef])

  useEffect(() => {
    const term = termRef.current

    if (!term) {
      return
    }

    // Re-resolve the surface in a rAF: ThemeProvider's applyTheme repaints the
    // CSS vars in a sibling effect that runs after this one, so reading now
    // would lag a mode behind. By the next frame the vars are current.
    const raf = requestAnimationFrame(() => {
      term.options.theme = withSurface(activeTheme)
      // The WebGL renderer caches glyph colors in a texture atlas, so a
      // light/dark switch leaves already-drawn cells stale until the atlas is
      // cleared. No-op for the DOM fallback. The atlas is shared across every
      // terminal with the same render config, so the clear must fan out to the
      // siblings too (see redrawAllTerminals) or they keep stale glyphs.
      redrawAllTerminals()
    })

    return () => cancelAnimationFrame(raf)
    // `apiStage`: a tab that waited for the connection list creates its terminal later, from the
    // first render's theme; this repaints it with the current one.
  }, [activeTheme, apiStage, themeName])

  // Expose this terminal's buffer to the agent's `read_terminal` tool, keyed by
  // id. The tab selection (setActiveTerminalId) decides which one it reads, so
  // every live terminal stays registered regardless of visibility.
  useEffect(() => {
    if (status !== 'open') {
      return
    }

    const term = termRef.current

    return term ? registerTerminalReader(id, makeTerminalReader(term)) : undefined
  }, [id, status])

  // On (re)activation, a WebGL terminal doesn't paint while hidden, so it comes
  // back showing a stale frame: rebuild the glyph tables and repaint, then take
  // focus. The fit belongs to observeActiveTerminalResize (its activation frame
  // runs the start-or-fit), so this effect must not fit a second time. The glyph
  // tables are shared across every terminal with the same render config, so
  // rebuild ALL of them (see redrawAllTerminals) — refreshing only this one
  // leaves its siblings drawing from wiped atlas pages.
  useEffect(() => {
    if (!active || status !== 'open') {
      return
    }

    const frame = requestAnimationFrame(() => {
      const term = termRef.current

      if (webglPendingRef.current) {
        scheduleWebglRef.current?.()
      }

      redrawAllTerminals()

      if (!terminalFocusHeld()) {
        term?.focus()
      }
    })

    return () => cancelAnimationFrame(frame)
  }, [active, status])

  // Flush a queued command (e.g. a provider-disconnect) into the live session.
  // Only the active tab runs it (so a broadcast doesn't fan out to every shell);
  // the subscribe fires immediately, so a command set before this pane mounted
  // runs as soon as the session is ready. Cleared after writing so a later
  // remount can't replay a stale command.
  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    if (!active || status !== 'open') {
      return
    }

    return $terminalInjection.subscribe(injection => {
      const sessionId = sessionIdRef.current

      // Only the tab it was queued for runs it: the tab in front may be another one (on another
      // machine, or running another program) until the selection renders.
      if (!injection || !sessionId || injection.terminalId !== id) {
        return
      }

      hasSessionActivityRef.current = true
      void terminalApiRef.current?.write(sessionId, `${injection.command}\r`)
      $terminalInjection.set(null)
      termRef.current?.focus()
    })
  }, [active, id, status])

  return {
    addSelectionToChat,
    hostRef,
    selection,
    selectionStyle,
    shellName,
    status
  }
}
