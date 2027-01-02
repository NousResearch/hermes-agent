/**
 * Restart the page's process when the main window runs but never draws.
 *
 * On Windows a launch can lose the page's frame handshake with Chromium's compositor: viz stops
 * offering frames (`StopUnresponsiveClient`), the page keeps waiting for one, and the window stays a
 * flat grey while scripts still answer. No Electron event reports it, and resizing, minimizing or
 * hiding the window does not end it. A plain reload keeps the process and can stay grey.
 *
 * The probe tells that state from a slow first launch: a busy machine answers late, a stuck page
 * answers on time and still never gets an animation frame.
 */

/** One probe: resolves `FRAME_WAIT_MS` after it was asked, later when the page is busy. */
export interface FrameProbe {
  drew: boolean
  visible: boolean
}

export interface FirstPaintWindow {
  isDestroyed(): boolean
  isMinimized(): boolean
  isVisible(): boolean
  webContents: {
    executeJavaScript(code: string): Promise<FrameProbe>
    /** Emits `render-process-gone`, which `installWindowRendererLifecycle` answers with its bounded reload. */
    forcefullyCrashRenderer(): void
    on(event: 'did-finish-load', listener: () => void): unknown
  }
}

export interface FirstPaintRecoveryOptions {
  isIntentionalTeardown: () => boolean
  log: (message: string) => void
}

export interface FirstPaintRecovery {
  /** Watch each full load of `win` until its first frame. */
  watch(win: FirstPaintWindow): void
  /** True once per restart: this `render-process-gone` is ours, not a crash to report or count. */
  takeOwnRestart(): boolean
}

const FRAME_WAIT_MS = 800
/** An answer later than this comes from a busy page, which may still draw by itself. */
const PROMPT_ANSWER_MS = FRAME_WAIT_MS + 400
const PROBE_INTERVAL_MS = 500
/** Prompt answers without a frame, in a row, before the window counts as stuck (about 7 s). */
const STUCK_PROBES = 5

/** The page notes its first frame once and every probe reads that note, so a frame between two probes counts. */
const PROBE = `new Promise(resolve => {
  const key = Symbol.for('hermes.firstFrame')
  if (!globalThis[key]) {
    const note = (globalThis[key] = { drew: false })
    requestAnimationFrame(() => { note.drew = true })
  }
  setTimeout(() => {
    resolve({ drew: globalThis[key].drew, visible: document.visibilityState === 'visible' })
  }, ${FRAME_WAIT_MS})
})`

const sleep = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms))

/** One per app run: the single restart is shared by every window it watches. */
export function createFirstPaintRecovery({
  isIntentionalTeardown,
  log
}: FirstPaintRecoveryOptions): FirstPaintRecovery {
  let restarted = false
  let finished = false
  let ownRestart = false

  const untilFirstFrame = async (win: FirstPaintWindow, isCurrentLoad: () => boolean) => {
    const active = () => isCurrentLoad() && !win.isDestroyed() && !isIntentionalTeardown()
    let stuck = 0

    while (active()) {
      const askedAt = Date.now()
      const probe = await win.webContents.executeJavaScript(PROBE)

      if (!active()) {
        return
      }

      if (probe.drew) {
        if (restarted) {
          finished = true
          log('[first-paint] the window draws after the restart')
        }

        return
      }

      const onScreen = probe.visible && win.isVisible() && !win.isMinimized()
      stuck = onScreen && Date.now() - askedAt <= PROMPT_ANSWER_MS ? stuck + 1 : 0

      if (stuck >= STUCK_PROBES) {
        if (restarted) {
          finished = true
          log('[first-paint] the window still draws nothing after the restart')

          return
        }

        restarted = true
        ownRestart = true
        log('[first-paint] the page runs but the window never drew; restarting its process once')
        win.webContents.forcefullyCrashRenderer()

        return
      }

      await sleep(PROBE_INTERVAL_MS)
    }
  }

  return {
    watch(win) {
      let load = 0

      win.webContents.on('did-finish-load', () => {
        const current = ++load
        ownRestart = false

        if (finished) {
          return
        }

        // Rejects when the page navigates or closes mid-probe; the next load starts its own watch.
        untilFirstFrame(win, () => current === load).catch(() => undefined)
      })
    },
    takeOwnRestart() {
      const own = ownRestart
      ownRestart = false

      return own
    }
  }
}
