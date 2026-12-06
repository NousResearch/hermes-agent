/**
 * Bounded, force-redacted in-memory client log capture for the browser Webapp.
 *
 * Native Electron captures renderer errors, `[boot]` timings, `notifyError`
 * details, and identity traces into `HERMES_HOME/logs/desktop.log`. A browser
 * tab has no main process or local log file, so `getRecentLogs()` previously
 * returned `[]` and omitted browser-side diagnostics from both Send Diagnostics
 * and the boot-failure recovery log view.
 *
 * This module keeps an in-memory ring buffer scoped to the current tab — zero
 * disk, localStorage, or background network persistence — and delegates passive
 * formatting and force-redaction to focused sibling modules.
 */
import { formatLogStamp } from '../../electron/desktop-log-line'
import { formatRendererBoundaryReport } from '../../electron/renderer-log'

import { formatConsoleArgs, formatUnknown, formatWindowErrorEvent } from './browser-client-log-format'
import { redactBrowserLogText } from './browser-client-log-redaction'

export const BROWSER_CLIENT_LOG_MAX_LINES = 500
export const BROWSER_CLIENT_LOG_MAX_LINE_CHARS = 2_000
export const BROWSER_CLIENT_LOG_MAX_TOTAL_CHARS = 128_000
const MAX_LINES_PER_EVENT = 20

function clampString(text: string, maxChars: number): string {
  if (text.length <= maxChars) {
    return text
  }

  return maxChars > 1 ? `${text.slice(0, maxChars - 1)}…` : text.slice(0, maxChars)
}

export interface BrowserClientLogsOptions {
  maxLineChars?: number
  maxLines?: number
  maxTotalChars?: number
  now?: () => Date
  targetConsole?: Pick<Console, 'error' | 'warn'>
  targetWindow?: Pick<Window, 'addEventListener' | 'removeEventListener'>
}

export interface BrowserClientLogsController {
  bridge: Pick<Window['hermesDesktop'], 'getRecentLogs' | 'logLine' | 'reportRendererError'>
  clear: () => void
  dispose: () => void
  getLines: () => string[]
  logLine: (line: string) => void
  reportRendererError: NonNullable<Window['hermesDesktop']['reportRendererError']>
}

let activeGlobalController: BrowserClientLogsController | null = null

/** Dispose any previously installed global browser client-log capture (for clean re-installs and tests). */
export function disposeActiveBrowserClientLogs(): void {
  activeGlobalController?.dispose()
  activeGlobalController = null
}

interface RingBuffer {
  clear: () => void
  getLines: () => string[]
  push: (tag: string, rawText: string) => void
}

function createBoundedRingBuffer(
  maxLines: number,
  maxLineChars: number,
  maxTotalChars: number,
  now: () => Date
): RingBuffer {
  const buffer: string[] = []
  let totalChars = 0

  return {
    clear: () => {
      buffer.length = 0
      totalChars = 0
    },
    getLines: () => buffer.slice(),
    push: (tag: string, rawText: string) => {
      const trimmed = rawText.trim()

      if (!trimmed) {
        return
      }

      // Bound scrub input before redaction (3x line cap per allowed line) so mega-strings stay fast
      // while tokens straddling `maxLineChars` are still fully redacted prior to truncation.
      const scrubWindow = trimmed.slice(0, maxLineChars * 3 * MAX_LINES_PER_EVENT)
      const redacted = redactBrowserLogText(scrubWindow)
      const stamp = formatLogStamp(now())
      const rawLines = redacted.split(/\r?\n/).filter(line => line.trim().length > 0)

      for (const line of rawLines.slice(0, MAX_LINES_PER_EVENT)) {
        const formatted = clampString(`${stamp} ${tag} ${line}`, maxLineChars)
        buffer.push(formatted)
        totalChars += formatted.length

        while (buffer.length > maxLines || (buffer.length > 1 && totalChars > maxTotalChars)) {
          const evicted = buffer.shift()

          if (evicted) {
            totalChars -= evicted.length
          }
        }
      }
    }
  }
}

function installConsoleTap(
  targetConsole: Pick<Console, 'error' | 'warn'> | undefined,
  method: 'error' | 'warn',
  tag: string,
  onArgs: (tag: string, args: readonly unknown[]) => void,
  canRecord: () => boolean,
  setRecording: (active: boolean) => void
): () => void {
  const original = targetConsole?.[method]

  if (!targetConsole || !original) {
    return () => undefined
  }

  const wrapped: Console['warn'] = function consoleTap(this: unknown, ...args: unknown[]) {
    if (!canRecord()) {
      return Reflect.apply(original, this, args)
    }

    setRecording(true)

    try {
      onArgs(tag, args)

      return Reflect.apply(original, this, args)
    } finally {
      setRecording(false)
    }
  }

  targetConsole[method] = wrapped

  return () => {
    // Restore only if nothing else (e.g. a later test spy) has already replaced the console method.
    if (targetConsole[method] === wrapped) {
      targetConsole[method] = original
    }
  }
}

/**
 * Create and install a bounded, force-redacted browser client-log ring buffer.
 *
 * Captures `console.warn`, `console.error`, `window` `error` / `unhandledrejection`,
 * and structured Desktop `logLine` / `reportRendererError` calls.
 */
export function createBrowserClientLogs(options: BrowserClientLogsOptions = {}): BrowserClientLogsController {
  const maxLines = Math.max(1, options.maxLines ?? BROWSER_CLIENT_LOG_MAX_LINES)
  const maxLineChars = Math.max(32, options.maxLineChars ?? BROWSER_CLIENT_LOG_MAX_LINE_CHARS)
  const maxTotalChars = Math.max(maxLineChars, options.maxTotalChars ?? BROWSER_CLIENT_LOG_MAX_TOTAL_CHARS)
  const now = options.now ?? (() => new Date())
  const isGlobalDefault = !options.targetConsole && !options.targetWindow

  // Prevent stacked console wrappers / window listeners when re-installed without an intervening unload.
  if (isGlobalDefault && activeGlobalController) {
    activeGlobalController.dispose()
  }

  const targetConsole = options.targetConsole ?? (typeof console !== 'undefined' ? console : undefined)
  const targetWindow = options.targetWindow ?? (typeof window !== 'undefined' ? window : undefined)
  const ring = createBoundedRingBuffer(maxLines, maxLineChars, maxTotalChars, now)

  let recording = false
  let disposed = false

  const canRecord = () => !disposed && !recording

  const recordSafely = (tag: string, produce: () => string): void => {
    if (!canRecord()) {
      return
    }

    recording = true

    try {
      const text = produce()

      if (text) {
        ring.push(tag, text)
      }
    } catch {
      // Never break app execution or DevTools output if formatting fails.
    } finally {
      recording = false
    }
  }

  const captureConsoleArgs = (tag: string, args: readonly unknown[]): void => {
    try {
      const text = formatConsoleArgs(args)

      if (text) {
        ring.push(tag, text)
      }
    } catch {
      // Keep pass-through working even on hostile argument getters.
    }
  }

  const restoreWarn = installConsoleTap(targetConsole, 'warn', '[browser warn]', captureConsoleArgs, canRecord, v => {
    recording = v
  })

  const restoreError = installConsoleTap(
    targetConsole,
    'error',
    '[browser error]',
    captureConsoleArgs,
    canRecord,
    v => {
      recording = v
    }
  )

  const onWindowError = (event: Event): void => {
    recordSafely('[browser uncaught]', () => formatWindowErrorEvent(event))
  }

  const onUnhandledRejection = (event: Event): void => {
    const rejEvent = event as PromiseRejectionEvent

    recordSafely('[browser rejection]', () => formatUnknown(rejEvent.reason ?? 'Unhandled promise rejection'))
  }

  targetWindow?.addEventListener('error', onWindowError)
  targetWindow?.addEventListener('unhandledrejection', onUnhandledRejection)

  const logLine = (line: string): void => {
    if (typeof line !== 'string' || !line.trim()) {
      return
    }

    recordSafely('[browser]', () => line.slice(0, 6_000))
  }

  const reportRendererError: NonNullable<Window['hermesDesktop']['reportRendererError']> = report => {
    if (!report || typeof report !== 'object') {
      return
    }

    recordSafely('[browser]', () =>
      formatRendererBoundaryReport(report.label, report.boundary, report.message, report.componentStack)
    )
  }

  const dispose = (): void => {
    if (disposed) {
      return
    }

    disposed = true
    restoreWarn()
    restoreError()
    targetWindow?.removeEventListener('error', onWindowError)
    targetWindow?.removeEventListener('unhandledrejection', onUnhandledRejection)

    if (activeGlobalController === controller) {
      activeGlobalController = null
    }
  }

  const controller: BrowserClientLogsController = {
    bridge: {
      getRecentLogs: async () => ({ lines: ring.getLines(), path: '' }),
      logLine,
      reportRendererError
    },
    clear: ring.clear,
    dispose,
    getLines: ring.getLines,
    logLine,
    reportRendererError
  }

  if (isGlobalDefault) {
    activeGlobalController = controller
  }

  return controller
}
