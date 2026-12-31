import { Component, type ErrorInfo, type ReactNode } from 'react'

import { WindowControls } from '@/app/shell/window-controls'
import { Button } from '@/components/ui/button'
import { ErrorState } from '@/components/ui/error-state'
import { useI18n } from '@/i18n'
import { isChunkLoadError } from '@/lib/chunk-load-error'
import { isTransparentWindow } from '@/lib/transparent-windows'
import { requestSendDiagnostics } from '@/store/send-diagnostics'
import { requestClassicRecovery } from '@/store/shell-presentation'

export interface ErrorBoundaryFallbackProps {
  error: Error
  reset: () => void
}

interface ErrorBoundaryProps {
  children: ReactNode
  fallback?: (props: ErrorBoundaryFallbackProps) => ReactNode
  label?: string
  onError?: (error: Error, info: ErrorInfo) => void
  /** What the children come from. Once that is something else, a shown error is about something that is gone. */
  source?: unknown
}

interface ErrorBoundaryState {
  error: Error | null
}

// Some assistant-ui lookup races escape the message-local boundary and reach
// the root. Retry only that exact transient error class, never arbitrary render
// failures, and cap retries so a persistent failure still exposes the fallback.
const ASSISTANT_UI_LOOKUP_ERROR = /(useClientLookup|tapClient(Lookup|Resource)).*out of bounds/
// Vendor React throws this when portal teardown races a host subtree swap
// (Radix menus/dialogs unmounting mid-commit — #98654, also seen in #41693).
// The fiber graph settles once the swap completes, so a scheduled re-render
// self-heals. Unlike the assistant-ui class, the throw comes from React
// itself inside whatever boundary hosts the portal, so every boundary — not
// just the root — gets the same capped recovery.
const PORTAL_UNMOUNT_ERROR = /^Tried to unmount a fiber (?:that is already|that was not) unmounted/u
// The same teardown race, one layer lower: when the host SUBTREE is swapped
// instead of the fiber graph, React's commit phase calls
// `parentInstance.removeChild(child)` and the DOM throws NotFoundError because
// that node's parent already changed (a portal host removed or re-parented
// mid-commit). Same class, same self-healing re-render — but it throws from
// inside whatever boundary hosts the portal, which on the browser-hosted
// Webapp is often the root, so the whole UI blanks into the retry screen.
// Chrome LOCALIZES DOMException messages (`无法对"Node"执行"removeChild"操作…`
// on a zh-UI browser), so this keys on the stable `name`/`code` pair and never
// on the English text. A genuine NotFoundError that is not a commit race costs
// at most the same capped retries, then the fallback shows as it does today.
const DOM_NOT_FOUND_ERR = 8
const MAX_AUTO_RECOVERIES = 3
const AUTO_RECOVERY_WINDOW_MS = 5_000

const isTransientAssistantUiLookupError = (error: Error): boolean => ASSISTANT_UI_LOOKUP_ERROR.test(error.message)
export const isTransientPortalUnmountError = (error: Error): boolean => PORTAL_UNMOUNT_ERROR.test(error.message)

// Per-boundary budget: at most MAX_AUTO_RECOVERIES automatic recoveries per
// window, so a persistent failure still surfaces the boundary's fallback.
export function createAutoRecoveryBudget() {
  let count = 0
  let windowStart = 0

  return {
    take(): boolean {
      const now = Date.now()

      if (count === 0 || now - windowStart >= AUTO_RECOVERY_WINDOW_MS) {
        windowStart = now
        count = 0
      }

      count += 1

      return count <= MAX_AUTO_RECOVERIES
    },
    reset() {
      count = 0
      windowStart = 0
    }
  }
}

const isTransientDomRemovalRace = (error: Error): boolean => {
  const domError = error as DOMException

  return domError?.name === 'NotFoundError' && domError.code === DOM_NOT_FOUND_ERR
}

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null }
  private autoRecoveryBudget = createAutoRecoveryBudget()
  private autoRecoveryPending = false
  private autoRecoveryTimer: number | null = null

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error }
  }

  componentDidMount() {
    // StrictMode replays mount lifecycles in development. Its synthetic
    // componentWillUnmount clears the timer scheduled by componentDidCatch,
    // so restore the still-owned recovery on the matching remount.
    if (this.autoRecoveryPending && this.autoRecoveryTimer === null) {
      this.scheduleAutoRecovery()
    }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    const label = this.props.label ?? ''
    const tag = label ? `[error-boundary:${label}]` : '[error-boundary]'
    console.error(tag, error, info.componentStack)

    // Persist to desktop.log via Electron (#79428): console.error only reaches
    // the main process for windows with a console hook, is minified, and loses
    // the component stack. This survives the window and names the component.
    try {
      window.hermesDesktop?.reportRendererError?.({
        label: new URLSearchParams(window.location.search).get('win') ?? 'main',
        boundary: label || 'unlabeled',
        message: error.message,
        componentStack: info.componentStack ?? ''
      })
    } catch {
      // Logging must never take the boundary down with it.
    }

    this.props.onError?.(error, info)

    const assistantUiLookupRace = this.props.label === 'root' && isTransientAssistantUiLookupError(error)
    const domRemovalRace = isTransientDomRemovalRace(error)
    const portalTeardownRace = isTransientPortalUnmountError(error) || domRemovalRace

    if ((assistantUiLookupRace || portalTeardownRace) && this.autoRecoveryBudget.take()) {
      const race = portalTeardownRace ? (domRemovalRace ? 'DOM removal' : 'portal teardown') : 'assistant-ui lookup'
      console.warn(`${tag} auto-recovering from ${race} render race`, error.message)
      this.autoRecoveryPending = true
      this.scheduleAutoRecovery()
    }
  }

  componentDidUpdate(previous: ErrorBoundaryProps, { error }: ErrorBoundaryState) {
    // Not for an error this very change brought: that one is about what is here now.
    if (error && this.state.error && previous.source !== this.props.source) {
      this.reset()
    }
  }

  componentWillUnmount() {
    this.clearAutoRecoveryTimer()
  }

  reset = () => {
    this.clearAutoRecoveryTimer()
    this.autoRecoveryPending = false
    this.autoRecoveryBudget.reset()
    this.setState({ error: null })
  }

  private clearAutoRecoveryTimer() {
    if (this.autoRecoveryTimer !== null) {
      window.clearTimeout(this.autoRecoveryTimer)
      this.autoRecoveryTimer = null
    }
  }

  private scheduleAutoRecovery() {
    this.clearAutoRecoveryTimer()
    this.autoRecoveryTimer = window.setTimeout(this.autoRecover, 0)
  }

  private autoRecover = () => {
    this.autoRecoveryTimer = null
    this.autoRecoveryPending = false
    this.setState({ error: null })
  }

  render() {
    const { error } = this.state

    if (!error) {
      return this.props.children
    }

    if (this.props.fallback) {
      return this.props.fallback({ error, reset: this.reset })
    }

    return <RootErrorFallback error={error} reset={this.reset} />
  }
}

/** Part of the app did not load and its place on screen is an error: a Webapp tab may load the newer
 *  build now. Imported on demand, so this module stays below the stores that render through it. */
export function recoverFromChunkError(error: Error): void {
  if (isChunkLoadError(error)) {
    void import('@/store/new-version').then(({ applyNewVersionOnMissingChunk }) => applyNewVersionOnMissingChunk())
  }
}

export function RootErrorBoundary({ children }: { children: ReactNode }) {
  return (
    <ErrorBoundary label="root" onError={recoverFromChunkError}>
      {children}
    </ErrorBoundary>
  )
}

function RootErrorFallback({ error, reset }: ErrorBoundaryFallbackProps) {
  const { t } = useI18n()
  const portalShell =
    typeof document !== 'undefined' && document.documentElement.getAttribute('data-shell') === 'portal'

  // Windows/Linux/WSLg windows have no native caption buttons; this fallback unmounts the shell's
  // cluster (ContribWiring), so it paints its own above --z-crash or the window can't be closed.
  const showWindowControls = !isTransparentWindow() && Boolean(window.hermesDesktop?.windowControls?.custom)

  return (
    <div
      className="fixed inset-0 z-(--z-crash) grid place-items-center bg-(--ui-chat-surface-background) p-6"
      // Masks a crashed app — must stay filled under window glass. Contract:
      // `[data-glass-opaque]` in styles.css.
      data-glass-opaque=""
    >
      {showWindowControls && <WindowControls isFullscreen={false} isMaximized={false} />}
      <ErrorState
        className="w-full max-w-[28rem]"
        description={
          <>
            {t.errors.boundaryDesc}
            {error.message ? (
              <details className="mt-2 text-left text-xs text-muted-foreground">
                <summary className="cursor-pointer select-none text-center">{t.errors.boundaryDetails}</summary>
                <pre className="mt-1 max-h-32 overflow-auto whitespace-pre-wrap wrap-break-word font-mono text-[0.6875rem]">
                  {error.message}
                </pre>
              </details>
            ) : null}
          </>
        }
        title={t.errors.boundaryTitle}
      >
        <Button className="font-semibold" onClick={reset} size="lg">
          {t.common.retry}
        </Button>
        {portalShell && (
          <Button
            onClick={() => {
              // Through the shared preference store (writeKey + outbox), never a raw
              // localStorage write: a direct write loses to the machine snapshot on the next
              // boot and re-traps the user in the crash.
              try {
                requestClassicRecovery()
              } catch (error) {
                // The recovery must still leave the crashed window.
                console.error('[error-boundary] could not persist the classic choice', error)
              }
              document.documentElement.removeAttribute('data-shell')
              window.location.reload()
            }}
            variant="outline"
          >
            {t.simplifiedAgents.switchBackToClassic}
          </Button>
        )}
        <Button onClick={() => window.location.reload()} variant="text">
          {t.errors.reloadWindow}
        </Button>
        <Button onClick={() => void window.hermesDesktop?.revealLogs()?.catch(() => undefined)} variant="text">
          {t.errors.openLogs}
        </Button>
        <Button onClick={() => requestSendDiagnostics(error.stack || error.message)} variant="text">
          {t.errors.sendDiagnostics}
        </Button>
      </ErrorState>
    </div>
  )
}
