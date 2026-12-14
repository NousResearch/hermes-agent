import { Component, type ErrorInfo, type ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { ErrorState } from '@/components/ui/error-state'
import { useI18n } from '@/i18n'
import { requestSendDiagnostics } from '@/store/send-diagnostics'
import { requestClassicRecovery } from '@/store/shell-presentation'

export interface ErrorBoundaryFallbackProps {
  error: Error
  reset: () => void
  /** React's component stack for the crash, when the boundary caught one. It
   *  names the component that threw, which a DOM race's message never does. */
  componentStack?: string | null
}

interface ErrorBoundaryProps {
  children: ReactNode
  fallback?: (props: ErrorBoundaryFallbackProps) => ReactNode
  label?: string
  onError?: (error: Error, info: ErrorInfo) => void
}

interface ErrorBoundaryState {
  error: Error | null
  /** React's component stack for the crash. It names the component that threw,
   *  which is the one piece of evidence a DOM race does not carry in its
   *  message — the message says the anchor is gone, the stack says who moved
   *  it. The fallback shows it so a report can carry it. */
  componentStack: string | null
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
// The SAME commit-phase desync surfaces through the DOM instead of the fiber
// graph: React's commitPlacement() places a new node with
// `parent.insertBefore(node, getHostSibling(...))`, and when the host subtree
// was swapped underneath React the reference node is no longer a child of the
// parent, so the browser throws. Chromium words it
//   "Failed to execute 'insertBefore' on 'Node': The node before which the new
//    node is to be inserted is not a child of this node."
// and the sibling `removeChild` variant the same way ("The node to be removed
// is not a child of this node."). Both are NotFoundError from a commit that
// raced a subtree swap — the DOM settles once the swap completes, so a
// scheduled re-render self-heals exactly like the portal class.
// Match the distinctive tails rather than the engine-specific prefix so
// Firefox/Safari wording is covered too, and so jsdom (which words
// insertBefore "The child can not be found in the parent.") exercises the
// same path the tests assert.
const DOM_DESYNC_ERROR = /is not a child of this node|can not be found in the parent/u
const MAX_AUTO_RECOVERIES = 3
const AUTO_RECOVERY_WINDOW_MS = 5_000

const isTransientAssistantUiLookupError = (error: Error): boolean => ASSISTANT_UI_LOOKUP_ERROR.test(error.message)
const isTransientPortalUnmountError = (error: Error): boolean => PORTAL_UNMOUNT_ERROR.test(error.message)
const isTransientDomDesyncError = (error: Error): boolean => DOM_DESYNC_ERROR.test(error.message)

export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null, componentStack: null }
  private autoRecoveryCount = 0
  private autoRecoveryPending = false
  private autoRecoveryTimer: number | null = null
  private autoRecoveryWindowStart = 0

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error, componentStack: null }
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

    // Keep the component stack in state so the fallback can show it. A DOM
    // race names its victim ("the node before which the new node is to be
    // inserted is not a child of this node") but not its cause; the stack
    // names the component that threw, which is what identifies the code
    // that moved the node.
    if (info.componentStack && !this.state.componentStack) {
      this.setState({ componentStack: info.componentStack })
    }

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
    const portalTeardownRace = isTransientPortalUnmountError(error)
    // A commit-phase DOM desync is thrown by React itself inside whatever
    // boundary hosts the swapped subtree, so — like the portal class — every
    // boundary gets the recovery, not just the root.
    const domDesyncRace = isTransientDomDesyncError(error)

    if ((assistantUiLookupRace || portalTeardownRace || domDesyncRace) && this.takeAutoRecoveryAttempt()) {
      const race = domDesyncRace ? 'DOM desync' : portalTeardownRace ? 'portal teardown' : 'assistant-ui lookup'
      console.warn(`${tag} auto-recovering from ${race} render race`, error.message)
      this.autoRecoveryPending = true
      this.scheduleAutoRecovery()
    }
  }

  componentWillUnmount() {
    this.clearAutoRecoveryTimer()
  }

  reset = () => {
    this.clearAutoRecoveryTimer()
    this.autoRecoveryPending = false
    this.autoRecoveryCount = 0
    this.autoRecoveryWindowStart = 0
    this.setState({ error: null, componentStack: null })
  }

  private takeAutoRecoveryAttempt(): boolean {
    const now = Date.now()

    if (this.autoRecoveryCount === 0 || now - this.autoRecoveryWindowStart >= AUTO_RECOVERY_WINDOW_MS) {
      this.autoRecoveryWindowStart = now
      this.autoRecoveryCount = 0
    }

    this.autoRecoveryCount += 1

    return this.autoRecoveryCount <= MAX_AUTO_RECOVERIES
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
    this.setState({ error: null, componentStack: null })
  }

  render() {
    const { error } = this.state

    if (!error) {
      return this.props.children
    }

    if (this.props.fallback) {
      return this.props.fallback({ error, reset: this.reset, componentStack: this.state.componentStack })
    }

    return <RootErrorFallback error={error} reset={this.reset} />
  }
}

export function RootErrorBoundary({ children }: { children: ReactNode }) {
  return <ErrorBoundary label="root">{children}</ErrorBoundary>
}

function RootErrorFallback({ error, reset, componentStack }: ErrorBoundaryFallbackProps) {
  const { t } = useI18n()
  const portalShell = typeof document !== 'undefined' && document.documentElement.getAttribute('data-shell') === 'portal'

  return (
    <div
      className="fixed inset-0 z-(--z-crash) grid place-items-center bg-(--ui-chat-surface-background) p-6"
      // Masks a crashed app — must stay filled under window glass. Contract:
      // `[data-glass-opaque]` in styles.css.
      data-glass-opaque=""
    >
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
            {componentStack ? (
              <details className="mt-2 text-left text-xs text-muted-foreground">
                <summary className="cursor-pointer select-none text-center">{t.errors.boundaryComponentStack}</summary>
                <pre className="mt-1 max-h-48 overflow-auto whitespace-pre-wrap wrap-break-word font-mono text-[0.6875rem]">
                  {componentStack}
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
