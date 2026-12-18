import { Component, type ErrorInfo, type ReactNode } from 'react'

import { createAutoRecoveryBudget, isTransientPortalUnmountError } from '@/components/error-boundary'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'

// `@assistant-ui/store`'s index-keyed child-scope lookup (`useClientLookup`)
// throws — rather than returning undefined — when a subscriber reads an index
// that the message/parts list no longer has. This races during high-frequency
// store replacement (session switch mid-stream, gateway reconnect replay): a
// subscriber from the previous, longer list is still in React's notification
// queue and reads one slot past the new, shorter array before it can unmount.
// The throw is transient and self-heals on the next consistent snapshot, so it
// renders null and retries. Keyed child scopes (Unstable_MessageById) report
// the same race as `Key "<id>" not found`. Anything else (`Element has no key`,
// a malformed tool card) is a real bug: it is contained to an inline fallback
// for THIS message and reported, never re-thrown, because re-throwing reaches
// the chat pane's boundary and blanks every other message and the composer.
// Upstream-tracked: assistant-ui/assistant-ui#4051, #3652.
const isTransientLookupError = (error: unknown): boolean =>
  error instanceof Error &&
  /(useClientLookup|tapClient(Lookup|Resource))(.*out of bounds|: Key ".*" not found)/.test(error.message)

// Consecutive transient retries before giving up and waiting for a structural
// resetKey change (the pre-retry behavior). The race heals on the next
// consistent store snapshot, so one retry almost always recovers; the cap
// only bounds a pathological loop where the lookup stays out of bounds.
const MAX_TRANSIENT_RETRIES = 5

function MessageRenderFallback({ error, onRetry }: { error: Error; onRetry: () => void }) {
  const { t } = useI18n()

  return (
    <div
      className="flex items-center gap-2 rounded-md border border-border/65 px-3 py-2 text-xs text-muted-foreground"
      role="alert"
    >
      <span className="min-w-0 flex-1 truncate" title={error.message}>
        {t.errors.genericFailure}
      </span>
      <Button onClick={onRetry} size="sm" variant="outline">
        {t.common.retry}
      </Button>
    </div>
  )
}

interface Props {
  // Changes whenever the message list mutates STRUCTURALLY (ids/roles/count);
  // remounting clears the caught error so the next consistent render recovers
  // silently. Deliberately NOT the per-token signature: this prop reaches
  // every turn's boundary, so a value that ticks with content length would
  // re-render every boundary — and reconcile every turn's subtree — on every
  // streamed token (measured: 540 wasted Block renders per explain() sample
  // with two threads streaming).
  resetKey: string
  children: ReactNode
}

export class MessageRenderBoundary extends Component<Props, { error: Error | null }> {
  state: { error: Error | null } = { error: null }

  private retryTimer: number | null = null

  private transientRetries = 0

  private portalRecoveryBudget = createAutoRecoveryBudget()

  // Last measured height of the mounted row content. A transient lookup error
  // normally renders null until the 0 ms retry; on a long answer that drops the
  // row's layout box for a frame, the scroll pin snaps, and the row remount
  // bounces back (a visible rubber band). Keep a placeholder of the measured
  // height instead so the transcript keeps its scrollHeight through the retry.
  private contentEl: HTMLDivElement | null = null

  private contentHeight = 0

  private setContentEl = (el: HTMLDivElement | null) => {
    this.contentEl = el
  }

  static getDerivedStateFromError(error: Error) {
    return { error }
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    if (!isTransientLookupError(error)) {
      // Contained here, so ErrorBoundary's desktop.log report never runs: keep
      // the real bug visible in the same pipeline.
      console.error('[message-render-boundary]', error, info.componentStack)

      try {
        window.hermesDesktop?.reportRendererError?.({
          label: new URLSearchParams(window.location.search).get('win') ?? 'main',
          boundary: 'message',
          message: error.message,
          componentStack: info.componentStack ?? ''
        })
      } catch {
        // Logging must never take the boundary down with it.
      }

      // React's own portal teardown race (Radix popovers inside a turn) heals
      // once the swap commits: recover in place with ErrorBoundary's shared
      // matcher and budget; once the budget is spent the card stays.
      if (isTransientPortalUnmountError(error) && this.portalRecoveryBudget.take()) {
        this.scheduleRetry()
      }

      return
    }

    // The resetKey path below only recovers on a STRUCTURAL change, but this
    // race also fires mid-turn while ids/roles/count are stable: without a
    // self-retry the boundary renders null for the rest of the turn (or
    // until an unrelated message add/remove). Retry on a timer, not rAF —
    // a parked renderer never fires frames, and a timer always runs.
    if (this.transientRetries >= MAX_TRANSIENT_RETRIES) {
      return
    }

    if (typeof window === 'undefined') {
      return
    }

    this.transientRetries += 1
    this.scheduleRetry()
  }

  private scheduleRetry() {
    this.retryTimer = window.setTimeout(() => {
      this.retryTimer = null
      this.setState({ error: null })
    }, 0)
  }

  componentDidUpdate(prev: Props, prevState: { error: Error | null }) {
    // Reset only an error caught BEFORE the structural change: clearing one
    // first caught during this very update re-renders the still-broken child
    // and reports it twice. The transient lookup race keeps its one retry.
    const { error } = this.state

    if (error && prev.resetKey !== this.props.resetKey && (prevState.error || isTransientLookupError(error))) {
      this.setState({ error: null })

      return
    }

    if (prevState.error && !this.state.error) {
      // Recovered (retry or structural reset): reset the retry budget and
      // drop any retry timer the structural reset just made redundant.
      this.transientRetries = 0

      if (this.retryTimer !== null) {
        window.clearTimeout(this.retryTimer)
        this.retryTimer = null
      }
    }
  }

  componentWillUnmount() {
    if (this.retryTimer !== null) {
      window.clearTimeout(this.retryTimer)
    }
  }

  render() {
    const { error } = this.state

    if (error) {
      if (!isTransientLookupError(error)) {
        return <MessageRenderFallback error={error} onRetry={() => this.setState({ error: null })} />
      }

      // render() runs before the commit that removes the children, so the
      // still-mounted host can report the height the placeholder must hold.
      const measured = this.contentEl?.getBoundingClientRect().height ?? 0

      if (measured > 0) {
        this.contentHeight = Math.ceil(measured)
      }

      if (this.contentHeight <= 0) {
        return null
      }

      return (
        <div
          aria-hidden="true"
          className="min-w-0"
          data-message-render-placeholder=""
          style={{ height: this.contentHeight }}
        />
      )
    }

    return (
      <div className="min-w-0" data-message-render-host="" ref={this.setContentEl}>
        {this.props.children}
      </div>
    )
  }
}
