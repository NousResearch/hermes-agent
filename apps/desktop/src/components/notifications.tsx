import { useStore } from '@nanostores/react'
import {
  type ComponentType,
  createContext,
  type CSSProperties,
  type ReactNode,
  useContext,
  useEffect,
  useLayoutEffect,
  useRef,
  useState
} from 'react'
import { createPortal } from 'react-dom'

import { closedErrorCopy } from '@/app/discovery/closed-error-copy'
import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { CardStack, type CardStackAction } from '@/components/ui/card-stack'
import { closeModals } from '@/components/ui/close-modals'
import { Codicon } from '@/components/ui/codicon'
import { CopyButton } from '@/components/ui/copy-button'
import { useI18n } from '@/i18n'
import { triggerHaptic } from '@/lib/haptics'
import { AlertCircle, AlertTriangle, CheckCircle2, type IconComponent, Info } from '@/lib/icons'
import { useRootAttribute } from '@/lib/root-attribute'
import { cn } from '@/lib/utils'
import { noticeIdForToast, recordFriction } from '@/store/desktop-metrics'
import type { ErrorOrigin } from '@/store/error-origin'
import {
  $notifications,
  type AppNotification,
  clearNotifications,
  dismissNotification,
  type NotificationKind
} from '@/store/notifications'
import { usePortalShell } from '@/store/shell-variant'

import { useNotificationClock } from './notification-clock'

export interface ToastAskButtonProps {
  disabled: boolean
  notification: AppNotification & { origin: ErrorOrigin }
  /** Runs the action as the toast leaves. */
  onAsk: (action: () => void) => void
}

/** The button for an error without one of its own (app/contrib/error-toasts.tsx). None where no chat can open. */
export const ToastAskButton = createContext<ComponentType<ToastAskButtonProps> | null>(null)

type ToneVariant = 'default' | 'destructive' | 'warning' | 'success'

/** A user dismissal (✕, swipe, clear all) is friction, counted by the toast's code-defined id only.
 *  Timers, action buttons and programmatic clears are not dismissals and go straight to the store. */
function noteUserDismissed(id: string) {
  recordFriction('notice_dismissed', noticeIdForToast(id))
}

function userDismiss(id: string) {
  noteUserDismissed(id)
  dismissNotification(id)
}

const tone: Record<NotificationKind, { icon: IconComponent; iconClass: string; variant: ToneVariant }> = {
  error: { icon: AlertCircle, iconClass: 'text-destructive', variant: 'destructive' },
  warning: { icon: AlertTriangle, iconClass: 'text-primary', variant: 'warning' },
  info: { icon: Info, iconClass: 'text-muted-foreground', variant: 'default' },
  success: { icon: CheckCircle2, iconClass: 'text-primary', variant: 'success' }
}

// `hermes-toast-surface` is a hook for the redesign's floating language (portal-floating.css).
const STACK_SURFACE =
  'hermes-toast-surface pointer-events-auto border border-(--stroke-nous) bg-popover/95 shadow-nous backdrop-blur-md'

function partitionNotifications(notifications: AppNotification[]) {
  const defaultStack: AppNotification[] = []
  const bottomRightStack: AppNotification[] = []

  for (const notification of notifications) {
    if (notification.placement === 'bottom-right') {
      bottomRightStack.push(notification)
    } else {
      defaultStack.push(notification)
    }
  }

  return { bottomRightStack, defaultStack }
}

const NOTICE_STACK_HEIGHT = '--notice-stack-height'

/** Publishes how much of its corner the stack takes, so an open sheet can scroll clear of it (ui/sheet.css). */
function useNoticeStackHeight(shown: boolean) {
  const [stack, setStack] = useState<HTMLElement | null>(null)

  useRootAttribute('data-notice-stack', shown)

  useLayoutEffect(() => {
    if (!stack || !shown) {
      return
    }

    const { style } = document.documentElement
    const publish = () => style.setProperty(NOTICE_STACK_HEIGHT, `${stack.offsetHeight}px`)
    const observer = new ResizeObserver(publish)
    observer.observe(stack)
    publish()

    return () => {
      observer.disconnect()
      style.removeProperty(NOTICE_STACK_HEIGHT)
    }
  }, [shown, stack])

  return setStack
}

export function NotificationStack() {
  const notifications = useStore($notifications)
  const { bottomRightStack, defaultStack } = partitionNotifications(notifications)
  const { t } = useI18n()
  const lastNotificationIdRef = useRef<string | null>(null)
  const [expanded, setExpanded] = useState(false)
  const copy = t.notifications
  const redesign = usePortalShell()

  useEffect(() => {
    if (defaultStack.length <= 1) {
      setExpanded(false)
    }
  }, [defaultStack.length])

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- legitimate non-atom ref write (see eslint rule comment)
  useEffect(() => {
    const latest = notifications[0]

    if (!latest || latest.id === lastNotificationIdRef.current) {
      return
    }

    lastNotificationIdRef.current = latest.id

    if (latest.kind === 'success') {
      triggerHaptic('success')
    } else if (latest.kind === 'error') {
      triggerHaptic('error')
    } else if (latest.kind === 'warning') {
      triggerHaptic('warning')
    }
  }, [notifications])

  // The redesign has one place for every kind (portal-shell.css): the stage's end corner, clear of
  // page headers and resting above a docked composer.
  if (redesign) {
    return <BottomRightStack anchored copy={copy} notifications={notifications} />
  }

  return (
    <>
      <TopCenterStack
        copy={copy}
        expanded={expanded}
        notifications={defaultStack}
        onToggleExpanded={() => setExpanded(v => !v)}
      />
      <BottomRightStack copy={copy} notifications={bottomRightStack} />
    </>
  )
}

// Portaled to <body> on the over-modal rung so a toast clears an open dialog —
// see the top-center variant below for why.
const REGION_BASE = 'pointer-events-none fixed z-(--z-over-modal) flex gap-2'

// Primary stack: top-center, collapsed to the latest toast with a "+N more"
// expander + clear-all — the noisy/important surface (errors, warnings,
// action toasts). Without the portal it lives inside the React root subtree,
// which any body-level dialog/overlay portal paints over — so a toast fired
// while a dialog is open was invisible.
function TopCenterStack({
  copy,
  expanded,
  notifications,
  onToggleExpanded
}: {
  copy: ReturnType<typeof useI18n>['t']['notifications']
  expanded: boolean
  notifications: AppNotification[]
  onToggleExpanded: () => void
}) {
  const older = notifications.slice(1)

  return createPortal(
    <div
      aria-label={copy.region}
      className={cn(
        REGION_BASE,
        'left-1/2 top-[calc(var(--titlebar-band-height)+0.75rem)] w-[min(28rem,calc(100%-2rem))] -translate-x-1/2 flex-col p-1',
        expanded && 'max-h-[70vh] overflow-y-auto overscroll-contain'
      )}
      data-toast-region=""
      role="region"
    >
      <NotificationDeck expanded={expanded} notifications={notifications} />
      {older.length > 0 && (
        <div
          className="hermes-toast-controls pointer-events-auto flex min-h-8 items-center justify-between px-3 text-xs"
          // "Clear all" unmounts this row before a dialog handles the press, so the row carries the tag too.
          data-toast-region=""
        >
          <Button className="-ml-2" onClick={onToggleExpanded} size="xs" type="button" variant="text">
            {expanded ? copy.hide : copy.show} {copy.more(older.length)}
          </Button>
          <Button
            className="-mr-2"
            onClick={() => {
              notifications.forEach(notification => noteUserDismissed(notification.id))
              // Clears every transient toast, as before; persistent cards in
              // this stack go too, since Clear all is the explicit dismissal.
              clearNotifications()
              notifications
                .filter(notification => notification.persistent)
                .forEach(notification => dismissNotification(notification.id))
            }}
            size="xs"
            type="button"
            variant="text"
          >
            {copy.clearAll}
          </Button>
        </div>
      )}
    </div>,
    document.body
  )
}

// Ambient confirmations use the same bounded depth, rising from the corner.
function BottomRightStack({
  anchored = false,
  copy,
  notifications
}: {
  /** Placed by the redesign's stylesheet (`hermes-toast-region`) instead of the corner utilities. */
  anchored?: boolean
  copy: ReturnType<typeof useI18n>['t']['notifications']
  notifications: AppNotification[]
}) {
  const [expanded, setExpanded] = useState(false)
  const stackRef = useNoticeStackHeight(notifications.length > 0)
  const older = notifications.slice(1)

  useEffect(() => {
    if (!older.length) {
      setExpanded(false)
    }
  }, [older.length])

  return createPortal(
    <div
      aria-label={copy.region}
      // An open dialog hides the page from screen readers except what is marked live. Without this the empty
      // region is hidden with it, and an error that comes up then is never announced. The cards speak, not it.
      aria-live={anchored ? 'off' : undefined}
      className={cn(
        REGION_BASE,
        anchored ? 'hermes-toast-region' : 'right-4 bottom-[calc(var(--toast-floor-height,0px)+1rem)]',
        'w-[min(24rem,calc(100%-2rem))] flex-col-reverse p-1',
        expanded && 'max-h-[70vh] overflow-y-auto overscroll-contain'
      )}
      data-toast-region=""
      ref={stackRef}
      role="region"
    >
      {older.length > 0 && (
        <div
          className="hermes-toast-controls pointer-events-auto flex items-center justify-between px-2 text-xs"
          data-toast-region=""
        >
          <Button onClick={() => setExpanded(value => !value)} size="xs" variant="text">
            {expanded ? copy.hide : copy.show} {copy.more(older.length)}
          </Button>
          <Button
            onClick={() => notifications.forEach(notification => userDismiss(notification.id))}
            size="xs"
            variant="text"
          >
            {copy.clearAll}
          </Button>
        </div>
      )}
      <NotificationDeck expanded={expanded} notifications={notifications} />
    </div>,
    document.body
  )
}

export function NotificationDeck({
  notifications,
  expanded = false
}: {
  notifications: AppNotification[]
  expanded?: boolean
}) {
  return (
    <CardStack
      expanded={expanded}
      getKey={notification => notification.id}
      items={notifications}
      onSwipe={(notification, _side, action) => {
        void action.depart(() => userDismiss(notification.id))
      }}
      surfaceClassName={cn(STACK_SURFACE, 'rounded-lg')}
      swipeDirections={['left', 'right']}
    >
      {(notification, action) => <NotificationItem expanded={expanded} notification={notification} stack={action} />}
    </CardStack>
  )
}

// Emphasize only the leading money figure ("$16.00" — the amount used) with the
// accent color (semibold), leaving the rest of the line in its default muted
// tone. No accent, or no figure in the message → render the text untouched.
function renderMessage(message: string, accent?: string): ReactNode {
  const match = accent ? /\$\d+(?:\.\d{2})?/.exec(message) : null

  if (!match) {
    return message
  }

  const start = match.index
  const end = start + match[0].length

  return (
    <>
      {message.slice(0, start)}
      <span className="font-semibold" style={{ color: accent }}>
        {match[0]}
      </span>
      {message.slice(end)}
    </>
  )
}

// AlertTitle defaults to a single-line clamp. Toast errors are often a full
// sentence, so the toast wraps — then caps height and scrolls instead of
// growing down the chat or clipping with an ellipsis.
export function toastTitleClassName() {
  return 'col-start-auto line-clamp-none max-h-[4.5em] overflow-y-auto overscroll-contain whitespace-normal wrap-break-word'
}

function AskSlot({ notification, stack }: { notification: AppNotification; stack: CardStackAction }) {
  const AskButton = useContext(ToastAskButton)
  const { origin } = notification

  return origin && AskButton ? (
    <AskButton
      disabled={stack.busy || !stack.active}
      notification={{ ...notification, origin }}
      onAsk={ask => {
        void stack.depart(() => {
          dismissNotification(notification.id)
          // The chat opens on the page. A press here closes only the top one of a dialog over a sheet.
          void closeModals().then(ask)
        })
      }}
    />
  ) : null
}

function NotificationLines({ notification }: { notification: AppNotification }) {
  const { accentColor, count, message, meta } = notification
  const { locale } = useI18n()

  return (
    <>
      {/* The app shell is unselectable; a toast's words are what people copy into a bug report. */}
      <p className="m-0 wrap-break-word" data-selectable-text="true">
        {renderMessage(message, accentColor)}
      </p>
      {meta && (
        <p className="m-0 text-xs text-muted-foreground tabular-nums" data-selectable-text="true">
          {meta}
        </p>
      )}
      {count && (
        <p className="m-0 text-xs text-muted-foreground tabular-nums" data-slot="toast-count">
          {closedErrorCopy(locale).happened(count)}
        </p>
      )}
    </>
  )
}

function NotificationItem({
  expanded,
  notification,
  stack
}: {
  expanded: boolean
  notification: AppNotification
  stack: CardStackAction
}) {
  const styles = tone[notification.kind]
  const Icon = styles.icon
  const hasDetail = Boolean(notification.detail && notification.detail !== notification.message)
  const { t } = useI18n()
  const copy = t.notifications
  const card = useRef<HTMLDivElement>(null)

  // Not while the whole list is open: the person is reading it, and it would move under them.
  useNotificationClock(notification, stack.active && !stack.busy && !expanded, card)

  // Nudge the icon down to sit on the first text line, in `ch` so it tracks the
  // toast's font size instead of a fixed rem. `accentColor` (when set) tints the
  // icon + message as a severity ramp, overriding the kind's default color.
  const accent = notification.accentColor
  const iconStyle: CSSProperties = { marginTop: '0.42ch', ...(accent ? { color: accent } : {}) }

  return (
    <Alert
      aria-live={!stack.active ? 'off' : notification.kind === 'error' ? 'assertive' : 'polite'}
      className="grid-cols-[auto_minmax(0,1fr)_auto] border-0 bg-transparent pr-2.5 text-xs shadow-none"
      role={notification.kind === 'error' ? 'alert' : 'status'}
      variant={styles.variant}
    >
      {notification.icon ? (
        <Codicon className={styles.iconClass} name={notification.icon} size="1rem" style={iconStyle} />
      ) : (
        <Icon className={styles.iconClass} style={iconStyle} />
      )}
      <div className="col-start-2 min-w-0" ref={card}>
        {notification.title && (
          <AlertTitle className={toastTitleClassName()} data-selectable-text="true" title={notification.title}>
            {notification.title}
          </AlertTitle>
        )}
        <AlertDescription className="col-start-auto">
          <NotificationLines notification={notification} />
          {hasDetail && <NotificationDetail detail={notification.detail || ''} open={notification.detailOpen} />}
          {(notification.action || notification.secondaryAction) && (
            <div className="mt-1.5 flex flex-wrap gap-1.5">
              {notification.action && (
                <Button
                  data-toast-action=""
                  disabled={stack.busy || !stack.active}
                  onClick={() => {
                    void stack.depart(() => {
                      notification.action?.onClick()
                      dismissNotification(notification.id)
                    })
                  }}
                  size="sm"
                  type="button"
                  variant="default"
                >
                  {notification.action.label}
                </Button>
              )}
              {notification.secondaryAction && (
                <Button
                  data-toast-action=""
                  disabled={stack.busy || !stack.active}
                  onClick={() => {
                    void stack.depart(() => {
                      notification.secondaryAction?.onClick()
                      dismissNotification(notification.id)
                    })
                  }}
                  size="sm"
                  type="button"
                  variant="outline"
                >
                  {notification.secondaryAction.label}
                </Button>
              )}
            </div>
          )}
          <AskSlot notification={notification} stack={stack} />
        </AlertDescription>
      </div>
      <Button
        aria-label={copy.dismiss}
        className="col-start-3 -mr-1 text-muted-foreground"
        disabled={stack.busy || !stack.active}
        onClick={() => {
          void stack.depart(() => userDismiss(notification.id))
        }}
        size="icon-xs"
        type="button"
        variant="ghost"
      >
        <Codicon name="close" size="0.875rem" />
      </Button>
    </Alert>
  )
}

function NotificationDetail({ detail, open }: { detail: string; open?: boolean }) {
  const { t } = useI18n()
  const copy = t.notifications

  return (
    <details className="mt-2 text-xs text-muted-foreground" open={open}>
      <summary className="select-none font-medium text-muted-foreground hover:text-foreground">{copy.details}</summary>
      <div className="mt-1 rounded-md bg-background/65 p-2">
        <pre
          className="max-h-32 overflow-y-auto overscroll-contain whitespace-pre-wrap wrap-break-word font-mono text-[0.6875rem] leading-relaxed"
          data-selectable-text="true"
        >
          {detail}
        </pre>
        <CopyButton
          appearance="inline"
          className="mt-1 rounded px-1.5 py-0.5 text-[0.6875rem]"
          errorMessage={copy.copyDetailFailed}
          iconClassName="size-3"
          label={copy.copyDetail}
          text={detail}
        >
          {copy.copyDetail}
        </CopyButton>
      </div>
    </details>
  )
}

export function InlineNotice({
  kind = 'info',
  title,
  children,
  className
}: {
  kind?: NotificationKind
  title?: string
  children: ReactNode
  className?: string
}) {
  const styles = tone[kind]
  const Icon = styles.icon

  return (
    <Alert className={cn('min-w-0', className)} role={kind === 'error' ? 'alert' : 'status'} variant={styles.variant}>
      <Icon />
      {title && <AlertTitle data-selectable-text="true">{title}</AlertTitle>}
      <AlertDescription className={cn(!title && 'row-start-1')} data-selectable-text="true">
        {children}
      </AlertDescription>
    </Alert>
  )
}
