import { useStore } from '@nanostores/react'
import { type ComponentProps, type ReactNode, useId } from 'react'

import { ListRow } from '@/app/settings/primitives'
import { Button } from '@/components/ui/button'
import { Progress } from '@/components/ui/progress'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'
import { cn } from '@/lib/utils'
import {
  $localAgentPending,
  $localAgentUnopened,
  isLocalAgentInstalled,
  type LocalAgentJob,
  type LocalAgentState,
  runLocalAgent
} from '@/store/local-agent'

import { LocalAgentAutostartRow } from './autostart-row'
import { type LocalAgentCopy, localAgentCopy } from './local-agent-copy'
import {
  isShown,
  type LocalAgentControl,
  type LocalAgentSurface,
  type LocalAgentView,
  localAgentView
} from './local-agent-view'
import { useLocalAgent, useLocalAgentAsking, useLocalAgentJob } from './use-local-agent'

interface LocalAgentCardProps {
  surface: LocalAgentSurface
  onOpen?: () => void
  opening?: boolean
  hideAutostart?: boolean
  /** Work started from this card succeeded while it was still shown. */
  onDone?: (job: LocalAgentJob) => void
  /** The work outlives this card. */
  detached?: boolean
  /** Leads the row of buttons outside Settings. */
  back?: ReactNode
}

const BUTTON_SIZE: Record<LocalAgentSurface, ComponentProps<typeof Button>['size']> = {
  fallback: 'sm',
  recovery: 'sm',
  settings: 'sm',
  welcome: 'lg'
}

const RECOVERY_STACK = {
  root: 'grid gap-3 border-t border-(--ui-stroke-tertiary) pt-4',
  title: 'text-sm font-medium',
  body: 'mt-1 text-xs text-muted-foreground'
}

const STACK: Record<Exclude<LocalAgentSurface, 'settings'>, { root: string; title: string; body: string }> = {
  fallback: RECOVERY_STACK,
  recovery: RECOVERY_STACK,
  welcome: { root: 'grid gap-5', title: 'text-lg font-medium', body: 'mt-1.5 text-sm text-muted-foreground' }
}

function LocalAgentDetails({
  copy,
  state,
  view
}: {
  copy: LocalAgentCopy
  state: LocalAgentState
  view: LocalAgentView
}) {
  const { error, detail } = state

  if (view.progress === undefined && !error) {
    return null
  }

  return (
    <div className="mt-3 grid gap-2">
      {view.progress !== undefined && (
        <Progress
          animated
          aria-label={view.title}
          aria-valuetext={view.amount}
          indeterminate={view.progress === null}
          value={view.progress ?? 0}
        />
      )}
      {view.amount && <p className="text-xs text-muted-foreground tabular-nums">{view.amount}</p>}
      {error && (
        <div className="grid gap-1 text-sm" role="alert">
          <p className="text-destructive">{copy.errors[error] ?? copy.errors.failed}</p>
          {detail && (error === 'failed' || error === 'incompatible') && (
            <p
              className="max-h-24 overflow-auto text-xs wrap-break-word text-muted-foreground"
              data-selectable-text="true"
            >
              {detail}
            </p>
          )}
        </div>
      )}
    </div>
  )
}

export function LocalAgentCard({
  back,
  detached = false,
  hideAutostart = false,
  onDone,
  onOpen,
  opening = false,
  surface
}: LocalAgentCardProps) {
  const { locale, t } = useI18n()
  const copy = localAgentCopy(locale)
  const state = useLocalAgent()
  const pending = useStore($localAgentPending)
  const unopened = useStore($localAgentUnopened) && surface === 'settings'
  const start = useLocalAgentJob(onDone, detached)
  const [asked, setAsked] = useLocalAgentAsking(detached)
  const titleId = useId()
  const confirming = asked && isLocalAgentInstalled(state)

  if (asked && !confirming && !detached) {
    setAsked(false)
  }

  if (!isShown(state)) {
    return null
  }

  const view = localAgentView({ canOpen: Boolean(onOpen), copy, state, surface, t, unopened }, confirming)

  const controls: Record<LocalAgentControl, () => void> = {
    ask: () => setAsked(true),
    cancel: () => void runLocalAgent('cancel'),
    install: () => start('install'),
    repair: () => start('repair'),
    keep: () => setAsked(false),
    open: () => onOpen?.(),
    state: () => void runLocalAgent('state'),
    remove: () => {
      setAsked(false)
      start('remove')
    }
  }

  const busy = Boolean(pending) || opening
  const buttons = view.buttons.map(({ control, label, variant }) => (
    <Button
      autoFocus={control === 'keep'}
      disabled={busy}
      key={control}
      onClick={controls[control]}
      size={BUTTON_SIZE[surface]}
      variant={variant}
    >
      {(control === 'open' ? opening || pending === 'start' : pending === control) && (
        <Loader2 className="animate-spin" />
      )}
      {label}
    </Button>
  ))
  const details = <LocalAgentDetails copy={copy} state={state} view={view} />

  if (surface === 'settings') {
    return (
      <>
        <ListRow
          action={buttons.length ? buttons : undefined}
          below={details}
          description={view.body}
          title={view.title}
        />
        {!hideAutostart && state.status === 'ready' && !state.borrowed && (
          <LocalAgentAutostartRow label={copy.autostart} />
        )}
      </>
    )
  }

  const stack = STACK[surface]

  return (
    <div aria-labelledby={titleId} className={stack.root} role="group">
      <div>
        <h3 className={stack.title} id={titleId}>
          {view.title}
        </h3>
        {view.body && <p className={stack.body}>{view.body}</p>}
        {details}
      </div>
      {(back || buttons.length > 0) && (
        <div className={cn('flex flex-wrap items-center gap-2', back && 'justify-between')}>
          {back}
          <div className="flex flex-wrap items-center gap-2">{buttons}</div>
        </div>
      )}
    </div>
  )
}
