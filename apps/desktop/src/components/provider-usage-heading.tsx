import type { ModelOptionProvider, ProviderUsage, ProviderUsageShare } from '@hermes/shared'
import { type ReactNode, useEffect, useId, useRef, useState } from 'react'

import { useI18n } from '@/i18n'
import { displayModelName } from '@/lib/model-status-label'
import { cn } from '@/lib/utils'

import { Codicon } from './ui/codicon'
import { DropdownMenuItem } from './ui/dropdown-menu'
import { Popover, PopoverAnchor, PopoverContent } from './ui/popover'

// A separate Radix item in the menu; a plain tab stop in the command dialog.
function UsageAction({
  menu,
  children,
  expanded,
  onToggle,
  controls
}: {
  menu: boolean
  children: ReactNode
  expanded: boolean
  onToggle: () => void
  controls?: string
}) {
  const button = (
    <button
      aria-controls={controls}
      aria-expanded={expanded}
      className="ml-auto inline-flex shrink-0 cursor-pointer items-center gap-1 rounded-sm p-0 text-xs text-muted-foreground focus-visible:outline-2 focus-visible:outline-ring"
      data-persistent-usage-chip="true"
      onClick={menu ? undefined : onToggle}
      onKeyDown={event => {
        if (!menu && ['Enter', ' '].includes(event.key)) {
          event.stopPropagation()
        }
      }}
      type="button"
    >
      {children}
    </button>
  )

  return menu ? (
    <DropdownMenuItem
      asChild
      className="p-0"
      onSelect={event => {
        event.preventDefault()
        onToggle()
      }}
      textValue=""
    >
      {button}
    </DropdownMenuItem>
  ) : (
    button
  )
}

const palette = [
  'bg-(--ui-blue)',
  'bg-(--ui-purple)',
  'bg-(--ui-yellow)',
  'bg-(--ui-cyan)',
  'bg-(--ui-orange)',
  'bg-(--ui-green)'
]

function finite(value: unknown): value is number {
  return typeof value === 'number' && Number.isFinite(value)
}

/** The policy's display config, normalized again on the client so an odd payload never breaks the menu. */
export function persistentUsageDisplay(usage: null | ProviderUsage | undefined) {
  const precision = usage?.precision === 0 ? 0 : 1
  let warn = finite(usage?.warn_used_percent) ? usage.warn_used_percent : 80
  let danger = finite(usage?.danger_used_percent) ? usage.danger_used_percent : 95

  if (danger < warn) {
    warn = 80
    danger = 95
  }

  return {
    danger,
    precision,
    showUnavailable: usage?.show_unavailable !== false,
    warn
  }
}

function formatPercent(value: number, precision: number) {
  return value.toFixed(precision)
}

function Shares({ shares, precision }: { shares: ProviderUsageShare[]; precision: number }) {
  const { t } = useI18n()
  const copy = t.shell.modelMenu

  return (
    <section className="mt-4 space-y-2 border-t border-border pt-3" data-persistent-usage-shares="true">
      <h4 className="font-semibold">{copy.modelShares}</h4>
      <div aria-hidden className="flex h-1.5 gap-px overflow-hidden rounded-full">
        {shares.map(({ model_id, percent }, i) => (
          <span className={palette[i % palette.length]} key={model_id} style={{ flex: percent }} />
        ))}
      </div>
      {shares.map(({ model_id, percent }, i) => (
        <div className="flex items-center gap-2" key={model_id}>
          <span aria-hidden className={cn('size-2 shrink-0 rounded-xs', palette[i % palette.length])} />
          <span className="truncate" title={model_id}>
            {displayModelName(model_id)}
          </span>
          <span className="ml-auto font-semibold">{formatPercent(percent, precision)}%</span>
        </div>
      ))}
    </section>
  )
}

/** A provider's persistent pooled allowance (its `account_usage_policy()` says
 *  `display_mode: persistent`): a remaining-% chip with a micro-bar, plus a hover / click-to-pin
 *  detail popover. Provider-agnostic: everything comes from the row's normalized `usage`. */
export function PersistentUsageHeading({ provider, menu }: { provider: ModelOptionProvider; menu: boolean }) {
  const { t } = useI18n()
  const copy = t.shell.modelMenu
  const [mode, setMode] = useState<'hover' | 'pinned' | null>(null)
  const timer = useRef<number | undefined>(undefined)
  const anchor = useRef<HTMLSpanElement>(null)
  const id = useId()
  const cancel = () => window.clearTimeout(timer.current)
  useEffect(() => cancel, [])

  const leave = () => {
    timer.current = window.setTimeout(() => setMode(value => (value === 'hover' ? null : value)), 180)
  }

  const close = () => setMode(null)
  const usage = provider.usage
  const { danger, precision, showUnavailable, warn } = persistentUsageDisplay(usage)
  const window0 = usage?.windows?.[0]
  const used = window0?.used_percent
  const reset = window0?.resets_at ? Date.parse(window0.resets_at) : NaN

  if (!usage?.unavailable && !window0) {
    return null // the on-demand read is still in flight
  }

  if (usage?.unavailable || !finite(used) || reset <= Date.now()) {
    return showUnavailable ? (
      <span className="ml-auto shrink-0 text-xs text-muted-foreground" data-persistent-usage-unavailable="true">
        {copy.usageUnavailable}
      </span>
    ) : null
  }

  const spent = Math.min(100, Math.max(0, used))
  const remaining = 100 - spent
  const tone = spent >= danger ? 'text-ds-danger' : spent >= warn ? 'text-ds-warning' : 'text-ds-success'
  const label = usage?.summary_label || window0?.label || provider.name

  const shares =
    usage?.model_shares?.filter(item => finite(item.percent) && item.percent > 0 && Boolean(item.model_id)) ?? []

  return (
    <Popover
      onOpenChange={open => {
        if (!open) {
          close()
        }
      }}
      open={mode !== null}
    >
      <PopoverAnchor asChild>
        <span
          className="ml-auto inline-flex shrink-0"
          onPointerEnter={event => {
            cancel()

            if (event.pointerType === 'mouse') {
              setMode(value => value ?? 'hover')
            }
          }}
          onPointerLeave={leave}
          ref={anchor}
        >
          <UsageAction
            controls={mode ? id : undefined}
            expanded={mode !== null}
            menu={menu}
            onToggle={() => setMode(value => (value === 'pinned' ? null : 'pinned'))}
          >
            <span
              className={cn(
                'relative overflow-hidden rounded-md bg-current/10 px-2 py-1 font-semibold tabular-nums',
                tone
              )}
            >
              {copy.allowanceRemaining(formatPercent(remaining, precision))}
              <span
                aria-hidden
                className="absolute bottom-0 left-0 h-0.5 bg-current"
                style={{ width: `${remaining}%` }}
              />
            </span>
          </UsageAction>
        </span>
      </PopoverAnchor>
      <PopoverContent
        align="start"
        aria-label={label}
        className="pointer-events-auto z-(--z-modal-popover) max-h-[var(--radix-popover-content-available-height)] w-80 max-w-[90vw] overflow-y-auto p-4 text-xs normal-case tracking-normal tabular-nums"
        // The model menu treats its own portals as inside: clicks here never dismiss it or pick a model.
        data-model-picker-portal="true"
        id={id}
        onCloseAutoFocus={event => event.preventDefault()}
        onFocusOutside={event => {
          // Dropdown menus move focus back to their content as the pointer leaves an item.
          if (menu) {
            event.preventDefault()
          }
        }}
        onInteractOutside={event => {
          if (anchor.current?.contains(event.target as Node)) {
            event.preventDefault()
          }
        }}
        onOpenAutoFocus={event => event.preventDefault()}
        onPointerEnter={cancel}
        onPointerLeave={leave}
        side="right"
      >
        <header className="mb-3 flex items-center justify-between text-sm font-semibold">
          {provider.name}
          <button
            aria-label={t.common.close}
            className="p-1 text-muted-foreground hover:text-foreground"
            onClick={close}
            type="button"
          >
            <Codicon name="close" />
          </button>
        </header>
        <p className="mb-1 text-muted-foreground">{label}</p>
        <div className="flex justify-between font-semibold">
          <span>{copy.allowanceUsed(formatPercent(spent, precision))}</span>
          <span className={tone}>{copy.allowanceRemaining(formatPercent(remaining, precision))}</span>
        </div>
        <span aria-hidden className={cn('mt-1 block h-1.5 overflow-hidden rounded-full bg-foreground/10', tone)}>
          <span className="block h-full rounded-full bg-current" style={{ width: `${spent}%` }} />
        </span>
        {Number.isFinite(reset) && (
          <p className="mt-2 text-muted-foreground">
            {copy.modelResets(
              new Date(reset).toLocaleString(undefined, {
                month: 'short',
                day: 'numeric',
                hour: 'numeric',
                minute: '2-digit',
                timeZoneName: 'short'
              })
            )}
          </p>
        )}
        {spent > 0 && shares.length > 0 && <Shares precision={precision} shares={shares} />}
      </PopoverContent>
    </Popover>
  )
}
