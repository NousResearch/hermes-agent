import type { ModelOptionProvider, ProviderUsageShare } from '@hermes/shared'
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

function Meter({ remaining, tone }: { remaining: number; tone: string }) {
  return (
    <span aria-hidden className={cn('mt-1 block h-1.5 overflow-hidden rounded-full bg-foreground/10', tone)}>
      <span className="block h-full rounded-full bg-current" style={{ width: `${remaining}%` }} />
    </span>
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

function Shares({ shares }: { shares: ProviderUsageShare[] }) {
  const { t } = useI18n()
  const copy = t.shell.modelMenu
  return (
    <section className="mt-4 space-y-2 border-t border-border pt-3">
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
          <span className="ml-auto font-semibold">{percent}%</span>
        </div>
      ))}
      <p className="text-muted-foreground">{copy.sharedAllowance}</p>
    </section>
  )
}

export function UltraAllowance({ provider, menu }: { provider: ModelOptionProvider; menu: boolean }) {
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
  const monthly = usage?.windows?.[0]
  const used = monthly?.used_percent
  const reset = monthly?.resets_at ? Date.parse(monthly.resets_at) : NaN
  if (usage?.on_demand) {
    return null
  }
  if (usage?.unavailable || used === undefined || !Number.isFinite(used) || reset <= Date.now()) {
    return <span className="ml-auto text-xs text-muted-foreground">{copy.usageUnavailable}</span>
  }
  const remaining = Math.round((100 - used) * 10) / 10
  const tone = used >= 95 ? 'text-ds-danger' : used >= 80 ? 'text-ds-warning' : 'text-ds-success'
  const shares = usage?.model_shares?.filter(item => item.percent > 0 && Number.isFinite(item.percent)) ?? []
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
              {copy.usageLeft(remaining, null)}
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
        aria-label={copy.monthlyAllowance}
        className="z-(--z-modal-popover) max-h-[var(--radix-popover-content-available-height)] w-80 max-w-[90vw] overflow-y-auto p-4 text-xs normal-case tracking-normal tabular-nums"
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
        <p className="mb-1 text-muted-foreground">{copy.monthlyAllowance}</p>
        <div className="flex justify-between font-semibold">
          <span>{copy.allowanceUsed(used)}</span>
          <span className={tone}>{copy.allowanceRemaining(remaining)}</span>
        </div>
        <Meter remaining={remaining} tone={tone} />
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
        {used > 0 && shares.length > 0 && <Shares shares={shares} />}
      </PopoverContent>
    </Popover>
  )
}
