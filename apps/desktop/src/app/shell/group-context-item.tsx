import { useStore } from '@nanostores/react'
import { useQueries } from '@tanstack/react-query'
import { atom } from 'nanostores'
import { useEffect } from 'react'

import { Button } from '@/components/ui/button'
import { DropdownMenuSub, DropdownMenuSubContent, DropdownMenuSubTrigger } from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { cacheHitLabel, contextBarLabel, usageContextLabel } from '@/lib/statusbar'
import { confirm } from '@/store/confirm'
import { $focusedGroupContext, $groupChatInFront } from '@/store/group-focus'
import { notify, notifyError } from '@/store/notifications'
import type { MemberContext, MemberContextUsage } from '@/store/overview-contributions'

import { ContextMeterDetail, ContextUsagePanel } from './context-usage-panel'
import { STATUSBAR_WAITING, type StatusbarItem } from './statusbar-controls'

const $pending = atom<Record<string, string>>({})

// A read started before a turn or compaction settled may still be in flight,
// even for a room whose last observer unmounted while waiting.
function refreshContext(queryKey: readonly unknown[]) {
  void queryClient.cancelQueries({ queryKey })
  void queryClient.invalidateQueries({ queryKey })
}

function meter(usage: MemberContextUsage | null | undefined) {
  if (!usage || !Number.isFinite(usage.context_used) || usage.context_used <= 0) {
    return null
  }

  const gauge = {
    calls: 0,
    input: 0,
    output: 0,
    total: 0,
    ...usage,
    cache_hit_pct: usage.cache_hit_pct ?? undefined,
    context_percent: usage.context_max > 0 ? Math.round((100 * usage.context_used) / usage.context_max) : undefined
  }
  return { label: usageContextLabel(gauge), bar: contextBarLabel(gauge), version: usage.version, usage: gauge }
}

/** A group always owns this slot, including during mount, loss of connection
 *  and transitions between rooms. Only its exact pane may supply the actions. */
export function useGroupUsage(enabled: boolean): { context: StatusbarItem; cacheHit: string } | null {
  const inFront = useStore($groupChatInFront)
  const entry = useStore($focusedGroupContext)
  const room = entry?.memberContext
  const key = entry?.key ?? ''
  const pending = useStore($pending)[key]
  const { locale, t } = useI18n()
  const copy = t.shell.statusbar.contextUsagePanel
  const compact = copy.compact
  const members = enabled && inFront ? (room?.members ?? []) : []
  const queryKey = (member: MemberContext) => ['group-context', key, room?.epoch, member.id, member.profile] as const
  const queries = useQueries(
    {
      queries: members.map(member => ({
        queryKey: queryKey(member),
        queryFn: member.read,
        enabled: Boolean(member.read),
        staleTime: 0,
        refetchInterval: pending === member.id ? false : room?.busy ? 10_000 : 30_000,
        retry: false
      }))
    },
    queryClient
  )

  // A settled turn refreshes the meter. Avoid a read per member for every
  // intermediate tool event. Poll for changes from other surfaces as well.
  useEffect(() => {
    if (!enabled || !key) {
      return
    }
    return $focusedGroupContext.listen((next, previous) => {
      if (next?.key !== key || previous?.key !== key || next.memberContext?.busy) {
        return
      }
      const before = previous.memberContext
      if (!before?.busy && before?.sequence === next.memberContext?.sequence) {
        return
      }
      refreshContext(['group-context', key])
    })
  }, [enabled, key])

  if (!inFront) {
    return null
  }

  const rows = members.map((member, index) => {
    const query = queries[index]
    const available = member.read && !query.isError
    const value = available ? meter(query.data) : null
    const message = !available ? copy.allowance.unavailable : query.isPending ? copy.loading : copy.empty
    const name = members.some(other => other.id !== member.id && other.name === member.name)
      ? member.name + ' (' + member.id + ')'
      : member.name

    const used = value && (value.usage.context_estimated ? '~' : '') + value.usage.context_used.toLocaleString(locale)
    const detail =
      value && used && value.usage.context_max > 0
        ? copy.tokenSummary(used, value.usage.context_max.toLocaleString(locale))
        : (value?.label ?? message)

    return { member, detail, name, value }
  })

  async function request({ member, name, value }: (typeof rows)[number]) {
    if (!room || !value?.version || !member.compress) {
      return
    }

    function current() {
      const active = $focusedGroupContext.get()
      const latest = active?.memberContext
      const query = queryClient.getQueryState<MemberContextUsage | null>(queryKey(member))

      return (
        active?.key === key &&
        active.paneId === entry?.paneId &&
        latest &&
        !latest.busy &&
        latest.epoch === room?.epoch &&
        latest.sequence === room?.sequence &&
        !$pending.get()[key] &&
        latest.members.some(m => m.id === member.id && m.profile === member.profile && m.read && m.compress) &&
        query?.status === 'success' &&
        query.data?.version === value?.version
      )
    }

    const title = room.name + ' · ' + name
    if (
      !current() ||
      !(await confirm({
        title: compact.questionNamed(title),
        description: compact.memberHint,
        confirmLabel: compact.confirm
      })) ||
      !current()
    ) {
      return
    }

    $pending.set({ ...$pending.get(), [key]: member.id })
    try {
      const changed = await member.compress(value.version)
      notify({
        kind: changed ? 'success' : 'info',
        message: title + ' · ' + (changed ? compact.memberDone : compact.memberUnchanged)
      })
    } catch (error) {
      notifyError(error, t.assistant.thread.errorCompressFailed)
    } finally {
      const next = { ...$pending.get() }
      delete next[key]
      $pending.set(next)
      refreshContext(queryKey(member))
    }
  }

  const title = rows.map(({ name, detail }) => name + ' · ' + detail).join('\n')
  const context: StatusbarItem = {
    id: 'context-usage',
    toggleLabel: t.shell.statusbar.toggleContextUsage,
    title: title || copy.title,
    variant: 'menu',
    label: rows.length ? (
      <span className="inline-flex max-w-[42vw] items-center gap-3 overflow-x-auto align-middle tabular-nums [scrollbar-width:none]">
        {rows.map(({ member, name, value }) => (
          <span className="inline-flex shrink-0 items-center gap-1" key={member.id}>
            <span className="max-w-20 truncate">{name}</span>
            {pending === member.id ? (
              compact.working
            ) : value ? (
              <>
                {rows.length <= 2 || !value.bar ? value.label : null}
                {value.bar && (
                  <span className="text-muted-foreground/80">
                    <ContextMeterDetail bar={value.bar} />
                  </span>
                )}
              </>
            ) : (
              STATUSBAR_WAITING
            )}
          </span>
        ))}
      </span>
    ) : (
      STATUSBAR_WAITING
    ),
    menuAlign: 'end',
    menuClassName: 'w-80 max-w-[92vw] border-(--ui-stroke-secondary) p-0',
    menuContent: close => (
      <div className="max-h-[65vh] overflow-y-auto p-3 text-xs">
        <p className="truncate font-semibold">
          {room?.name} · {copy.title}
        </p>
        {!rows.length && <p className="pt-2 text-muted-foreground">{copy.allowance.unavailable}</p>}
        {rows.map(row => {
          const { member, value, name, detail } = row
          const action =
            member.compress && value?.version
              ? {
                  busy: Boolean(room?.busy),
                  pending: pending === member.id,
                  unavailable: Boolean(pending),
                  onRequest: () => {
                    close()
                    void request(row)
                  }
                }
              : undefined

          return (
            <div className="mt-2 border-t border-(--ui-stroke-tertiary) pt-1" key={JSON.stringify(queryKey(member))}>
              {value ? (
                <DropdownMenuSub>
                  {/* Anchor at both menu edges. A shortcut beside the trigger would sit under a right-opening submenu. */}
                  <DropdownMenuSubTrigger className="-mx-3 rounded-none px-3 py-1.5" textValue={name}>
                    <span className="min-w-0 flex-1 truncate font-medium" title={name}>
                      {name}
                    </span>
                    <span className="shrink-0 font-mono text-[0.6875rem] text-muted-foreground">
                      <ContextMeterDetail bar={value.bar} />
                    </span>
                  </DropdownMenuSubTrigger>
                  <DropdownMenuSubContent
                    className="w-auto max-h-[85dvh] border-(--ui-stroke-secondary) p-0"
                    sideOffset={4}
                  >
                    <p
                      className="w-72 truncate border-b border-(--ui-stroke-tertiary) px-3 py-2 text-xs font-medium"
                      title={name}
                    >
                      {name}
                    </p>
                    <ContextUsagePanel
                      breakdown={value.usage.categories ? { categories: value.usage.categories } : null}
                      compact={action}
                      loading={false}
                      usage={value.usage}
                    />
                  </DropdownMenuSubContent>
                </DropdownMenuSub>
              ) : (
                <p className="truncate py-1.5 font-medium">{name}</p>
              )}
              <div className="flex items-center justify-between gap-2">
                <span className="text-[0.6875rem] text-muted-foreground tabular-nums">{detail}</span>
                {action && (
                  <Button
                    aria-label={compact.confirm + ' ' + name}
                    disabled={action.busy || action.unavailable}
                    onClick={action.onRequest}
                    size="xs"
                    type="button"
                    variant="ghost"
                  >
                    {action.pending ? compact.working : compact.confirm}
                  </Button>
                )}
              </div>
            </div>
          )
        })}
        {rows.some(row => row.member.compress) && (
          <p className="mt-2 text-[0.6875rem] text-muted-foreground">
            {room?.busy ? compact.busyHint : compact.memberHint}
          </p>
        )}
      </div>
    )
  }

  // A hit percentage belongs to one member's prompt history. Averaging
  // percentages here would silently give short and long prompts equal weight.
  const cacheHit = rows.some(row => row.value?.usage.cache_hit_pct != null)
    ? rows.map(({ name, value }) => name + ' ' + ((value && cacheHitLabel(value.usage)) || '—')).join(' · ')
    : ''
  return { context, cacheHit }
}
