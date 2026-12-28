import { useQuery, useQueryClient } from '@tanstack/react-query'
import { useLayoutEffect, useRef, useState } from 'react'
import { Link } from 'react-router'

import { pauseCronJob, resumeCronJob } from '@/api/cron'
import type { AgentRoutineDecl } from '@/api/profiles'
import { Button } from '@/components/ui/button'
import { Switch } from '@/components/ui/switch'
import { useI18n } from '@/i18n'
import type { CronJob } from '@/types/cron'

import { agentOverviewQueries } from '../../agent-settings/overview-queries'
import { CRON_ROUTE } from '../../routes'
import { useDeliveryLabel } from '../../routines/routine-detail'
import { routinePaused, routineSpent, routineStatus, routineTitle } from '../../routines/routine-model'
import { describeSchedule, type ScheduleWords } from '../../routines/routine-schedule'
import { useRoutinesCopy } from '../../routines/routines-copy'

import { useAppPackCopy } from './app-pack-copy'
import { type AppPackOwner, isAppPackOwner } from './app-pack-install'
import { useMarketCopy } from './market-copy'
import { scheduleLabel, useScheduleWords } from './schedule-label'

interface MarketRoutinesProps {
  owner: AppPackOwner
  routines: readonly AgentRoutineDecl[]
  busy: boolean
  onBusyChange: (busy: boolean) => void
}

function formatSchedule(live: CronJob | undefined, decl: AgentRoutineDecl, words: ScheduleWords) {
  if (!live?.schedule) {
    return scheduleLabel(decl.schedule, words)
  }
  return live.schedule.kind === 'cron' && live.schedule.expr
    ? scheduleLabel(live.schedule.expr, words)
    : describeSchedule(live.schedule, words, live.next_run_at)
}

/** Inline pause/resume for an installed copy's declared routines. Routines still arrive paused on Add;
 *  this only toggles existing jobs strictly on `owner` and falls back to Routines if one is missing. */
export function MarketRoutines({ owner, routines, busy, onBusyChange }: MarketRoutinesProps) {
  const { t } = useI18n()
  const copy = useMarketCopy()
  const pack = useAppPackCopy()
  const routineCopy = useRoutinesCopy()
  const words = useScheduleWords()
  const deliveryLabel = useDeliveryLabel()
  const client = useQueryClient()
  const [toggling, setToggling] = useState<string | null>(null)
  const [error, setError] = useState<string>()
  const current = useRef(true)
  const lock = useRef(false)
  useLayoutEffect(() => {
    current.current = true
    return () => {
      current.current = false
    }
  }, [])

  const scope = { connectionId: owner.connectionId, profile: owner.profile }
  const queryOptions = {
    ...agentOverviewQueries.routines(scope),
    networkMode: 'always' as const,
    retry: false,
    gcTime: 0,
    staleTime: 0
  }
  const enabled = routines.length > 0 && isAppPackOwner(owner)
  const query = useQuery({ ...queryOptions, enabled, refetchOnReconnect: false, refetchOnWindowFocus: false })
  const jobs = query.data ?? []

  if (!routines.length) {
    return null
  }

  async function toggle(live: CronJob) {
    if (busy || toggling !== null || lock.current || !current.current || !isAppPackOwner(owner)) {
      return
    }
    lock.current = true
    setToggling(live.id)
    setError(undefined)
    onBusyChange(true)
    try {
      if (routinePaused(live)) {
        await resumeCronJob(live.id, scope)
      } else {
        await pauseCronJob(live.id, scope)
      }
      if (current.current) {
        await client.fetchQuery(queryOptions)
      }
    } catch {
      if (current.current) {
        setError(t.cron.failedUpdate)
      }
    } finally {
      lock.current = false
      if (current.current) {
        setToggling(null)
      }
      onBusyChange(false)
    }
  }

  const rows = routines.map(decl => {
    const live = jobs.find(job => job.id === decl.id && (job.profile === undefined || job.profile === owner.profile))
    return { decl, live }
  })
  const showLink = !query.isPending && (query.isError || rows.some(row => !row.live))

  return (
    <section>
      <h3>
        {copy.scheduled} · {routines.length}
      </h3>
      {error && (
        <p className="text-destructive" role="alert">
          {error}
        </p>
      )}
      <ul className="market-preview">
        {rows.map(({ decl, live }) => {
          const name = live ? routineTitle(live) : decl.name
          const paused = live ? routinePaused(live) : true
          const status = live ? routineCopy.status[routineStatus(live, false)] : null
          const target = deliveryLabel(
            live ??
              ({ id: decl.id, enabled: false, deliver: decl.deliver ?? 'local', profile: owner.profile } as CronJob)
          )
          return (
            <li key={decl.id}>
              <strong>{name}</strong>
              {status && <span className="market-pill">{status}</span>}
              {live && !routineSpent(live) && (
                <Switch
                  aria-label={name}
                  checked={!paused}
                  className="market-routine-toggle"
                  disabled={busy || toggling !== null}
                  onCheckedChange={() => void toggle(live)}
                  size="xs"
                />
              )}
              <span>
                {formatSchedule(live, decl, words)} · {pack.delivery}: {target}
              </span>
              {decl.description && <p title={decl.description}>{decl.description}</p>}
            </li>
          )
        })}
      </ul>
      {showLink && (
        <div className="market-routines-link">
          <Button asChild size="sm" variant="ghost">
            <Link
              aria-disabled={busy}
              onClick={event => {
                if (busy) {
                  event.preventDefault()
                }
              }}
              to={CRON_ROUTE}
            >
              {routineCopy.openRoutines}
            </Link>
          </Button>
        </div>
      )}
    </section>
  )
}
