import { useQuery } from '@tanstack/react-query'

import { Button } from '@/components/ui/button'
import { type CronJob, getWebhooks } from '@/hermes'
import { useI18n } from '@/i18n'

import { PageCard, PageSection } from '../redesign/page-section'
import { StatusLabel } from '../redesign/status-label'
import { WEBHOOKS_QUERY_ROOT } from '../webhooks/webhook-queries'

import { routinePaused } from './routine-model'
import type { RoutineSource } from './routine-source'

/** The webhooks that run this routine, read from its own agent's webhook store (a route binds a
 *  routine by id inside that profile). Nothing renders until one does, so a routine with only a
 *  schedule looks as before; a failed read says so with Retry rather than a false "none". While the
 *  routine is paused its events are refused, so the section says so instead of implying delivery. */
export function RoutineWebhooks({ job, source }: { job: CronJob; source: RoutineSource }) {
  const { t } = useI18n()
  const r = t.webhooks.routine
  const scope = source.scopeFor(job)

  const webhooks = useQuery({
    queryFn: () => getWebhooks(scope),
    // Under the shared webhooks root: a create or toggle on the Webhooks page refreshes this too.
    queryKey: [...WEBHOOKS_QUERY_ROOT, 'routine', source.connectionId ?? '', job.profile ?? '']
  })

  if (webhooks.isError) {
    return (
      <PageSection
        aria-labelledby="routine-webhooks-title"
        className="routines-webhooks"
        headingId="routine-webhooks-title"
        title={r.incomingTitle}
      >
        <PageCard>
          <p className="routines-runs-empty">{r.incomingFailed}</p>
          <Button onClick={() => void webhooks.refetch()} size="xs" variant="secondary">
            {t.common.retry}
          </Button>
        </PageCard>
      </PageSection>
    )
  }

  const routes = (webhooks.data?.subscriptions ?? []).filter(route => route.cron_job === job.id)

  if (!routes.length) {
    return null
  }

  return (
    <PageSection
      aria-labelledby="routine-webhooks-title"
      className="routines-webhooks"
      headingId="routine-webhooks-title"
      title={r.incomingTitle}
    >
      <PageCard>
        {routinePaused(job) && <p className="routines-runs-empty">{r.incomingPaused}</p>}
        <ul className="routines-webhooks-list">
          {routes.map(route => (
            <li className="routines-webhooks-row" key={route.name}>
              <span className="routines-webhooks-name">{route.name}</span>
              <span className="routines-webhooks-events">
                {route.events.length ? route.events.join(', ') : r.allEvents}
              </span>
              {!route.enabled && <StatusLabel>{r.routeOff}</StatusLabel>}
            </li>
          ))}
        </ul>
      </PageCard>
    </PageSection>
  )
}
