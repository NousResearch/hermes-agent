import type { CronJob } from '@/types/cron'

import { useDeliveryLabel } from '../../routines/routine-detail'
import { deliveryTargets } from '../../routines/routine-model'

import { useAppPackCopy } from './app-pack-copy'

/** Where a routine's results go. Catalog agents can also send them to the Hermes Inbox. */
export function useMarketDelivery(): (job: CronJob) => string {
  const label = useDeliveryLabel()
  const { inbox } = useAppPackCopy()
  return job => {
    const targets = deliveryTargets(job.deliver)
    return targets.includes('inbox')
      ? targets.map(target => (target === 'inbox' ? inbox : label({ ...job, deliver: target }))).join(' · ')
      : label(job)
  }
}
