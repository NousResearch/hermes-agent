/** Every webhook list read starts with this key, so one invalidation after a webhook write refreshes
 *  the Webhooks page and each routine's Incoming webhooks section together. */
export const WEBHOOKS_QUERY_ROOT = ['webhooks'] as const

/** A profile's routines as the create dialog and detail pane read them. Routine writes invalidate it
 *  (cron-actions.ts::mutateAndRefreshCronJobs), so a routine created a moment ago is offered. */
export const WEBHOOK_ROUTINES_QUERY_ROOT = ['webhook-routines'] as const
