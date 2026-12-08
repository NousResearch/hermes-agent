import type { ApprovalJob } from '../types.js'

/** The jobs of a batched schedule card from a wire payload; fewer than two is a plain one-job card. */
export function approvalJobs(raw: unknown): ApprovalJob[] | undefined {
  if (!Array.isArray(raw)) {
    return undefined
  }

  const jobs = raw.flatMap(job =>
    job && typeof job === 'object' && Number.isInteger((job as ApprovalJob).index)
      ? [
          {
            index: (job as ApprovalJob).index,
            name: typeof (job as ApprovalJob).name === 'string' ? (job as ApprovalJob).name : '',
            summary: typeof (job as ApprovalJob).summary === 'string' ? (job as ApprovalJob).summary : ''
          }
        ]
      : []
  )

  return jobs.length >= 2 ? jobs : undefined
}

/**
 * The `include` an answer carries: the kept job indices on an allow of a batched card, else nothing.
 * An allow that keeps no job is sent as Deny by the caller: an empty list would save nothing yet answer
 * "allowed", while an absent one keeps every job.
 */
export function approvalInclude(
  jobs: ApprovalJob[] | undefined,
  kept: ReadonlySet<number>,
  choice: string
): number[] | undefined {
  return jobs && choice !== 'deny' ? jobs.map(j => j.index).filter(i => kept.has(i)) : undefined
}
