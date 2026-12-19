import type { LocalCatalogModel } from '@/types/hermes'

/** Jobs a user can check a local model against before downloading it. */
export const LOCAL_MODEL_JOBS = ['extraction', 'screenshots', 'tools', 'planning'] as const

export type LocalModelJob = (typeof LOCAL_MODEL_JOBS)[number]

/**
 * What the catalog can say about one job, from evidence only:
 * - `supported`: the build has what the job needs (every build reads text; screenshots need the
 *   image adapter). The catalog's only test flag (`quant_validated`) is per build, not per job, so a
 *   job verdict never claims the job was tested; the separate build badge says whether the build ran.
 * - `unsupported`: the build lacks a part the job needs (a screenshot job without an image adapter).
 * - `untested`: no evidence either way. Never read as a "no".
 */
export type LocalModelJobVerdict = 'supported' | 'unsupported' | 'untested'

type CatalogEvidence = Pick<LocalCatalogModel, 'vision'>

// Each job reads only the fields that prove it. Every catalog build reads and writes text, so
// extraction is capable everywhere; screenshots need the image adapter; Hermes does not grade tool
// calling or multi-step planning, so those stay untested whatever else the build has.
const VERDICT_BY_JOB: Record<LocalModelJob, (model: CatalogEvidence) => LocalModelJobVerdict> = {
  extraction: () => 'supported',
  screenshots: model => (model.vision === true ? 'supported' : model.vision === false ? 'unsupported' : 'untested'),
  tools: () => 'untested',
  planning: () => 'untested'
}

export function catalogJobVerdict(model: CatalogEvidence, job: LocalModelJob): LocalModelJobVerdict {
  return VERDICT_BY_JOB[job](model)
}

/** A file the user added has no catalog evidence, so it is certified for no job. */
export function importedJobVerdict(): LocalModelJobVerdict {
  return 'untested'
}
