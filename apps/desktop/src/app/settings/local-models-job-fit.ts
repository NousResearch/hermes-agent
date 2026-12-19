import type { LocalCatalogModel } from '@/types/hermes'

/** Jobs a user can check a local model against before downloading it. */
export const LOCAL_MODEL_JOBS = ['extraction', 'screenshots', 'tools', 'planning'] as const

export type LocalModelJob = (typeof LOCAL_MODEL_JOBS)[number]

/**
 * What the catalog can say about one job, from evidence only:
 * - `tested`: the build has what the job needs and Hermes ran this exact build end to end.
 * - `supported`: the build has what the job needs, but that build was not run end to end.
 * - `unsupported`: the build lacks a part the job needs (a screenshot job without an image adapter).
 * - `untested`: no evidence either way. Never read as a "no".
 */
export type LocalModelJobVerdict = 'supported' | 'tested' | 'unsupported' | 'untested'

function capable(model: Pick<LocalCatalogModel, 'quant_validated'>): LocalModelJobVerdict {
  return model.quant_validated === true ? 'tested' : 'supported'
}

type CatalogEvidence = Pick<LocalCatalogModel, 'quant_validated' | 'vision'>

// Each job reads only the fields that prove it. Every catalog build reads and writes text, so
// extraction is capable everywhere; screenshots need the image adapter; Hermes does not grade tool
// calling or multi-step planning, so those stay untested whatever else the build has.
const VERDICT_BY_JOB: Record<LocalModelJob, (model: CatalogEvidence) => LocalModelJobVerdict> = {
  extraction: capable,
  screenshots: model => (model.vision === true ? capable(model) : model.vision === false ? 'unsupported' : 'untested'),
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
