import type { ReactElement } from 'react'

import { Tip } from '@/components/ui/tooltip'
import type { LocalCatalogModel } from '@/types/hermes'

import { type LocalModelsActionScope, useLocalModelsActionScope } from './local-models-actions'
import {
  catalogJobVerdict,
  importedJobVerdict,
  type LocalModelJob,
  type LocalModelJobVerdict
} from './local-models-job-fit'
import { Pill } from './primitives'

type LocalModelsCopy = LocalModelsActionScope['copy']
type PillTone = 'destructive' | 'muted' | 'warn'

const VERDICT_PILL: Record<LocalModelJobVerdict, readonly [label: keyof LocalModelsCopy, tone: PillTone]> = {
  supported: ['jobFitSupported', 'muted'],
  unsupported: ['jobFitUnsupported', 'destructive'],
  untested: ['jobFitUntested', 'warn']
}

const JOB_NAME: Record<LocalModelJob, keyof LocalModelsCopy> = {
  extraction: 'jobExtraction',
  screenshots: 'jobScreenshots',
  tools: 'jobTools',
  planning: 'jobPlanning'
}

function verdictTip(copy: LocalModelsCopy, verdict: LocalModelJobVerdict, imported: boolean): string {
  if (imported) {
    return copy.jobFitImportedTip
  }

  const tips: Record<LocalModelJobVerdict, string> = {
    supported: copy.jobFitSupportedTip,
    unsupported: copy.jobFitUnsupportedScreenshotsTip,
    untested: copy.jobFitUntestedTip
  }

  return tips[verdict]
}

interface JobFitPillProps {
  job: LocalModelJob
  verdict: LocalModelJobVerdict
  imported?: boolean
}

// The chosen job's verdict for a row, shown before any download. It never disables the row:
// a text-only build stays downloadable for text jobs, and an "untested" verdict is not a "no".
function JobFitPill({ job, verdict, imported = false }: JobFitPillProps): ReactElement {
  const { copy } = useLocalModelsActionScope()
  const [label, tone] = VERDICT_PILL[verdict]

  return (
    <Tip label={verdictTip(copy, verdict, imported)}>
      <Pill data-job={job} data-slot="local-model-job-fit" data-verdict={verdict} tone={tone}>
        {`${copy[JOB_NAME[job]] as string}: ${copy[label] as string}`}
      </Pill>
    </Tip>
  )
}

interface CatalogJobFitProps {
  model: LocalCatalogModel
  /** The job the user is checking fit for; null shows nothing. */
  fitJob: LocalModelJob | null
}

export function CatalogJobFit({ model, fitJob }: CatalogJobFitProps): ReactElement | null {
  return fitJob ? <JobFitPill job={fitJob} verdict={catalogJobVerdict(model, fitJob)} /> : null
}

// A file the user added has no catalog evidence: its verdict is the same for every job.
export function ImportedJobFit({ fitJob }: { fitJob: LocalModelJob | null }): ReactElement | null {
  if (!fitJob) {
    return null
  }

  return (
    <span className="mt-1.5 flex flex-wrap items-center gap-1.5">
      <JobFitPill imported job={fitJob} verdict={importedJobVerdict()} />
    </span>
  )
}
