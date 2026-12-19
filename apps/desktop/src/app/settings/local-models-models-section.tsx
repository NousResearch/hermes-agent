import { type ReactElement, useState } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { Download, Search } from '@/lib/icons'
import type { LocalCatalogModel, LocalModelsStatus, LocalRuntimeJob } from '@/types/hermes'

import { LOCAL_MODEL_JOBS, type LocalModelJob } from './local-models-job-fit'
import { CatalogModelRow, SideloadedModelRow } from './local-models-model-rows'
import { LocalModelsSectionFrame } from './local-models-section'
import { ListRow } from './primitives'

// Catalog display order: what runs well leads. Resident (all on GPU)
// first, then spilled (works, slower), then doesn't-fit; catalog order
// (recommended first) holds within each band.
function fitRank(model: LocalCatalogModel): number {
  if (model.fits && !model.spilled) {
    return 0
  }

  if (model.fits) {
    return 1
  }

  return 2
}

type LocalModelsCopy = ReturnType<typeof useI18n>['t']['settings']['localModels']

const JOB_CHOICE_LABEL: Record<LocalModelJob, keyof LocalModelsCopy> = {
  extraction: 'jobExtraction',
  screenshots: 'jobScreenshots',
  tools: 'jobTools',
  planning: 'jobPlanning'
}

interface JobFitPickerProps {
  copy: LocalModelsCopy
  value: LocalModelJob | null
  onChange: (job: LocalModelJob | null) => void
}

// Choose a job to see, on every row and before any download, whether the build can do it,
// can't, or hasn't been checked. Hardware fit stays on its own pill.
function JobFitPicker({ copy, value, onChange }: JobFitPickerProps): ReactElement {
  const choices: [LocalModelJob | null, string][] = [
    [null, copy.jobAny],
    ...LOCAL_MODEL_JOBS.map((job): [LocalModelJob, string] => [job, copy[JOB_CHOICE_LABEL[job]] as string])
  ]

  return (
    <div
      aria-label={copy.jobFitLabel}
      className="global-settings-card-body flex flex-wrap items-center gap-1.5 text-[0.75rem] text-muted-foreground"
      data-slot="local-model-job-picker"
      role="group"
    >
      <span className="mr-1">{copy.jobFitLabel}</span>

      {choices.map(([job, label]) => (
        <Button
          aria-pressed={value === job}
          data-job={job ?? 'any'}
          key={job ?? 'any'}
          onClick={() => onChange(job)}
          size="xs"
          variant={value === job ? 'secondary' : 'ghost'}
        >
          {label}
        </Button>
      ))}
    </div>
  )
}

export interface LocalModelsModelsSectionProps {
  status: LocalModelsStatus
  catalog: LocalCatalogModel[]
  jobs: readonly LocalRuntimeJob[]
  lastError: LocalRuntimeJob | undefined
}

export function LocalModelsModelsSection({
  status,
  catalog,
  jobs,
  lastError
}: LocalModelsModelsSectionProps): ReactElement {
  const { t } = useI18n()
  const copy = t.settings.localModels
  const hasRecommendation = catalog.some(c => c.recommended)
  const sortedCatalog = [...catalog].sort((a, b) => fitRank(a) - fitRank(b))
  const [fitJob, setFitJob] = useState<LocalModelJob | null>(null)

  return (
    <LocalModelsSectionFrame icon={Download} meta={`${catalog.length}`} title={copy.modelsTitle}>
      {!hasRecommendation && (
        <ListRow
          action={
            <Button
              onClick={() =>
                document.getElementById('local-model-browse')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
              }
              size="sm"
            >
              <Search />
              {copy.noRecommendationAction}
            </Button>
          }
          description={copy.noRecommendationDetail}
          title={copy.noRecommendationTitle}
        />
      )}

      <JobFitPicker copy={copy} onChange={setFitJob} value={fitJob} />

      <div className="grid gap-1 global-settings-card-body">
        {sortedCatalog.map(model => (
          <CatalogModelRow fitJob={fitJob} jobs={jobs} key={model.id} model={model} status={status} />
        ))}

        {status.models
          .filter(m => !catalog.some(c => c.downloaded_model_id === m.id || c.model_id === m.id))
          .map(m => (
            <SideloadedModelRow fitJob={fitJob} jobs={jobs} key={m.id} model={m} status={status} />
          ))}
      </div>

      {lastError?.kind === 'model-download' && (
        <p className="global-settings-card-body text-[0.75rem] text-destructive">{lastError.error}</p>
      )}
    </LocalModelsSectionFrame>
  )
}
