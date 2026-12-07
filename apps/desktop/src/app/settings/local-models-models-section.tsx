import { useQuery } from '@tanstack/react-query'
import { type ReactElement, useState } from 'react'

import { Button } from '@/components/ui/button'
import { getGlobalModelInfo } from '@/hermes'
import { useI18n } from '@/i18n'
import { Download, Plus, Search } from '@/lib/icons'
import { localModelsKey, type LocalModelsOwner, localModelsRequestScope } from '@/store/local-runtime-jobs'
import type { LocalCatalogModel, LocalModelsStatus, LocalRuntimeJob } from '@/types/hermes'
import type { LocalEngineView } from '@/types/local-engines'

import { AddModelDialog } from './local-models-add-model-dialog'
import { LOCAL_MODEL_BROWSE_ID } from './local-models-browse'
import { EngineModelRow } from './local-models-engine-model-row'
import { LLAMACPP_ENGINE, visibleEngineModels } from './local-models-engines-section'
import { CatalogModelRow, SideloadedModelRow } from './local-models-model-rows'
import { useScopedLocalModelsOwner } from './local-models-owner'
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

/**
 * The profile's configured default model id (an engine's Use persists `<engine>:<model>`), read for the
 * active pill. Keyed under the owner so refreshLocalModels re-reads it after a Use settles.
 */
function useDefaultModelId(): string | undefined {
  const owner: LocalModelsOwner = useScopedLocalModelsOwner()

  const { data } = useQuery({
    queryKey: localModelsKey(owner, 'default-model'),
    queryFn: async (): Promise<string> => (await getGlobalModelInfo(localModelsRequestScope(owner))).model,
    retry: false
  })

  return data
}

export interface LocalModelsModelsSectionProps {
  status: LocalModelsStatus
  catalog: LocalCatalogModel[]
  jobs: readonly LocalRuntimeJob[]
  lastError: LocalRuntimeJob | undefined
  engines: readonly LocalEngineView[]
}

export function LocalModelsModelsSection({
  status,
  catalog,
  jobs,
  lastError,
  engines
}: LocalModelsModelsSectionProps): ReactElement {
  const { t } = useI18n()
  const copy = t.settings.localModels
  const hasRecommendation = catalog.some(c => c.recommended)
  const sortedCatalog = [...catalog].sort((a, b) => fitRank(a) - fitRank(b))
  const [addOpen, setAddOpen] = useState<boolean>(false)
  const defaultModel: string | undefined = useDefaultModelId()
  // llama.cpp's models keep the catalog/sideloaded rows above; only plugin engines add rows here.
  const pluginEngines = engines.filter(engine => engine.name !== LLAMACPP_ENGINE)
  const engineModelCount = pluginEngines.reduce((count, engine) => count + visibleEngineModels(engine).length, 0)

  return (
    <LocalModelsSectionFrame
      aside={
        <Button onClick={() => setAddOpen(true)} size="sm" variant="outline">
          <Plus />
          {copy.addModel}
        </Button>
      }
      icon={Download}
      meta={`${catalog.length + engineModelCount}`}
      title={copy.modelsTitle}
    >
      <AddModelDialog engines={engines} onOpenChange={setAddOpen} open={addOpen} />

      {!hasRecommendation && (
        <ListRow
          action={
            <Button
              onClick={() =>
                document.getElementById(LOCAL_MODEL_BROWSE_ID)?.scrollIntoView({ behavior: 'smooth', block: 'start' })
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

      <div className="grid gap-1 global-settings-card-body">
        {sortedCatalog.map(model => (
          <CatalogModelRow jobs={jobs} key={model.id} model={model} status={status} />
        ))}

        {status.models
          .filter(m => !catalog.some(c => c.downloaded_model_id === m.id || c.model_id === m.id))
          .map(m => (
            <SideloadedModelRow jobs={jobs} key={m.id} model={m} status={status} />
          ))}

        {pluginEngines.flatMap(engine =>
          visibleEngineModels(engine).map(model => (
            <EngineModelRow
              active={defaultModel === model.qualified_id}
              engine={engine}
              jobs={jobs}
              key={model.qualified_id}
              model={model}
            />
          ))
        )}
      </div>

      {lastError?.kind === 'model-download' && (
        <p className="global-settings-card-body text-[0.75rem] text-destructive">{lastError.error}</p>
      )}
    </LocalModelsSectionFrame>
  )
}
