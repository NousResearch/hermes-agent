import { useQuery } from '@tanstack/react-query'
import type { ReactElement } from 'react'

import { getCustomEndpoints } from '@/hermes'
import { useI18n } from '@/i18n'
import { Plug } from '@/lib/icons'
import { isLoopbackPreviewUrl } from '@/lib/local-preview'
import { assertLocalModelsOwnerLive, localModelsKey, localModelsRequestScope } from '@/store/local-runtime-jobs'

import { useScopedLocalModelsOwner } from './local-models-owner'
import { LocalModelsSectionFrame } from './local-models-section'
import { ListRow } from './primitives'

interface EndpointModels {
  id: string
  name: string
  models: string[]
}

// Read the owning agent's saved IDs, not the renderer machine's servers. Keep
// endpoint URLs and credential previews out of this pane's query cache.
export function useLocalEndpointModels() {
  const owner = useScopedLocalModelsOwner()

  return useQuery({
    queryKey: localModelsKey(owner, 'endpoints'),
    queryFn: async (): Promise<EndpointModels[]> => {
      const { endpoints } = await getCustomEndpoints(localModelsRequestScope(owner))
      assertLocalModelsOwnerLive(owner)

      return endpoints
        .filter(endpoint => isLoopbackPreviewUrl(endpoint.base_url))
        .map(({ id, name, model, models }) => ({
          id,
          name,
          models: [...new Set([model, ...models].filter(Boolean))]
        }))
        .filter(endpoint => endpoint.models.length > 0)
    },
    // Custom Endpoints may have changed while this tab was closed.
    gcTime: 0,
    retry: false
  })
}

interface LocalModelsEndpointsSectionProps {
  endpoints: readonly EndpointModels[]
}

export function LocalModelsEndpointsSection({ endpoints }: LocalModelsEndpointsSectionProps): ReactElement {
  const { t } = useI18n()
  const copy = t.settings.localModels

  return (
    <LocalModelsSectionFrame icon={Plug} title={copy.endpointsTitle}>
      <p className="global-settings-card-body text-[length:var(--conversation-caption-font-size)] text-muted-foreground">
        {copy.endpointsDetail}
      </p>
      {endpoints.map(endpoint => (
        <ListRow
          below={
            <ul className="mt-1 space-y-1 break-all font-mono text-xs" dir="ltr">
              {endpoint.models.map(model => (
                <li key={model}>{model}</li>
              ))}
            </ul>
          }
          key={endpoint.id}
          title={endpoint.name}
          wide
        />
      ))}
    </LocalModelsSectionFrame>
  )
}
