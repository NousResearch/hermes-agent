import type { ModelOptionsResult } from '@hermes/shared'
import { useQuery } from '@tanstack/react-query'
import type * as React from 'react'
import { useMemo } from 'react'

import type { HermesGateway } from '@/hermes'
import { quickModelOptions } from '@/lib/chat-runtime'
import {
  currentModelCapabilities,
  currentModelRetiresOn,
  findCatalogProvider,
  modelOptionsQueryKey,
  requestModelOptions
} from '@/lib/model-options'

import type { ChatBarState } from './composer/types'

interface ChatBarStateOptions {
  activeGatewayProfile: string
  activeSessionId: null | string
  currentModel: string
  currentProvider: string
  gateway: HermesGateway | null
  gatewayOpen: boolean
  modelMenuContent?: React.ReactNode
  modelOptionsOwnerConnectionId?: string
  modelOptionsProfile?: string
  reasoningMenuContent?: React.ReactNode
  requestModelOptionsForOwner?: <T>(method: string, params?: Record<string, unknown>) => Promise<T>
}

// The composer's model / tools / voice state, backed by the model-options query
// for the active session's profile.
export function useChatBarState({
  activeGatewayProfile,
  activeSessionId,
  currentModel,
  currentProvider,
  gateway,
  gatewayOpen,
  modelMenuContent,
  modelOptionsOwnerConnectionId,
  modelOptionsProfile,
  reasoningMenuContent,
  requestModelOptionsForOwner
}: ChatBarStateOptions): ChatBarState {
  const modelOptionsQuery = useQuery<ModelOptionsResult>({
    queryKey: modelOptionsQueryKey(
      modelOptionsProfile || activeGatewayProfile,
      activeSessionId,
      modelOptionsOwnerConnectionId
    ),
    queryFn: catalog =>
      requestModelOptions({
        catalog,
        gateway: gateway || undefined,
        profile: modelOptionsProfile || activeGatewayProfile,
        request: requestModelOptionsForOwner,
        sessionId: activeSessionId
      }),
    enabled: gatewayOpen
  })

  const quickModels = useMemo(
    () => quickModelOptions(modelOptionsQuery.data, currentProvider, currentModel),
    [currentModel, currentProvider, modelOptionsQuery.data]
  )

  const caps = currentModelCapabilities(modelOptionsQuery.data, currentProvider, currentModel)
  const supportsReasoning = caps?.reasoning
  const configuredEffort = caps?.configured_effort
  const supportsFast = caps ? Boolean(caps.fast) : undefined
  const supportsUltrafast = caps ? Boolean(caps.ultrafast) : undefined
  const contextWindow = caps?.context_window
  const listedModels = findCatalogProvider(modelOptionsQuery.data?.providers ?? [], currentProvider)?.models
  const retiresOn = currentModelRetiresOn(modelOptionsQuery.data, currentProvider, currentModel)

  return useMemo<ChatBarState>(
    () => ({
      model: {
        model: currentModel,
        provider: currentProvider,
        canSwitch: gatewayOpen,
        configuredEffort,
        contextWindow,
        listedModels,
        loading: !gatewayOpen || (!currentModel && !currentProvider),
        modelMenuContent,
        quickModels,
        reasoningMenuContent,
        retiresOn,
        supportsFast,
        supportsReasoning,
        supportsUltrafast
      },
      tools: {
        enabled: true,
        label: 'Add context'
      },
      voice: {
        enabled: true,
        active: false
      }
    }),
    [
      configuredEffort,
      contextWindow,
      currentModel,
      currentProvider,
      gatewayOpen,
      listedModels,
      modelMenuContent,
      quickModels,
      reasoningMenuContent,
      retiresOn,
      supportsFast,
      supportsReasoning,
      supportsUltrafast
    ]
  )
}
