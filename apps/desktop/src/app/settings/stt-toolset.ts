import { useQuery } from '@tanstack/react-query'

import { getToolsetConfig, type ProfileScope, profileScopeKey } from '@/hermes'

/** Every agent's STT readiness query (autodetect, readiness and the off state read stt.*). */
export const STT_TOOLSET_QUERY_PREFIX = ['toolset-config', 'stt'] as const

export const sttToolsetQueryKey = (profile: ProfileScope) => [...STT_TOOLSET_QUERY_PREFIX, profileScopeKey(profile)]

export function useSttToolset(profile: ProfileScope, enabled: boolean) {
  const toolset = useQuery({
    queryKey: sttToolsetQueryKey(profile),
    queryFn: () => getToolsetConfig('stt', profile),
    enabled,
    staleTime: 30_000
  })

  // Until the backend replies, don't flash Local Whisper for a different automatic provider.
  const autoProvider = toolset.isPending ? 'none' : toolset.data?.stt_auto_provider

  return { autoProvider, toolset }
}
