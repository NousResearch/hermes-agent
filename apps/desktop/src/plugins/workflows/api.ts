import { hermesApi, profileScoped } from '@/api/client'
import type { HermesApiRequest } from '@/global'

export type WorkflowRequest = <T>(path: string, method?: HermesApiRequest['method'], body?: unknown) => Promise<T>

export function workflowRequest(connection: string, profile: string): WorkflowRequest {
  return <T,>(suffix: string, method?: HermesApiRequest['method'], body?: unknown): Promise<T> => {
    const query = new URLSearchParams({ profile })
    return hermesApi<T>({
      ...profileScoped(profile), connectionId: connection,
      path: `/api/workflows${suffix}?${query}`, method, body
    })
  }
}
