import { hermesApi, profileScoped } from '@/api/client'
import type { HermesApiRequest } from '@/global'

/** Send requests against one profile on one gateway for the lifetime of the page. */
export type WorkflowRequest = <T>(path: string, method?: HermesApiRequest['method'], body?: unknown) => Promise<T>

/** Capture both parts of the owner route so polling and mutations follow the same backend. */
export function workflowRequest(connection: string, profile: string): WorkflowRequest {
  return <T>(suffix: string, method?: HermesApiRequest['method'], body?: unknown): Promise<T> => {
    const query = new URLSearchParams({ profile })
    return hermesApi<T>({
      ...profileScoped(profile),
      connectionId: connection,
      path: `/api/workflows${suffix}?${query}`,
      method,
      body
    })
  }
}
