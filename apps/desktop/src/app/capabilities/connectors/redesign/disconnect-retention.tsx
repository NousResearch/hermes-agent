import type { ConnectorRetentionResult } from '@hermes/shared'
import { useQuery } from '@tanstack/react-query'

import { Button } from '@/components/ui/button'
import { type ProfileScope, profileScopeKey } from '@/hermes'
import { isMissingRpcMethod } from '@/lib/gateway-rpc'
import { queryClient } from '@/lib/query-client'

import { StatusLabel } from '../../../redesign/status-label'
import { connectorRetention } from '../data/rpc'

import { type ConnectionsCopy, useConnectionsCopy } from './connections-copy'

type Keeps = ConnectionsCopy['disconnect']['keeps']

/** Read fresh every time the confirmation opens: a chat may have used the app a moment ago. */
export function useConnectorRetention(scope: ProfileScope, slug: null | string) {
  return useQuery(
    {
      enabled: slug !== null,
      gcTime: 0,
      queryFn: () => connectorRetention(scope, slug ?? ''),
      queryKey: ['connector-retention', profileScopeKey(scope), slug ?? ''],
      retry: false,
      staleTime: 0
    },
    queryClient
  )
}

function KeepRow({ text, unknown }: { text: string; unknown?: string }) {
  return (
    <li className="flex items-start justify-between gap-3">
      <span>{text}</span>
      {unknown ? <StatusLabel tone="warn">{unknown}</StatusLabel> : null}
    </li>
  )
}

function conversationsRow(keeps: Keeps, appName: string, count: null | number) {
  // null: no transcript store yet, so the count is unknown; only a measured 0 says "none".
  if (count === null) {
    return { key: 'conversations', text: keeps.conversationsUnknown(appName), unknown: keeps.unknown }
  }

  return {
    key: 'conversations',
    text: count > 0 ? keeps.conversations(count, appName) : keeps.noConversations(appName)
  }
}

function rows(keeps: Keeps, appName: string, retention: ConnectorRetentionResult) {
  return [
    conversationsRow(keeps, appName, retention.conversations ?? null),
    { key: 'memory', text: keeps.memory(appName), unknown: keeps.unknown },
    ...(retention.memory_provider
      ? [{ key: 'provider', text: keeps.provider(retention.memory_provider), unknown: keeps.unknown }]
      : []),
    ...retention.plugins.map(plugin => ({ key: `plugin:${plugin}`, text: keeps.plugin(plugin), unknown: keeps.unknown }))
  ]
}

/** What the agent keeps from an app once it is disconnected: future reads stop, earlier ones stay.
 *  Counted where Hermes can know; marked unknown where an entry carries no source or another
 *  service holds it. An older backend without the read shows nothing. */
export function DisconnectRetention({
  appName,
  onOpenMemory,
  scope,
  slug
}: {
  appName: string
  /** Opens this agent's Memory settings; the link is left out where nothing can open them. */
  onOpenMemory?: () => void
  scope: ProfileScope
  slug: string
}) {
  const keeps = useConnectionsCopy().disconnect.keeps
  const retention = useConnectorRetention(scope, slug)

  if (retention.error !== null && isMissingRpcMethod(retention.error)) {
    return null
  }

  return (
    <section
      aria-label={keeps.title}
      className="mt-5 grid gap-2 text-[length:var(--portal-type-ui-size)] text-(--portal-text-secondary)"
      data-testid="disconnect-retention"
    >
      <h3 className="font-medium text-(--portal-text-primary)">{keeps.title}</h3>
      {retention.data ? (
        <>
          <ul className="grid gap-2">
            {rows(keeps, appName, retention.data).map(row => (
              <KeepRow key={row.key} text={row.text} unknown={row.unknown} />
            ))}
          </ul>
          {onOpenMemory ? (
            <div>
              <Button onClick={onOpenMemory} size="xs" type="button" variant="textStrong">
                {keeps.reviewMemory}
              </Button>
            </div>
          ) : null}
        </>
      ) : (
        <p>{retention.isError ? keeps.failed : keeps.checking}</p>
      )}
    </section>
  )
}
