import { useStore } from '@nanostores/react'
import { useQuery, useQueryClient } from '@tanstack/react-query'
import { type ReactElement, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { getWebAccessViewers, revokeWebAccessViewer, type WebAccessViewer, type WebAccessViewers } from '@/hermes'
import type { WebAccessViewersTranslations } from '@/i18n/types_gateway_host'
import { AlertTriangle } from '@/lib/icons'
import { notify } from '@/store/notifications'

import { ListRow, Pill } from './primitives'

// A device signs in from elsewhere at any time; keep the list about as fresh as the status above it.
const VIEWERS_POLL_MS = 10_000

/** The devices signed in to the web app on THIS machine, each with its account, scope and last
 *  contact, and a Sign out that ends that one device only. Sign-in methods whose devices share one
 *  credential say why none of theirs can be signed out alone. The list is the machine's: it is keyed
 *  by the connection the pane reads, and only the owner on this computer gets an answer. */
export function WebAccessViewersList({ v }: { v: WebAccessViewersTranslations }): ReactElement {
  const scope = JSON.stringify(useStore($apiRequestScope))

  return <ScopedViewers key={scope} scope={scope} v={v} />
}

function ScopedViewers({ scope, v }: { scope: string; v: WebAccessViewersTranslations }): ReactElement {
  const queryClient = useQueryClient()
  const key = ['web-access-viewers', scope]
  const current = () => JSON.stringify($apiRequestScope.get()) === scope
  const [pending, setPending] = useState<null | WebAccessViewer>(null)

  const { data, error } = useQuery({
    queryFn: () => {
      if (!current()) {
        throw new Error(v.failed)
      }

      return getWebAccessViewers()
    },
    queryKey: key,
    refetchInterval: VIEWERS_POLL_MS,
    retry: false,
    staleTime: 0
  })

  const revoke = async (viewer: WebAccessViewer): Promise<void> => {
    try {
      await revokeWebAccessViewer(viewer.id)
    } catch (err) {
      // Thrown into the dialog, which keeps it open with the reason.
      throw new Error(v.revokeFailed(err instanceof Error ? err.message : String(err)))
    } finally {
      void queryClient.invalidateQueries({ queryKey: key })
    }

    if (current()) {
      notify({ kind: 'success', message: v.revoked(viewer.device) })
    }
  }

  return (
    <>
      <ListRow description={v.intro} title={v.title} />
      <ViewerRows data={data} failed={Boolean(error) && !data} onSignOut={setPending} v={v} />
      <ConfirmDialog
        confirmLabel={v.signOut}
        description={pending ? v.confirmDescription(pending.device, pending.user) : undefined}
        destructive
        onClose={() => setPending(null)}
        onConfirm={async () => {
          if (pending && current()) {
            await revoke(pending)
          }
        }}
        open={pending !== null}
        title={pending ? v.confirmTitle(pending.device) : v.title}
      />
    </>
  )
}

type RowsProps = {
  data: undefined | WebAccessViewers
  failed: boolean
  onSignOut: (viewer: WebAccessViewer) => void
  v: WebAccessViewersTranslations
}

function ViewerRows({ data, failed, onSignOut, v }: RowsProps): ReactElement | null {
  if (failed) {
    return <ListRow description={v.failed} title={<Pill tone="warn">{v.title}</Pill>} />
  }

  if (!data) {
    return null
  }

  const shared = data.providers.filter(provider => !provider.individual_revocation)

  return (
    <>
      {data.viewers.length === 0 && <ListRow description={v.empty} title={v.title} />}
      {data.viewers.map(viewer => (
        <ViewerRow key={viewer.id} onSignOut={onSignOut} v={v} viewer={viewer} />
      ))}
      {shared.map(provider => (
        <ListRow
          description={v.sharedLimit(provider.provider)}
          key={provider.provider}
          title={
            <Pill tone="warn">
              <AlertTriangle />
              {provider.provider}
            </Pill>
          }
        />
      ))}
    </>
  )
}

type RowProps = { onSignOut: (viewer: WebAccessViewer) => void; v: WebAccessViewersTranslations; viewer: WebAccessViewer }

function ViewerRow({ onSignOut, v, viewer }: RowProps): ReactElement {
  const lastContact = new Date(viewer.last_contact * 1000).toLocaleString()

  return (
    <ListRow
      action={
        viewer.revoked ? (
          <Pill tone="muted">{v.signedOut}</Pill>
        ) : (
          <Button onClick={() => onSignOut(viewer)} size="sm" variant="outline">
            {v.signOut}
          </Button>
        )
      }
      description={
        <>
          <span className="block">{v.account(viewer.user, viewer.provider)}</span>
          {/* The backend grants one scope today: everything the signed-in account can do. */}
          <span className="block">{v.fullAccess}</span>
          <span className="block">
            {v.lastContact(lastContact)}
            {!viewer.revoked && viewer.open_sockets > 0 ? ` · ${v.openConnections(viewer.open_sockets)}` : ''}
          </span>
        </>
      }
      title={viewer.device}
    />
  )
}
