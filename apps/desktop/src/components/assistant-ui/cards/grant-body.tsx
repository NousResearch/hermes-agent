import type { GrantData } from '@hermes/shared'
import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { answerCard, type ChatCard } from '@/store/cards'
import { notifyError } from '@/store/notifications'

import type { PortalGrantPage, PortalGrantPermissions, PortalGrantRequest } from '../../../../electron/portal-grants-types'

import { CardShell } from './card-shell'

function accessLabel({ delete: remove, read, watch, write }: PortalGrantPermissions): string {
  const changes = [read && 'Read', write && 'Write', remove && 'Delete'].filter(Boolean)
  const level = changes.length === 3 ? 'Full' : changes.join(' + ')

  return watch ? `${level} + Watch` : level
}

/**
 * Agent Grant. The backend's card only names the request. What is asked for, by which agent, and the accounts come from
 * the Portal over the person's own login, and Allow approves exactly that. The answer to the backend then only tells it
 * to look.
 */
export function GrantBody({ card, data }: { card: ChatCard; data: GrantData }) {
  const { data: read, isPending } = useQuery({
    gcTime: 0,
    queryFn: () => window.hermesDesktop?.portalGrants?.read(data.request_id) ?? null,
    queryKey: ['portal-grant', data.request_id],
    retry: 1
  })

  // A card that names another app than its request does is not one to approve from.
  const request = read?.kind === 'request' && read.request.connector === data.connector ? read.request : null

  return (
    <CardShell card={card}>
      {request ? (
        <GrantChoice card={card} data={data} request={request} />
      ) : (
        <AnswerOnPortal card={card} data={data} disabled={isPending} />
      )}
    </CardShell>
  )
}

/** This app holds no login that may answer: the Portal's page is where the person does. */
function AnswerOnPortal({ card, data, disabled }: { card: ChatCard; data: GrantData; disabled: boolean }) {
  const { t } = useI18n()
  const copy = t.connectors.grantCard
  const [page, setPage] = useState<null | PortalGrantPage>(null)

  return (
    <>
      {card.view.facts?.map(fact => (
        <p className="text-sm text-(--ui-text-secondary)" key={fact.label}>
          {fact.label}: {fact.value}
        </p>
      ))}
      {page ? (
        <p className="text-sm break-words text-(--ui-text-secondary)" role="status">
          {page === 'opened' ? copy.waiting : copy.otherPortal(data.approve_url)}
        </p>
      ) : null}
      <div className="flex gap-2">
        <Button disabled={disabled} onClick={() => void openUnreadRequest(data).then(setPage)} size="sm">
          {copy.review}
        </Button>
        <NotNow card={card} onPress={() => answerCard(card, 'not_now')} />
      </div>
    </>
  )
}

/** The Webapp has no login of its own: it is served by the agent, whose link is all it has. */
async function openUnreadRequest({ approve_url, request_id }: GrantData): Promise<PortalGrantPage> {
  const { openExternal, portalGrants } = window.hermesDesktop ?? {}

  if (portalGrants) {
    return portalGrants.openPage(request_id, approve_url)
  }

  void openExternal?.(approve_url)

  return 'opened'
}

interface GrantChoiceProps {
  card: ChatCard
  data: GrantData
  request: PortalGrantRequest
}

function GrantChoice({ card, data, request }: GrantChoiceProps) {
  const { t } = useI18n()
  const copy = t.connectors.grantCard
  const [accountId, setAccountId] = useState(request.accounts[0]?.id ?? '')
  const [saving, setSaving] = useState(false)

  // Answered in another window or on the web: the backend reads that by itself in a moment.
  if (request.status !== 'pending') {
    return <p className="text-sm text-(--ui-text-secondary)">{copy.answered}</p>
  }

  const allow = async () => {
    setSaving(true)

    try {
      await window.hermesDesktop?.portalGrants?.approve({
        accountId,
        permissions: request.permissions,
        requestId: data.request_id
      })
      answerCard(card, 'allow')
    } catch (error) {
      notifyError(error, copy.failed)
    } finally {
      setSaving(false)
    }
  }

  const refuse = async () => {
    setSaving(true)
    const status = await window.hermesDesktop?.portalGrants?.deny(data.request_id).catch(() => 'pending' as const)

    // Someone may have allowed it first, and that answer stands: let the backend look instead of saying no.
    answerCard(card, status === 'approved' ? 'allow' : 'not_now')
    setSaving(false)
  }

  if (request.accounts.length === 0) {
    return (
      <div className="grid gap-2">
        <p className="text-sm text-(--ui-text-secondary)">{copy.connectFirst(data.app)}</p>
        <div className="flex gap-2">
          <Button onClick={() => void window.hermesDesktop?.portalGrants?.openPage(data.request_id)} size="sm">
            {t.connectors.connect}
          </Button>
          <NotNow card={card} onPress={() => void refuse()} saving={saving} />
        </div>
      </div>
    )
  }

  return (
    <>
      <fieldset className="grid gap-1 text-sm">
        <legend className="sr-only">{copy.account}</legend>
        {request.accounts.map(account => (
          <label className="flex items-center gap-2" key={account.id}>
            {request.accounts.length > 1 ? (
              <input
                checked={account.id === accountId}
                name={card.card_id}
                onChange={() => setAccountId(account.id)}
                type="radio"
              />
            ) : null}
            <span>{account.label}</span>
            {account.mailbox ? <span className="text-(--ui-text-tertiary)">{account.mailbox}</span> : null}
          </label>
        ))}
      </fieldset>
      <p className="text-sm text-(--ui-text-secondary)">
        {copy.asks(request.agentName, accessLabel(request.permissions))}
      </p>
      <div className="flex gap-2">
        <Button disabled={saving || card.requestId === null} loading={saving} onClick={() => void allow()} size="sm">
          {copy.allow}
        </Button>
        <NotNow card={card} onPress={() => void refuse()} saving={saving} />
      </div>
    </>
  )
}

interface NotNowProps {
  card: ChatCard
  onPress: () => void
  saving?: boolean
}

function NotNow({ card, onPress, saving = false }: NotNowProps) {
  const { t } = useI18n()

  return (
    <Button disabled={saving || card.requestId === null} onClick={onPress} size="sm" variant="ghost">
      {t.connectors.skip}
    </Button>
  )
}
