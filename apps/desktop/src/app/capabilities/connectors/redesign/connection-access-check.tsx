import type { ConnectorCheckResult } from '@hermes/shared'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { relativeTime } from '@/lib/time'
import { cn } from '@/lib/utils'

import {
  checkableTools,
  type CheckFreshness,
  checkFreshness,
  checkKey,
  useAccessChecks,
  useRunAccessCheck
} from '../data/access-checks'
import { accountName } from '../data/join'
import type { AccountRow, ToolInput } from '../types'

import { useConnectionsCopy } from './connections-copy'

/** A reply the user asked Hermes to draft from the item a check just read, as that one account. */
export interface DraftRequest {
  account: string
  field: string
  value: string
}

/** Opens a new chat in the drawer's agent with the draft request in its composer, unsent: the user
 *  reads it and sends it. Never over words already typed there. */
export async function startDraftChat(scope: ProfileScope, prompt: string) {
  const route = scope instanceof Object ? scope : { connectionId: null, profile: scope }
  // Loaded on click: the chat and composer stores are not the Connections drawer's to import.
  const [{ startSimplifiedAgentSession }, { $composerDraft, setComposerDraft }] = await Promise.all([
    import('../../../chat/sidebar/simplified-new-session-model'),
    import('@/store/composer')
  ])

  startSimplifiedAgentSession({ connectionId: route.connectionId ?? null, profile: route.profile ?? '' })
  window.setTimeout(() => {
    if (!$composerDraft.get().trim()) {
      setComposerDraft(prompt)
    }
  }, 300)
}

interface AccessCheckProps {
  /** Signed-in accounts only: a check never addresses a pending or expired one. */
  accounts: readonly AccountRow[]
  appName: string
  listing: readonly ToolInput[]
  listingReady: boolean
  onDraft: (request: DraftRequest) => void
  onReconnect: (account: AccountRow) => void
  profile: ProfileScope
  slug: string
  writeTools: number
}

const META = 'text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)'
const ROW = 'border-t border-(--portal-stroke-divider) py-1'

function freshnessText(
  copy: ReturnType<typeof useConnectionsCopy>['access']['check'],
  fresh: CheckFreshness,
  locale: string
) {
  switch (fresh.kind) {
    case 'current':
      return copy.current(relativeTime(fresh.at, Date.now(), locale))
    case 'expired':
      return copy.expired(relativeTime(fresh.at, Date.now(), locale))
    case 'failed':
      return copy.lastFailed
    case 'never':
      return copy.never
  }
}

export function AccessCheck(props: AccessCheckProps) {
  const { accounts, appName, listing, listingReady, profile, slug } = props
  const copy = useConnectionsCopy().access.check
  const { locale } = useI18n()
  const checks = useAccessChecks(profile, slug)
  const [open, setOpen] = useState(false)
  const tools = checkableTools(checks.readTools, listing)
  // Refused before anything is sent: no tool Hermes trusts to only read.
  const refused = !checks.loading && !checks.failed && listingReady && tools.length === 0

  return (
    <li className={ROW} data-access-check={refused ? 'refused' : open ? 'open' : 'idle'}>
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <p className="text-(--portal-text-primary)">{copy.title}</p>
          {accounts.map(account => (
            <p className={META} data-check-account={checkKey(account)} key={account.connection_id}>
              {accountName(account)}:{' '}
              {freshnessText(copy, checkFreshness(checks.records.get(checkKey(account)), Date.now()), locale)}
            </p>
          ))}
          {refused ? <p className={META}>{copy.noCheck(appName)}</p> : null}
        </div>
        {!refused && !open && tools.length > 0 ? (
          <Button className="shrink-0" onClick={() => setOpen(true)} size="inline" variant="textStrong">
            {copy.start}
          </Button>
        ) : null}
      </div>
      {open && tools.length > 0 ? <CheckForm {...props} onCancel={() => setOpen(false)} tools={tools} /> : null}
    </li>
  )
}

interface CheckFormProps extends AccessCheckProps {
  onCancel: () => void
  tools: ToolInput[]
}

function CheckForm({
  accounts,
  appName,
  onCancel,
  onDraft,
  onReconnect,
  profile,
  slug,
  tools,
  writeTools
}: CheckFormProps) {
  const copy = useConnectionsCopy().access.check
  const run = useRunAccessCheck(profile, slug)
  // With two or more accounts nothing is preselected: the user names the account every time.
  const [accountId, setAccountId] = useState<null | string>(accounts.length === 1 ? accounts[0].connection_id : null)
  const [tool, setTool] = useState(tools[0].slug)
  const [field, setField] = useState('')
  const [value, setValue] = useState('')
  const [consent, setConsent] = useState(false)
  const account = accounts.find(row => row.connection_id === accountId) ?? null
  const ready = account !== null && consent && !run.isPending && (field.trim() === '') === (value.trim() === '')

  const submit = () => {
    if (!account || !ready) {
      return
    }

    run.mutate({
      account: accounts.length === 1 && !account.alias ? null : (account.alias ?? null),
      arguments: field.trim() ? { [field.trim()]: value.trim() } : {},
      tool
    })
  }

  return (
    <div className="mt-2 grid gap-2" data-check-form="">
      {accounts.length > 1 ? (
        <div aria-label={copy.account} className="flex flex-wrap items-center gap-2" role="group">
          <span className={META}>{copy.account}</span>
          {accounts.map(row => (
            <Button
              aria-pressed={row.connection_id === accountId}
              key={row.connection_id}
              onClick={() => {
                setAccountId(row.connection_id)
                run.reset()
              }}
              size="sm"
              variant={row.connection_id === accountId ? 'secondary' : 'ghost'}
            >
              {accountName(row)}
            </Button>
          ))}
        </div>
      ) : null}
      <label className="grid gap-1">
        <span className={META}>{copy.tool}</span>
        <Select onValueChange={setTool} value={tool}>
          <SelectTrigger aria-label={copy.tool}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {tools.map(row => (
              <SelectItem key={row.slug} value={row.slug}>
                {row.name || row.slug}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </label>
      <div className="grid grid-cols-2 gap-2">
        <Input
          aria-label={copy.field}
          onChange={event => setField(event.target.value)}
          placeholder={copy.field}
          value={field}
        />
        <Input
          aria-label={copy.value}
          onChange={event => setValue(event.target.value)}
          placeholder={copy.value}
          value={value}
        />
      </div>
      <label className="flex items-start gap-2">
        <Checkbox checked={consent} onCheckedChange={next => setConsent(next === true)} />
        <span className={META}>{copy.consent(account ? accountName(account) : copy.pickAccount)}</span>
      </label>
      <div className="flex items-center gap-2">
        <Button disabled={!ready} loading={run.isPending} onClick={submit} size="sm">
          {copy.run}
        </Button>
        <Button onClick={onCancel} size="sm" variant="ghost">
          {copy.cancel}
        </Button>
      </div>
      {run.data && account ? (
        <CheckOutcome
          account={account}
          appName={appName}
          draft={
            field.trim()
              ? { account: account.alias ?? accountName(account), field: field.trim(), value: value.trim() }
              : null
          }
          onDraft={onDraft}
          onReconnect={onReconnect}
          result={run.data}
          writeTools={writeTools}
        />
      ) : null}
      {run.isError ? <p className={cn(META, 'text-(--portal-text-danger)')}>{copy.result.failed('', '')}</p> : null}
    </div>
  )
}

interface CheckOutcomeProps {
  account: AccountRow
  appName: string
  draft: DraftRequest | null
  onDraft: (request: DraftRequest) => void
  onReconnect: (account: AccountRow) => void
  result: ConnectorCheckResult
  writeTools: number
}

function CheckOutcome({ account, appName, draft, onDraft, onReconnect, result, writeTools }: CheckOutcomeProps) {
  const copy = useConnectionsCopy().access.check
  const ok = result.status === 'ok'

  return (
    <div className="grid gap-1" data-check-status={result.status} role="status">
      <p className={ok ? 'text-(--portal-text-primary)' : 'text-(--portal-text-danger)'}>
        {copy.result[result.status](accountName(account), result.answered_by ?? '')}
      </p>
      {ok && draft ? (
        <div className="flex items-center gap-2">
          <p className={cn(META, 'min-w-0 flex-1')}>{writeTools > 0 ? copy.draftUnsent : copy.draftOnly(appName)}</p>
          <Button onClick={() => onDraft(draft)} size="sm" variant="secondary">
            {copy.draft(accountName(account))}
          </Button>
        </div>
      ) : null}
      {result.status === 'not_signed_in' || result.status === 'wrong_account' ? (
        <div className="flex items-center gap-2">
          <p className={cn(META, 'min-w-0 flex-1')}>{copy.noSwitch(accountName(account))}</p>
          <Button onClick={() => onReconnect(account)} size="sm" variant="ghost">
            {copy.reconnect(accountName(account))}
          </Button>
        </div>
      ) : null}
    </div>
  )
}
