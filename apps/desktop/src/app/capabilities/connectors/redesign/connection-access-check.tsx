import type { ConnectorCheckResult } from '@hermes/shared'
import { useState } from 'react'

import { Button } from '@/components/ui/button'
import { Checkbox } from '@/components/ui/checkbox'
import { CopyButton } from '@/components/ui/copy-button'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { Textarea } from '@/components/ui/textarea'
import type { ProfileScope } from '@/hermes'
import { useI18n } from '@/i18n'
import { relativeTime } from '@/lib/time'
import { cn } from '@/lib/utils'

import {
  checkableTools,
  type CheckFreshness,
  checkFreshness,
  checkKey,
  type CheckRequest,
  type CheckTool,
  sameRequest,
  useAccessChecks,
  useDraftReply,
  useRunAccessCheck
} from '../data/access-checks'
import { accountName } from '../data/join'
import type { AccountRow, ToolInput } from '../types'

import { useConnectionsCopy } from './connections-copy'

type CheckCopy = ReturnType<typeof useConnectionsCopy>['access']['check']

interface AccessCheckProps {
  /** Signed-in accounts only: a check never addresses a pending or expired one. */
  accounts: readonly AccountRow[]
  appName: string
  listing: readonly ToolInput[]
  listingReady: boolean
  onReconnect: (account: AccountRow) => void
  profile: ProfileScope
  slug: string
  /** Write tools of the app this agent may use; it says nothing about what the chosen account may send. */
  writeTools: number
}

const META = 'text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)'
const ROW = 'border-t border-(--portal-stroke-divider) py-1'
// Statuses where the chosen account is the one to repair; Hermes never offers another account instead.
const RECONNECT = new Set<ConnectorCheckResult['status']>(['not_signed_in', 'unconfirmed', 'wrong_account'])

function freshnessText(copy: CheckCopy, fresh: CheckFreshness, locale: string) {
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
  const access = useConnectionsCopy().access
  const copy = access.check
  const { locale } = useI18n()
  const checks = useAccessChecks(profile, slug)
  const [open, setOpen] = useState(false)
  const tools = checkableTools(checks.itemTools, listing)
  // Refused before anything is sent: no tool Hermes trusts to read exactly one item. An empty listing
  // is not that: the card already says no tools were found, and Hermes may have a test once they are.
  const refused =
    !checks.loading &&
    !checks.failed &&
    listingReady &&
    tools.length === 0 &&
    (checks.itemTools.length === 0 || listing.length > 0)

  return (
    <li className={ROW} data-access-check={refused ? 'refused' : open ? 'open' : 'idle'}>
      <div className="flex items-start gap-3">
        <div className="min-w-0 flex-1">
          <p className="text-(--portal-text-primary)">{copy.title}</p>
          {/* Unknown is not untested: without the records, no account line claims either. */}
          {checks.failed ? (
            <p className={META} data-check-history="failed">
              {copy.historyFailed}
            </p>
          ) : (
            accounts.map(account => (
              <p className={META} data-check-account={checkKey(account)} key={account.connection_id}>
                {accountName(account)}:{' '}
                {freshnessText(copy, checkFreshness(checks.records.get(checkKey(account)), Date.now()), locale)}
              </p>
            ))
          )}
          {refused ? <p className={META}>{copy.noCheck(appName)}</p> : null}
        </div>
        {checks.failed ? (
          <Button className="shrink-0" onClick={checks.retry} size="inline" variant="textStrong">
            {access.retry}
          </Button>
        ) : null}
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
  tools: CheckTool[]
}

function CheckForm({ accounts, appName, onCancel, onReconnect, profile, slug, tools, writeTools }: CheckFormProps) {
  const copy = useConnectionsCopy().access.check
  const run = useRunAccessCheck(profile, slug)
  // With two or more accounts nothing is preselected: the user names the account every time.
  const [accountId, setAccountId] = useState<null | string>(accounts.length === 1 ? accounts[0].connection_id : null)
  const [tool, setTool] = useState(tools[0].tool.slug)
  const [item, setItem] = useState('')
  const [consent, setConsent] = useState(false)
  const account = accounts.find(row => row.connection_id === accountId) ?? null
  const argument = tools.find(row => row.tool.slug === tool)?.argument ?? ''
  const request: CheckRequest | null = account
    ? { connection_id: account.connection_id, item: item.trim(), tool }
    : null
  const ready = request !== null && request.item !== '' && consent && !run.isPending
  // A result describes the request it answered: any edit (even while it was in flight) hides it.
  const submitted = run.data && sameRequest(run.variables, request) ? run.variables : undefined

  // Consent names one account and one item, so changing either asks again.
  const edit = (apply: () => void) => {
    apply()
    setConsent(false)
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
              onClick={() => edit(() => setAccountId(row.connection_id))}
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
        <Select onValueChange={next => edit(() => setTool(next))} value={tool}>
          <SelectTrigger aria-label={copy.tool}>
            <SelectValue />
          </SelectTrigger>
          <SelectContent>
            {tools.map(row => (
              <SelectItem key={row.tool.slug} value={row.tool.slug}>
                {row.tool.name || row.tool.slug}
              </SelectItem>
            ))}
          </SelectContent>
        </Select>
      </label>
      <Input
        aria-label={copy.item(argument)}
        onChange={event => edit(() => setItem(event.target.value))}
        placeholder={copy.item(argument)}
        value={item}
      />
      <label className="flex items-start gap-2">
        <Checkbox checked={consent} onCheckedChange={next => setConsent(next === true)} />
        <span className={META}>{copy.consent(account ? accountName(account) : copy.pickAccount)}</span>
      </label>
      <div className="flex items-center gap-2">
        <Button disabled={!ready} loading={run.isPending} onClick={() => request && run.mutate(request)} size="sm">
          {copy.run}
        </Button>
        <Button onClick={onCancel} size="sm" variant="ghost">
          {copy.cancel}
        </Button>
      </div>
      {submitted && run.data && account ? (
        <CheckOutcome
          account={account}
          appName={appName}
          argument={argument}
          onReconnect={onReconnect}
          profile={profile}
          request={submitted}
          result={run.data}
          slug={slug}
          writeTools={writeTools}
        />
      ) : null}
      {run.isError && sameRequest(run.variables, request) ? (
        <p className={cn(META, 'text-(--portal-text-danger)')}>{copy.result.failed('', '')}</p>
      ) : null}
    </div>
  )
}

interface CheckOutcomeProps {
  account: AccountRow
  appName: string
  argument: string
  onReconnect: (account: AccountRow) => void
  profile: ProfileScope
  /** The request this result answered: the draft reads exactly this, never the form's later values. */
  request: CheckRequest
  result: ConnectorCheckResult
  slug: string
  writeTools: number
}

function StatusLine({ account, result }: { account: AccountRow; result: ConnectorCheckResult }) {
  const copy = useConnectionsCopy().access.check
  const ok = result.status === 'ok'

  return (
    <p className={ok ? 'text-(--portal-text-primary)' : 'text-(--portal-text-danger)'}>
      {copy.result[result.status](accountName(account), result.answered_by ?? '')}
    </p>
  )
}

function ReconnectLine({ account, onReconnect }: { account: AccountRow; onReconnect: (account: AccountRow) => void }) {
  const copy = useConnectionsCopy().access.check

  return (
    <div className="flex items-center gap-2">
      <p className={cn(META, 'min-w-0 flex-1')}>{copy.noSwitch(accountName(account))}</p>
      <Button onClick={() => onReconnect(account)} size="sm" variant="ghost">
        {copy.reconnect(accountName(account))}
      </Button>
    </div>
  )
}

function CheckOutcome(props: CheckOutcomeProps) {
  const { account, onReconnect, result } = props
  const copy = useConnectionsCopy().access.check
  const draft = useDraftReply(props.profile, props.slug)
  const drafted = draft.data && sameRequest(draft.variables, props.request) ? draft.data : undefined
  // The draft read the item again: its outcome is the account's current one and replaces the test's,
  // so a success never stays on screen beside the failure that followed it.
  const latest = drafted?.check ?? result

  return (
    <div
      className="grid gap-1"
      data-check-status={latest.status}
      // A draft whose read failed is blocked; a written one marks itself unsent below.
      data-draft={drafted && drafted.check.status !== 'ok' ? 'blocked' : undefined}
      role="status"
    >
      <StatusLine account={account} result={latest} />
      {/* Offered again when the model wrote nothing: the read still stands, so a retry is one click. */}
      {latest.status === 'ok' && !drafted?.draft ? (
        <div className="flex items-center gap-2">
          <p className={cn(META, 'min-w-0 flex-1')}>{copy.draftHint}</p>
          <Button loading={draft.isPending} onClick={() => draft.mutate(props.request)} size="sm" variant="secondary">
            {copy.draft(accountName(account))}
          </Button>
        </div>
      ) : null}
      {draft.isError ? <p className={cn(META, 'text-(--portal-text-danger)')}>{copy.draftFailed}</p> : null}
      {drafted?.check.status === 'ok' ? <DraftPreview {...props} drafted={drafted} /> : null}
      {RECONNECT.has(latest.status) ? <ReconnectLine account={account} onReconnect={onReconnect} /> : null}
    </div>
  )
}

interface DraftPreviewProps extends CheckOutcomeProps {
  drafted: NonNullable<ReturnType<typeof useDraftReply>['data']>
}

function DraftPreview({ account, appName, argument, drafted, request, writeTools }: DraftPreviewProps) {
  const copy = useConnectionsCopy().access.check
  const name = accountName(account)

  if (!drafted.draft) {
    return <p className={cn(META, 'text-(--portal-text-danger)')}>{copy.draftFailed}</p>
  }

  return (
    <div className="mt-1 grid gap-1" data-draft="unsent">
      <p className="text-(--portal-text-primary)">{copy.draftTitle}</p>
      <p className={META}>{copy.provenance(name, appName, argument, request.item)}</p>
      <Textarea aria-label={copy.draftTitle} className="min-h-28" readOnly value={drafted.draft} />
      <div className="flex items-center gap-2">
        <p className={cn(META, 'min-w-0 flex-1')}>
          {writeTools > 0 ? copy.sendUnverified(name, appName) : copy.draftOnly(appName)}
        </p>
        <CopyButton buttonSize="sm" label={copy.copyDraft} showLabel text={drafted.draft} />
      </div>
    </div>
  )
}
