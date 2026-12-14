import { Button } from '@/components/ui/button'
import type { ProfileScope } from '@/hermes'

import { checkAccounts } from '../data/access-checks'
import { accountName } from '../data/join'
import type { ConnectorToolsView } from '../data/queries'
import type { AccountRow, ToolInput } from '../types'

import { AccessCheck, type DraftRequest } from './connection-access-check'
import { CARD, CARD_TITLE } from './connection-sheet-parts'
import { useConnectionsCopy } from './connections-copy'

/** What a connected hosted app's tool listing says about it, apart from its sign-in.
 *  A valid sign-in whose listing came back empty or failed is neither healthy nor expired;
 *  a refresh that failed after an earlier listing is `stale`, not a fresh `found`. */
export type ToolsAccess = 'failed' | 'found' | 'loading' | 'none' | 'signedOut' | 'stale'

const STATUS_ACCESS: Record<NonNullable<ConnectorToolsView['status']>, ToolsAccess> = {
  gone: 'failed',
  loading: 'loading',
  needsAuth: 'failed',
  off: 'failed',
  signedOut: 'signedOut',
  unavailable: 'failed'
}

type ListingView = Pick<ConnectorToolsView, 'stale' | 'status' | 'tools'>

export function toolsAccess(view: ListingView): ToolsAccess {
  if (view.status !== null) {
    return STATUS_ACCESS[view.status]
  }

  const found = view.tools.some(tool => !tool.deprecated)

  if (view.stale) {
    return found ? 'stale' : 'failed'
  }

  return found ? 'found' : 'none'
}

/** A signed-in hosted app whose tools are not confirmed: its header says "Signed in", not "Connected".
 *  Only an active account counts as signed in; a pending, failed or expired one never does. */
export const toolsUnconfirmed = (hostedConnected: boolean, accounts: readonly AccountRow[], view: ListingView) =>
  hostedConnected && checkAccounts(accounts).length > 0 && toolsAccess(view) !== 'found'

/** Write tools of the app this agent may still use: none means a reply can only be drafted. */
export function writeToolCount(listing: readonly ToolInput[], hosted: null | { disabledTools?: readonly string[] }) {
  const disabled = new Set(hosted?.disabledTools ?? [])

  return listing.filter(tool => !tool.deprecated && tool.facet === 'write' && !disabled.has(tool.slug)).length
}

interface AccessCardProps {
  accounts: readonly AccountRow[]
  appName: string
  hostedConnected: boolean
  onDraft: (request: DraftRequest) => void
  onReconnect: (account: AccountRow) => void
  profile: ProfileScope
  slug: string
  tools: ConnectorToolsView
  /** Write tools this agent may use for the app; 0 means a reply can only be drafted. */
  writeTools: number
}

export function AccessCard({
  accounts,
  appName,
  hostedConnected,
  onDraft,
  onReconnect,
  profile,
  slug,
  tools,
  writeTools
}: AccessCardProps) {
  const copy = useConnectionsCopy()
  const signedIn = checkAccounts(accounts)

  // A sign-in that never finished (or expired) is the account card's to explain, not a valid sign-in.
  if (!hostedConnected || signedIn.length === 0) {
    return null
  }

  const notSignedIn = accounts.filter(account => !account.disabled && account.status !== 'active')
  const access = toolsAccess(tools)
  const count = tools.tools.filter(tool => !tool.deprecated).length

  const detail: Record<ToolsAccess, { action?: { label: string; run: () => void }; hint?: string; text: string }> = {
    failed: {
      action: { label: copy.access.retry, run: tools.retry },
      hint: copy.access.failedHint,
      text: copy.access.failed
    },
    found: { text: copy.access.found(count) },
    loading: { text: copy.access.loading },
    none: {
      action: { label: copy.access.lookAgain, run: tools.refresh },
      hint: copy.access.noneHint,
      text: copy.access.none
    },
    signedOut: { text: copy.access.nousSignIn },
    stale: {
      action: { label: copy.access.retry, run: tools.retry },
      hint: copy.access.failedHint,
      text: copy.access.stale(count)
    }
  }

  const { action, hint, text } = detail[access]

  return (
    <section className={CARD} data-access={access}>
      <h3 className={CARD_TITLE}>{copy.access.title}</h3>
      <ul className="mt-1 text-[length:var(--portal-type-ui-size)]">
        <li className="py-1 text-(--portal-text-primary)">
          {copy.access.signedInAs(signedIn.map(accountName).join(', '))}
          {notSignedIn.length > 0 ? (
            <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">
              {copy.access.notSignedIn(notSignedIn.map(accountName).join(', '))}
            </p>
          ) : null}
        </li>
        <li className="flex items-start gap-3 border-t border-(--portal-stroke-divider) py-1">
          <div className="min-w-0 flex-1">
            <p className="text-(--portal-text-primary)">{text}</p>
            {hint ? (
              <p className="text-[length:var(--portal-type-meta-size)] text-(--portal-text-tertiary)">{hint}</p>
            ) : null}
          </div>
          {action ? (
            <Button className="shrink-0" onClick={action.run} size="inline" variant="textStrong">
              {action.label}
            </Button>
          ) : null}
        </li>
        <AccessCheck
          accounts={signedIn}
          appName={appName}
          listing={tools.tools}
          listingReady={access === 'found' || access === 'stale' || access === 'none'}
          onDraft={onDraft}
          onReconnect={onReconnect}
          profile={profile}
          slug={slug}
          writeTools={writeTools}
        />
      </ul>
    </section>
  )
}
