import { Button } from '@/components/ui/button'

import { accountName } from '../data/join'
import type { ConnectorToolsView } from '../data/queries'
import type { AccountRow } from '../types'

import { CARD, CARD_TITLE } from './connection-sheet-parts'
import { useConnectionsCopy } from './connections-copy'

/** What a connected hosted app's tool listing says about it, apart from its sign-in.
 *  A valid sign-in whose listing came back empty or failed is neither healthy nor expired. */
export type ToolsAccess = 'failed' | 'found' | 'loading' | 'none' | 'signedOut'

const STATUS_ACCESS: Record<NonNullable<ConnectorToolsView['status']>, ToolsAccess> = {
  gone: 'failed',
  loading: 'loading',
  needsAuth: 'failed',
  off: 'failed',
  signedOut: 'signedOut',
  unavailable: 'failed'
}

export function toolsAccess(view: Pick<ConnectorToolsView, 'status' | 'tools'>): ToolsAccess {
  if (view.status !== null) {
    return STATUS_ACCESS[view.status]
  }

  return view.tools.some(tool => !tool.deprecated) ? 'found' : 'none'
}

/** A signed-in hosted app whose tools are not confirmed: its header says "Signed in", not "Connected". */
export const toolsUnconfirmed = (hostedConnected: boolean, view: Pick<ConnectorToolsView, 'status' | 'tools'>) =>
  hostedConnected && toolsAccess(view) !== 'found'

interface AccessCardProps {
  accounts: readonly AccountRow[]
  hostedConnected: boolean
  tools: ConnectorToolsView
}

export function AccessCard({ accounts, hostedConnected, tools }: AccessCardProps) {
  const copy = useConnectionsCopy()

  if (!hostedConnected) {
    return null
  }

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
    signedOut: { text: copy.access.nousSignIn }
  }

  const { action, hint, text } = detail[access]

  return (
    <section className={CARD} data-access={access}>
      <h3 className={CARD_TITLE}>{copy.access.title}</h3>
      <ul className="mt-1 text-[length:var(--portal-type-ui-size)]">
        <li className="py-1 text-(--portal-text-primary)">
          {copy.access.signedInAs(accounts.map(accountName).join(', '))}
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
      </ul>
    </section>
  )
}
