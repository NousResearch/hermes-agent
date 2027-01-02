import type { ReactNode, RefObject } from 'react'
import { Link } from 'react-router'

import type { CatalogProfile } from '@/api/profiles'
import { agentPageHref } from '@/app/agent-settings/landing'
import { Button } from '@/components/ui/button'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { SHEET_INSET } from '@/components/ui/sheet'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { Copy, Info, Plus } from '@/lib/icons'
import { cn } from '@/lib/utils'

import { useMarketCopy } from './market-copy'
import type { useMarketAgents } from './use-market-agents'

interface FooterProps {
  /** Can be long. It scrolls, and the footer never takes more than its share of the sheet. */
  notes?: ReactNode
  /** Always in view above the actions. */
  pinned?: ReactNode
  children: ReactNode
}

export function Footer({ notes, pinned, children }: FooterProps) {
  return (
    <div className={cn('market-footer', SHEET_INSET.x, SHEET_INSET.bottom)} data-sheet-footer="">
      <div className="market-notes scroll-fade-y">{notes}</div>
      {pinned}
      <div className="market-actions">{children}</div>
    </div>
  )
}

interface AddFooterProps {
  market: ReturnType<typeof useMarketAgents>
  community: boolean
  notes: ReactNode
  /** Why the agent cannot be added now. */
  problem?: { message: string; retry?: () => void; retrying?: boolean; noAdd?: boolean }
  loading: boolean
  busy: boolean
  primary: RefObject<HTMLButtonElement | null>
  onAdd: () => void
}

/** Before the agent is added. */
export function AddFooter({ market, community, notes, problem, loading, busy, primary, onAdd }: AddFooterProps) {
  const copy = useMarketCopy()
  const { t } = useI18n()
  return (
    <Footer
      notes={notes}
      pinned={
        <>
          {problem && (
            <p className="market-problem" role="alert">
              {problem.message}{' '}
              {problem.retry && (
                <Button disabled={problem.retrying} onClick={problem.retry} size="inline" variant="textStrong">
                  {copy.retry}
                </Button>
              )}
            </p>
          )}
          {community && (
            <p className="market-notice" role="note">
              <Info aria-hidden />
              {copy.caution}
            </p>
          )}
          {!problem?.noAdd && <p className="market-touch-note">{copy.addNote}</p>}
        </>
      }
    >
      {/* This device goes without saying. */}
      {market.remoteName && <bdi className="market-quiet">{market.remoteName}</bdi>}
      {loading && (
        <span className="market-quiet" role="status">
          {t.common.loading}
        </span>
      )}
      {!problem?.noAdd && (
        <Tip align="end" className="max-w-[18.75rem]" label={copy.addNote} side="top">
          <Button disabled={busy || loading || Boolean(problem?.message)} loading={busy} onClick={onAdd} ref={primary}>
            <Plus aria-hidden />
            {copy.add}
          </Button>
        </Tip>
      )}
    </Footer>
  )
}

interface CopyFooterProps {
  market: ReturnType<typeof useMarketAgents>
  installed: CatalogProfile
  copies: readonly CatalogProfile[]
  copyName: (row: CatalogProfile) => string
  notes: ReactNode
  problem?: ReactNode
  busy: boolean
  /** False when a further copy would be in a format this app cannot read. */
  canAdd?: boolean
  /** False while something the agent requires is known not to be set up. */
  canChat: boolean
  primary: RefObject<HTMLButtonElement | null>
  another: RefObject<HTMLButtonElement | null>
  onChat: () => void
  onAnother: () => void
  onSelect: (name: string) => void
}

/** For an added copy. */
export function CopyFooter({
  market,
  installed,
  copies,
  copyName,
  notes,
  problem,
  busy,
  canAdd = true,
  canChat,
  primary,
  another,
  onChat,
  onAnother,
  onSelect
}: CopyFooterProps) {
  const copy = useMarketCopy()
  const { t } = useI18n()
  return (
    <Footer
      notes={notes}
      pinned={
        <>
          {problem}
          {copies.length > 1 && (
            <Select disabled={busy} onValueChange={onSelect} value={installed.name}>
              <SelectTrigger aria-label={copy.yourCopy} className="min-w-0 max-w-full truncate">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                {copies.map(row => (
                  <SelectItem key={row.name} value={row.name}>
                    {copyName(row)}
                  </SelectItem>
                ))}
              </SelectContent>
            </Select>
          )}
        </>
      }
    >
      {!installed.recalled && canAdd && (
        <Button className="market-another" disabled={busy} onClick={onAnother} ref={another} variant="ghost">
          <Copy aria-hidden />
          {copy.another}
        </Button>
      )}
      {market.remoteName && <bdi className="market-quiet">{market.remoteName}</bdi>}
      <div className="market-main-actions">
        <Button asChild variant="secondary">
          <Link
            aria-disabled={busy}
            onClick={event => {
              if (busy) {
                event.preventDefault()
              }
            }}
            to={agentPageHref({ connectionId: market.connectionId, profile: installed.name })}
          >
            {t.settings.pluginPages.agentSettings}
          </Link>
        </Button>
        {canChat && (
          <Button
            disabled={busy || market.loading || Boolean(market.error)}
            loading={busy}
            onClick={onChat}
            ref={primary}
          >
            {copy.chat}
          </Button>
        )}
      </div>
    </Footer>
  )
}
