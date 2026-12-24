import '../capabilities/connectors/redesign/connections.css'
import './messaging.css'

import type * as React from 'react'
import { useCallback, useEffect, useMemo, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { useSheetExitPayload } from '@/components/ui/sheet'
import {
  type MessagingCatalogPlatform,
  type MessagingPlatformInfo,
  type PairingUser,
  type ProfileScope,
  profileScopeKey,
  type TelegramOnboardingApplyResponse
} from '@/hermes'

import { type CatalogInstallHandlers, catalogRowId } from './catalog-platforms'
import { hasChanges, platformChanges } from './live-apply'
import { MessagingList, type MessagingStatusFilter } from './portal-list'
import { CatalogSheet, MessagingPortalSkeleton, PlatformSheet } from './sheets'

export interface MessagingPortalProps {
  approvedByPlatform: Record<string, PairingUser[]>
  available: MessagingCatalogPlatform[]
  approving: null | string
  catalogInstall: CatalogInstallHandlers
  edits: Record<string, Record<string, string>>
  keptCatalog: MessagingCatalogPlatform | null
  loadingLabel: string
  onApprove: (user: PairingUser) => void
  onClear: (platform: MessagingPlatformInfo, key: string) => void
  onEdit: (platformId: string, key: string, value: string) => void
  onQueryChange: (value: string) => void
  onRevoke: (user: PairingUser) => void
  onSave: (platform: MessagingPlatformInfo) => void
  onTelegramApplied: (result: TelegramOnboardingApplyResponse) => void
  onToggle: (platform: MessagingPlatformInfo, enabled: boolean) => void
  pendingByPlatform: Record<string, PairingUser[]>
  platforms: MessagingPlatformInfo[] | null
  query: string
  restartNotice?: React.ReactNode
  revokeDialog: React.ReactNode
  saving: null | string
  scopeProfile: ProfileScope | undefined
}

/**
 * Connections › Messaging (HADESK-411): the Apps tab's page shape — sections over HADESK-379 cards
 * — and one 640px platform sheet driven by `?platform=`, pushed so browser Back closes it.
 */
export function MessagingPortal({
  approvedByPlatform,
  available,
  approving,
  catalogInstall,
  edits,
  keptCatalog,
  loadingLabel,
  onApprove,
  onClear,
  onEdit,
  onQueryChange,
  onRevoke,
  onSave,
  onTelegramApplied,
  onToggle,
  pendingByPlatform,
  platforms,
  query,
  restartNotice,
  revokeDialog,
  saving,
  scopeProfile
}: MessagingPortalProps) {
  const location = useLocation()
  const navigate = useNavigate()
  const [listFilter, setListFilter] = useState<MessagingStatusFilter>('all')
  const routePlatformId = useMemo(() => new URLSearchParams(location.search).get('platform'), [location.search])
  const scopeKey = profileScopeKey(scopeProfile)

  // The install-in-flight row is kept while the refreshed list drops it; dedupe by name so the
  // row never renders twice with a duplicate React key.
  const catalogRows = useMemo(() => {
    const byName = new Map<string, MessagingCatalogPlatform>()

    for (const row of available) {
      byName.set(row.name, row)
    }

    if (keptCatalog) {
      byName.set(keptCatalog.name, byName.get(keptCatalog.name) ?? keptCatalog)
    }

    return [...byName.values()]
  }, [available, keptCatalog])

  const openPlatformSheet = useCallback(
    (id: string) => {
      const params = new URLSearchParams(location.search)

      params.set('platform', id)
      void navigate({ hash: location.hash, pathname: location.pathname, search: `?${params.toString()}` })
    },
    [location.hash, location.pathname, location.search, navigate]
  )

  const closePlatformSheet = useCallback(() => {
    const params = new URLSearchParams(location.search)

    params.delete('platform')
    const search = params.toString()
    void navigate(
      { hash: location.hash, pathname: location.pathname, search: search ? `?${search}` : '' },
      { replace: true }
    )
  }, [location.hash, location.pathname, location.search, navigate])

  const sheetPlatform = useMemo(
    () => (platforms && routePlatformId ? (platforms.find(platform => platform.id === routePlatformId) ?? null) : null),
    [platforms, routePlatformId]
  )

  const sheetCatalog = useMemo(
    () =>
      routePlatformId && !sheetPlatform
        ? (catalogRows.find(row => catalogRowId(row) === routePlatformId) ?? null)
        : null,
    [catalogRows, routePlatformId, sheetPlatform]
  )

  // The sheet body stays filled while the panel slides away: the live payload, then the last one
  // until the exit motion completes.
  const liveSheet = sheetPlatform
    ? { kind: 'platform' as const, platform: sheetPlatform }
    : sheetCatalog
      ? { kind: 'catalog' as const, row: sheetCatalog }
      : null
  const { payload: activeSheet, release: releaseSheet } = useSheetExitPayload(liveSheet)

  // A profile switch is a new backend: the old sheet's pairing/link state must not survive it.
  useEffect(() => {
    releaseSheet()
  }, [releaseSheet, scopeKey])

  const pendingCounts = Object.fromEntries(
    Object.entries(pendingByPlatform).map(([id, rows]) => [id, rows.length])
  )
  const sheetHasEdits = sheetPlatform
    ? hasChanges(platformChanges(sheetPlatform, edits[sheetPlatform.id] || {}))
    : false

  return (
    <>
      <div className="conn-page msg-page" data-messaging-page="">
        {!platforms ? (
          <MessagingPortalSkeleton label={loadingLabel} />
        ) : (
          <MessagingList
            catalog={catalogRows}
            filter={listFilter}
            onFilterChange={setListFilter}
            onOpenCatalog={row => openPlatformSheet(catalogRowId(row))}
            onOpenPlatform={platform => openPlatformSheet(platform.id)}
            onQueryChange={onQueryChange}
            pendingByPlatform={pendingCounts}
            platforms={platforms}
            query={query}
            restartNotice={restartNotice}
          />
        )}
      </div>

      {activeSheet?.kind === 'platform' ? (
        <PlatformSheet
          approved={approvedByPlatform[activeSheet.platform.id] ?? []}
          approving={approving}
          edits={edits[activeSheet.platform.id] || {}}
          hasEdits={sheetHasEdits}
          key={`${scopeKey}:${activeSheet.platform.id}`}
          onApprove={onApprove}
          onClear={key => onClear(activeSheet.platform, key)}
          onClose={closePlatformSheet}
          onEdit={(key, value) => onEdit(activeSheet.platform.id, key, value)}
          onExitComplete={releaseSheet}
          onRevoke={onRevoke}
          onSave={() => onSave(activeSheet.platform)}
          onTelegramApplied={onTelegramApplied}
          onToggle={enabled => onToggle(activeSheet.platform, enabled)}
          open={Boolean(sheetPlatform)}
          pending={pendingByPlatform[activeSheet.platform.id] ?? []}
          platform={activeSheet.platform}
          restartNotice={restartNotice}
          revokeDialog={revokeDialog}
          saving={saving}
          scopeProfile={scopeProfile}
        />
      ) : null}

      {activeSheet?.kind === 'catalog' ? (
        <CatalogSheet
          catalogInstall={catalogInstall}
          onClose={closePlatformSheet}
          onExitComplete={releaseSheet}
          open={Boolean(sheetCatalog)}
          row={activeSheet.row}
          scopeProfile={scopeProfile}
        />
      ) : null}
    </>
  )
}
