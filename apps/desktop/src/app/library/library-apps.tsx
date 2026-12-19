import type { KeptApp } from '@hermes/shared'
import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { CopyButton } from '@/components/ui/copy-button'
import { EmptyState } from '@/components/ui/empty-state'
import { PathText } from '@/components/ui/path-text'
import { PixelIcon } from '@/components/ui/pixel-icon'
import { Skeleton } from '@/components/ui/skeleton'
import { useI18n } from '@/i18n'
import { ESCAPE_PRIORITY, isTopEscapeLayer } from '@/lib/escape-layers'
import { composeKeptAppDocument, readKeptAppEntries } from '@/lib/kept-app-document'
import { createKeptAppSaveQueue } from '@/lib/kept-app-saves'
import { fmtDateTime } from '@/lib/time'
import {
  $focusedKeptAppsOwnerKey,
  $keptApps,
  getKeptApp,
  keptAppsFor,
  type KeptAppsOwner,
  loadKeptApps,
  removeKeptApp,
  saveKeptAppEntries
} from '@/store/kept-apps'
import { $gatewayReadyAt } from '@/store/live-sync'
import { notifyError } from '@/store/notifications'

import { PageCard } from '../redesign/page-section'

import { KeptAppActions } from './kept-app-actions'

const SAVE_DELAY_MS = 400

/** The Library's Apps tab: every page this agent kept as an app, newest first. */
export function KeptAppsList({
  onOpen,
  query
}: {
  onOpen: (app: KeptApp, owner: KeptAppsOwner) => void
  query: string
}) {
  const { t } = useI18n()
  const copy = t.artifactPreview.keepApp
  const state = useStore($keptApps)
  const ownerKey = useStore($focusedKeptAppsOwnerKey)
  const gatewayReadyAt = useStore($gatewayReadyAt)

  // Another agent focused: read its list; until it lands, show nothing of the previous agent's.
  // A gateway that (re)starts answers `gateway.ready`: read again, so a list refused while it
  // was down fills in without the user pressing Retry.
  useEffect(() => {
    void loadKeptApps()
  }, [gatewayReadyAt, ownerKey])

  const apps = useMemo(
    () => keptAppsFor(state, ownerKey).filter(app => !query || app.title.toLowerCase().includes(query)),
    [ownerKey, query, state]
  )

  if (!state.loaded || state.owner?.key !== ownerKey) {
    return <Skeleton className="h-16 w-full" />
  }

  if (state.error && apps.length === 0) {
    return (
      <div data-slot="kept-apps-error" role="alert">
        <EmptyState
          action={
            <Button onClick={() => void loadKeptApps()} variant="secondary">
              {t.common.retry}
            </Button>
          }
          description={state.error instanceof Error ? state.error.message : String(state.error)}
          title={copy.listFailed}
        />
      </div>
    )
  }

  if (apps.length === 0) {
    return <EmptyState description={copy.emptyDescription} title={copy.emptyTitle} />
  }

  return (
    <PageCard className="library-table-card" data-slot="kept-apps">
      {apps.map(app => (
        <button
          className="library-kept-app-row"
          data-app-id={app.id}
          key={app.id}
          onClick={() => state.owner && onOpen(app, state.owner)}
          type="button"
        >
          <PixelIcon name="file" />
          <span className="library-kept-app-name">{app.title}</span>
          <span className="library-card-sub">{copy.upkeep[app.upkeep]}</span>
          <span className="library-card-sub">{app.network ? copy.networkOn : copy.networkOff}</span>
          <span className="library-card-sub library-kept-app-when">{fmtDateTime.format(new Date(app.updated_at))}</span>
        </button>
      ))}
    </PageCard>
  )
}

interface OpenedApp {
  app: KeptApp
  data: Record<string, string>
  html: string
}

/** A kept app on the Library stage: the page with its saved entries, under the consents it was
 *  kept with. A stateful app's changes are saved back as they happen. */
export function KeptAppView({
  app,
  backLabel,
  onBack,
  owner
}: {
  app: KeptApp
  backLabel: string
  onBack: () => void
  /** The agent the app was listed for: it is read, saved and removed there, nowhere else. */
  owner: KeptAppsOwner
}) {
  const { t } = useI18n()
  const ownerKey = useStore($focusedKeptAppsOwnerKey)
  const copy = t.artifactPreview.keepApp
  const saveFailed = copy.saveFailed
  const frameRef = useRef<HTMLIFrameElement>(null)
  const [opened, setOpened] = useState<null | OpenedApp>(null)
  const [error, setError] = useState<unknown>(null)
  const [removing, setRemoving] = useState(false)
  // One channel per open: a message from an earlier open of the frame is never saved.
  const channel = useMemo(() => `${app.id}:${Math.random().toString(36).slice(2)}`, [app.id])

  // The window moved to another agent: this app is not one of its apps, so close it. Pending
  // entries still flush to `owner` on unmount.
  useEffect(() => {
    if (ownerKey !== owner.key) {
      onBack()
    }
  }, [onBack, owner.key, ownerKey])

  useEffect(() => {
    let live = true
    setOpened(null)
    setError(null)
    getKeptApp(owner, app.id).then(
      result => live && setOpened({ ...result, data: result.data ?? {} }),
      reason => live && setError(reason)
    )

    return () => {
      live = false
    }
  }, [app.id, app.revision, owner])

  // One save queue per app and agent: a focus change flushes what is pending to the agent the
  // entries were typed under, and the Snapshot waits on this queue before it reads the disk.
  const saves = useMemo(
    () =>
      createKeptAppSaveQueue(
        entries => saveKeptAppEntries(owner, app.id, entries),
        reason => notifyError(reason, saveFailed),
        SAVE_DELAY_MS
      ),
    [app.id, owner, saveFailed]
  )

  useEffect(() => () => saves.flush(), [saves])

  useEffect(() => {
    if (opened?.app.upkeep !== 'stateful') {
      return
    }

    const onMessage = (event: MessageEvent) => {
      const entries = event.source === frameRef.current?.contentWindow ? readKeptAppEntries(event.data, channel) : null

      if (entries) {
        saves.queue(entries)
      }
    }

    window.addEventListener('message', onMessage)

    return () => window.removeEventListener('message', onMessage)
  }, [channel, opened, saves])

  const srcDoc = useMemo(
    () =>
      opened &&
      composeKeptAppDocument(opened.html, {
        channel,
        entries: opened.data,
        network: opened.app.network,
        stateful: opened.app.upkeep === 'stateful'
      }),
    [channel, opened]
  )

  return (
    <div
      className="library-preview"
      data-slot="kept-app-view"
      onKeyDown={event => {
        if (event.key === 'Escape' && !event.defaultPrevented && isTopEscapeLayer(ESCAPE_PRIORITY.overlay)) {
          event.preventDefault()
          onBack()
        }
      }}
      tabIndex={-1}
    >
      <div className="library-preview-head">
        <Button className="library-back" onClick={onBack} size="sm" variant="secondary">
          <PixelIcon name="chevron-left" />
          {backLabel}
        </Button>
        <div className="library-preview-title">
          <h1 className="library-preview-name">{app.title}</h1>
          <p>
            {copy.upkeep[app.upkeep]} · {app.network ? copy.networkOn : copy.networkOff} · {copy.revision(app.revision)}
          </p>
          {!app.network && <p data-slot="kept-app-offline-limit">{copy.offlineLimit}</p>}
        </div>
      </div>

      <div className="library-kept-app-stage">
        {error ? (
          <EmptyState description={error instanceof Error ? error.message : String(error)} title={copy.loadFailed} />
        ) : srcDoc ? (
          <iframe
            className="size-full border-0 bg-white"
            ref={frameRef}
            sandbox="allow-scripts"
            srcDoc={srcDoc}
            style={{ colorScheme: 'light' }}
            title={app.title}
          />
        ) : (
          <Skeleton className="size-full" />
        )}
      </div>

      <div className="library-preview-meta">
        <dl>
          <div>
            <dt>{copy.updated}</dt>
            <dd>{fmtDateTime.format(new Date(app.updated_at))}</dd>
          </div>
          <div className="library-preview-path">
            <dt>{copy.sourcePath}</dt>
            <dd>
              <PathText path={app.source_path} />
            </dd>
          </div>
        </dl>
        <div className="library-preview-actions">
          {opened && (
            <KeptAppActions
              actions={opened.app.actions ?? []}
              appId={app.id}
              appTitle={app.title}
              beforeSnapshot={saves.settled}
              onApproved={action =>
                setOpened(
                  current =>
                    current && {
                      ...current,
                      app: { ...current.app, actions: [...(current.app.actions ?? []), action] }
                    }
                )
              }
              onRevoked={actionId =>
                setOpened(
                  current =>
                    current && {
                      ...current,
                      app: { ...current.app, actions: (current.app.actions ?? []).filter(a => a.id !== actionId) }
                    }
                )
              }
              owner={owner}
            />
          )}
          <CopyButton
            appearance="icon"
            buttonSize="icon"
            label={copy.copySourcePath}
            text={app.source_path}
            title={copy.copySourcePath}
          />
          <Button onClick={() => setRemoving(true)} size="sm" variant="secondary">
            {copy.remove}
          </Button>
        </div>
      </div>

      <ConfirmDialog
        confirmLabel={copy.remove}
        description={copy.removeDescription}
        destructive
        onClose={() => setRemoving(false)}
        onConfirm={async () => {
          await removeKeptApp(owner, app.id)
          onBack()
        }}
        open={removing}
        title={copy.removeTitle(app.title)}
      />
    </div>
  )
}
