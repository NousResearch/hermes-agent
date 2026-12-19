import { useStore } from '@nanostores/react'
import { computed } from 'nanostores'
import { useEffect, useMemo } from 'react'

import { $restartPreviewServer } from '@/app/contrib/panes'
import {
  $previewReloadRequest,
  $previewTabBuckets,
  $previewTabs,
  adoptPersistedBrowserTab,
  previewTabForPane
} from '@/store/preview'
import { isBrowserWindow } from '@/store/windows'

import { PreviewPane } from './preview-pane'

interface PreviewTilePaneProps {
  /** The tab's own Close, for body states that offer one (a failed load). */
  onClose?: () => void
  /** The `$previewTabs` id this pane renders. */
  tabId: string
}

/**
 * One preview, as a layout-tree pane. The tab strip — its label, close verbs,
 * drag/stack/split and ⌘W — belongs to the ZONE (see `preview-tile.tsx`), so
 * this renders only the body and a preview tab behaves like every other tab.
 *
 * The console / DevTools toggles live in the pane's own browser bar beside the
 * address (`preview-browser-bar`); the restart handler arrives through the atom
 * bridge the old rail wrapper used, since the mirror renders this pane with no
 * props to thread.
 */
export function PreviewTilePane({ onClose, tabId }: PreviewTilePaneProps) {
  const previewReloadRequest = useStore($previewReloadRequest)
  const $paneTab = useMemo(() => computed([$previewTabs, $previewTabBuckets], () => previewTabForPane(tabId)), [tabId])
  const paneTab = useStore($paneTab)
  const restartPreviewServer = useStore($restartPreviewServer)

  // A popped-out Browser is a fresh renderer: no session ever pushes a scope
  // there, so its scoped view may start empty. Pull this window's tab in from
  // shared storage; the docked mirror never runs this (it is not a browser
  // window), so a closed tab stays closed there.
  useEffect(() => {
    if (isBrowserWindow() && tabId && !paneTab) {
      adoptPersistedBrowserTab(tabId)
    }
  }, [paneTab, tabId])

  // The tab closed while this pane was still mounted (the mirror disposes it a
  // tick later).
  if (!paneTab) {
    return null
  }

  const { profile, tab } = paneTab
  const { target } = tab
  const browserProfile = target.kind === 'url' ? profile : undefined

  return (
    <PreviewPane
      embedded
      key={browserProfile}
      onClose={onClose}
      onRestartServer={target.kind === 'url' ? (restartPreviewServer ?? undefined) : undefined}
      ownerProfile={browserProfile}
      reloadRequest={previewReloadRequest}
      sessionId={tab.sessionId}
      tabId={tabId}
      target={target}
    />
  )
}
