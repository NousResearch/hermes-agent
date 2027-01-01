import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { HostedArtifactViewer } from '@/app/library/artifact-viewer'
import { $parkedTreePanes } from '@/components/pane-shell/tree/parked-panes'
import { $accountFeatures } from '@/store/account-features'
import { $activeConnectionId } from '@/store/connections'
import { $hostedArtifacts, hostedArtifactAt } from '@/store/hosted-artifact-list'
import { askHostedArtifacts } from '@/store/hosted-artifacts'
import { ownerKeyOf } from '@/store/library-items'
import type { PreviewTab } from '@/store/preview'
import { PREVIEW_TILE_PREFIX } from '@/store/preview-explicit'

interface HostedArtifactTabProps {
  tab: PreviewTab
  onClose?: () => void
}

/**
 * A hosted artifact beside a chat. It is a tab like the others, so it closes, moves and stays alive
 * behind another chat as they do, but it is not a Browser page: the pane draws the Portal's viewer in
 * its own guest and nothing else, so no page tool has anything to read or drive.
 */
export function HostedArtifactTab({ onClose, tab }: HostedArtifactTabProps) {
  const active = useStore($activeConnectionId)
  const owner = ownerKeyOf(tab.connectionId ?? active)
  // Read again when the account's features or its list change.
  useStore($accountFeatures)
  useStore($hostedArtifacts)
  const hosted = hostedArtifactAt(tab.target.url, owner)
  const parked = useStore($parkedTreePanes).has(`${PREVIEW_TILE_PREFIX}:${tab.id}`)
  const gone = !hosted

  // The account no longer has hosted artifacts: nothing of them stays open.
  useEffect(() => {
    if (gone) {
      onClose?.()
    }
  }, [gone, onClose])

  // An artifact opened from a chat may be newer than the list, which names it: the same question the
  // Library asks when it opens, which the gateway puts to the service at most once a minute.
  useEffect(() => void askHostedArtifacts('back', owner), [owner])

  return hosted ? (
    <HostedArtifactViewer
      id={hosted.id}
      muted={parked}
      owner={owner}
      portalUrl={hosted.portalUrl}
      title={hosted.title || tab.target.label}
    />
  ) : null
}
