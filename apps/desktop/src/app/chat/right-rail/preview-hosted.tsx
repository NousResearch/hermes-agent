import { useStore } from '@nanostores/react'
import { useEffect, useState } from 'react'

import { HostedArtifactViewer } from '@/app/library/artifact-viewer'
import { $parkedTreePanes } from '@/components/pane-shell/tree/parked-panes'
import { Loader } from '@/components/ui/loader'
import { $activeConnectionId } from '@/store/connections'
import { $hostedArtifacts, hostedArtifactAt } from '@/store/hosted-artifact-list'
import { askHostedArtifacts, learnHostedArtifacts } from '@/store/hosted-artifacts'
import { ownerKeyOf } from '@/store/library-items'
import { openPreview, type PreviewTab } from '@/store/preview'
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
  const lists = useStore($hostedArtifacts)
  const hosted = hostedArtifactAt(tab.target.url, owner, lists)
  const parked = useStore($parkedTreePanes).has(`${PREVIEW_TILE_PREFIX}:${tab.id}`)
  // Opened before the gateway had said what this connection's account may open: the tab waits for that.
  const known = Boolean(lists[owner]?.loaded)
  const gone = known && !hosted
  const [wasArtifact, setWasArtifact] = useState(false)
  const { source } = tab.target

  useEffect(() => {
    if (known) {
      return
    }

    const learn = () => void learnHostedArtifacts(owner)

    learn()
    // A read that failed is asked again when the window comes back.
    window.addEventListener('focus', learn)

    return () => window.removeEventListener('focus', learn)
  }, [known, owner])

  if (hosted && !wasArtifact) {
    setWasArtifact(true)
  }

  // The account no longer has hosted artifacts: nothing of them stays open. An address that only
  // looked like an artifact's is an ordinary link after all.
  useEffect(() => {
    if (gone) {
      onClose?.()

      if (!wasArtifact) {
        openPreview({ kind: 'url', label: source, source, url: source })
      }
    }
  }, [gone, onClose, source, wasArtifact])

  // An artifact opened from a chat may be newer than the list, which names it: the same question the
  // Library asks when it opens, which the gateway puts to the service at most once a minute. Asked
  // again once the account is known, which it may not have been when the tab opened.
  useEffect(() => void askHostedArtifacts('back', owner), [known, owner])

  if (!hosted) {
    return known ? null : (
      <div className="hosted-artifact-view" data-state="opening">
        <div className="hosted-artifact-wait" role="status">
          <Loader />
        </div>
      </div>
    )
  }

  return (
    <HostedArtifactViewer
      id={hosted.id}
      muted={parked}
      owner={owner}
      portalUrl={hosted.portalUrl}
      title={hosted.title || tab.target.label}
    />
  )
}
