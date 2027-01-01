import './artifact-viewer.css'

import { useEffect, useRef, useState } from 'react'

import { getHostedArtifactPass } from '@/api/hosted-artifacts'
import { Button } from '@/components/ui/button'
import { EmptyState } from '@/components/ui/empty-state'
import { Loader } from '@/components/ui/loader'
import { openExternalLink } from '@/lib/external-link'
import { artifactPortalUrl } from '@/store/hosted-artifact-list'

import { useLibraryArtifactsCopy } from './library-artifacts-copy'

/** Mirrors `HOSTED_ARTIFACT_PARTITION` in electron/hosted-artifact-guest.ts: the renderer cannot import from electron/. */
const PARTITION = 'persist:hermes-artifacts'

interface HostedArtifactViewerProps {
  id: string
  title: string
  /** The connection whose account opens it. */
  owner: string
  portalUrl: string
  /** Silences the page while its tab is out of sight behind another chat. */
  muted?: boolean
}

/** Hand main the pass of `owner`'s account: it signs that connection's viewers with it. The page in the
 *  guest never holds it. */
async function signViewer(owner: string, portalUrl: string): Promise<void> {
  const pass = await getHostedArtifactPass(owner)

  window.hermesDesktop?.signHostedArtifactViewer?.({
    apiOrigin: pass.api_origin,
    expiresAt: Date.now() + pass.expires_in * 1000,
    owner,
    portalOrigin: new URL(portalUrl).origin,
    token: pass.token
  })
}

/** Open the artifact where this host cannot draw it: in the Portal, in the person's browser. */
export function openArtifactInPortal(portalUrl: string, id: string): void {
  openExternalLink(artifactPortalUrl(portalUrl, id))
}

type Guest = HTMLElement & { getWebContentsId?: () => number; setAudioMuted?: (muted: boolean) => void }

/** The guest's id in main, once it is attached; Electron throws before that. */
function guestIdOf(view: Guest | undefined): number | undefined {
  try {
    return view?.getWebContentsId?.()
  } catch {
    return undefined
  }
}

/**
 * A hosted artifact, drawn in the app: the Portal's own viewer in a guest view on a partition of its
 * own (electron/hosted-artifact-guest.ts holds its rules). It is not a Browser page: it has no address
 * bar, and Hermes's page tools cannot read or drive it.
 */
export function HostedArtifactViewer({ id, muted = false, owner, portalUrl, title }: HostedArtifactViewerProps) {
  const copy = useLibraryArtifactsCopy()
  const host = useRef<HTMLDivElement>(null)
  const [guest, setGuest] = useState<Guest | null>(null)
  const [state, setState] = useState<'failed' | 'opening' | 'shown'>('opening')
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    let live = true
    let view: Guest | undefined

    // Main signs a guest's requests only once this window has said which connection opened it.
    const nameGuest = () => {
      const guestId = guestIdOf(view)

      if (guestId !== undefined) {
        window.hermesDesktop?.bindHostedArtifactGuest?.(guestId, owner)
      }

      return guestId
    }

    setState('opening')
    signViewer(owner, portalUrl).then(
      () => {
        if (!live || !host.current) {
          return
        }

        view = document.createElement('webview')
        view.setAttribute('partition', PARTITION)
        view.setAttribute('src', `${portalUrl}/a/${id}?view=host`)
        view.className = 'hosted-artifact-guest'
        view.addEventListener('did-attach', nameGuest)
        view.addEventListener('did-finish-load', () => live && setState('shown'))
        view.addEventListener('did-fail-load', event => {
          const { errorCode, isMainFrame } = event as Event & { errorCode?: number; isMainFrame?: boolean }

          // An aborted load (-3) leaves the page where it was.
          if (live && isMainFrame && errorCode !== -3) {
            setState('failed')
          }
        })
        host.current.append(view)
        setGuest(view)
      },
      () => live && setState('failed')
    )

    // A pass lasts five minutes: main asks for the next one when a guest needs it, and only the viewer
    // of that guest answers.
    const stop = window.hermesDesktop?.onHostedArtifactPassNeeded?.(guestId => {
      if (nameGuest() === guestId) {
        void signViewer(owner, portalUrl).catch(() => undefined)
      }
    })

    return () => {
      live = false
      stop?.()
      view?.remove()
      setGuest(null)
    }
  }, [attempt, id, owner, portalUrl])

  useEffect(() => {
    // Electron allows it only once the page is there.
    if (state === 'shown') {
      guest?.setAudioMuted?.(muted)
    }
  }, [guest, muted, state])

  return (
    <div className="hosted-artifact-view" data-state={state}>
      <div className="hosted-artifact-host" hidden={state === 'failed'} ref={host} />
      {state === 'opening' && (
        <div aria-label={copy.opening(title)} className="hosted-artifact-wait" role="status">
          <Loader />
        </div>
      )}
      {state === 'failed' && (
        <EmptyState
          action={
            <>
              <Button onClick={() => setAttempt(count => count + 1)} variant="secondary">
                {copy.retry}
              </Button>
              <Button onClick={() => openArtifactInPortal(portalUrl, id)} variant="ghost">
                {copy.openInPortal}
              </Button>
            </>
          }
          title={copy.failed}
        />
      )}
    </div>
  )
}
