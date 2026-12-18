// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { PRIMARY_SESSION_VIEW, type SessionView, SessionViewProvider } from '@/app/chat/session-view'
import type { ArtifactDetection } from '@/lib/artifact-detect'
import { artifactsForSession, clearArtifactRegistry } from '@/store/artifacts'
import { $previewTabs, closeRightRail } from '@/store/preview'
import { $activeSessionId, $selectedStoredSessionId } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'

import { ArtifactCard } from './artifact-card'

const DETECTION: ArtifactDetection = { kind: 'html', language: 'html', title: 'Juniper Tea House' }
const HTML = '<html><body>juniper</body></html>'

describe('ArtifactCard in a split tile owned by another profile', () => {
  beforeEach(() => {
    // The window (and focus) sits on the local default agent's chat A.
    $apiRequestScope.set({ connectionId: null, profile: null })
    $activeSessionId.set('rt-a')
    $selectedStoredSessionId.set('sess-a')
    $sessionTiles.set([
      { ownerRoute: { connectionId: 'cloud-b', profile: 'research' }, runtimeId: 'rt-b', storedSessionId: 'sess-b' }
    ])
    clearArtifactRegistry()
    closeRightRail()
  })

  afterEach(() => {
    cleanup()
    $activeSessionId.set(null)
    $selectedStoredSessionId.set(null)
    $sessionTiles.set([])
    clearArtifactRegistry()
  })

  it("registers and opens the artifact under the tile owner's source, not the focused one", () => {
    const tileB: SessionView = {
      ...PRIMARY_SESSION_VIEW,
      $runtimeId: atom<null | string>('rt-b'),
      $storedId: atom<null | string>('sess-b'),
      $transcriptStoredId: atom<null | string>('sess-b'),
      kind: 'tile'
    }

    render(
      <SessionViewProvider value={tileB}>
        <ArtifactCard code={HTML} detection={DETECTION} />
      </SessionViewProvider>
    )

    const [record] = artifactsForSession('sess-b', 'cloud-b/research')

    expect(record?.source).toBe('cloud-b/research')
    expect(record?.id).toBe('sess-b:' + record?.slug + '@cloud-b/research')
    // Nothing aliased onto the focused (ambient) source.
    expect(artifactsForSession('sess-b')).toHaveLength(0)

    fireEvent.click(screen.getByRole('button'))

    expect($previewTabs.get().some(tab => tab.target.source === record?.id)).toBe(true)
  })
})
