/**
 * A held download belongs to the window that received it, not to the page that started it.
 * Popping the tab out destroys the docked page, so its card must stay answerable in this window.
 */
import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { $mountedPreviewGuests, $previewDownloads, mountPreviewGuest } from '@/store/preview-downloads'

import type { PreviewDownloadView } from '../../../../electron/preview-download-types'

import { PreviewDownloadQueue } from './preview-download-review'

const view = (id: string, guestId: number): PreviewDownloadView => ({
  active: false,
  filename: `${id}.pdf`,
  guestId,
  id,
  mimeType: 'application/pdf',
  redirectedFrom: null,
  sourceHost: 'example.com',
  state: 'review',
  totalBytes: 3
})

afterEach(() => {
  cleanup()
  $previewDownloads.set({})
  $mountedPreviewGuests.set(new Set())
})

describe('PreviewDownloadQueue', () => {
  it('shows a held download in its window once the page that started it leaves', () => {
    $previewDownloads.set({ a: view('a', 5), b: view('b', 6) })
    const unmountDocked = mountPreviewGuest(5)
    mountPreviewGuest(6)
    render(<PreviewDownloadQueue />)

    // Both pages are still in panes here: their own panes show the cards.
    expect(screen.queryByRole('group')).toBeNull()

    // Pop-out: the docked page for guest 5 goes away; its card stays here with its decision buttons.
    act(() => unmountDocked())
    const cards = screen.getAllByRole('group')
    expect(cards.map(card => card.textContent)).toEqual([expect.stringContaining('a.pdf')])
    expect(screen.getByRole('button', { name: /save/i })).toBeTruthy()
  })
})
