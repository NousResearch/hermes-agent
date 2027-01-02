import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesReviewFile } from '@/global'
import { I18nProvider } from '@/i18n'
import { $sidebarWorkspaceNodeOpen } from '@/store/layout'
import { $reviewFiles, $reviewOpen, $reviewScopeCwd, $reviewTreeMode, refreshReview } from '@/store/review'

import { ReviewFileTree } from './file-tree'

const ROW_HEIGHT = 24
const VIEWPORT_HEIGHT = 600

const file = (path: string): HermesReviewFile => ({
  added: 1,
  path,
  removed: 0,
  staged: false,
  status: '?'
})

// The issue's repro shape: a .NET publish/ folder with tens of thousands of
// untracked files and no .gitignore.
function filesUnderPublish(count: number): HermesReviewFile[] {
  return Array.from({ length: count }, (_, i) => file(`publish/file-${String(i).padStart(4, '0')}.so`))
}

function topLevelFiles(count: number): HermesReviewFile[] {
  return Array.from({ length: count }, (_, i) => file(`file-${String(i).padStart(4, '0')}.ts`))
}

function renderTree() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ReviewFileTree />
    </I18nProvider>
  )
}

describe('ReviewFileTree', () => {
  beforeEach(() => {
    $reviewOpen.set(true)
    $reviewFiles.set([])
    $sidebarWorkspaceNodeOpen.set({})

    // jsdom has no layout: report the real row height for virtualized rows and
    // a viewport for the scroller so the virtualizer mounts a deterministic
    // window (instead of measuring everything as 0px).
    vi.spyOn(HTMLElement.prototype, 'offsetHeight', 'get').mockImplementation(function (this: HTMLElement) {
      if (this.hasAttribute?.('data-index')) {
        return ROW_HEIGHT
      }

      if (this.hasAttribute?.('data-suppress-pane-reveal-side')) {
        return VIEWPORT_HEIGHT
      }

      return 0
    })
    vi.spyOn(HTMLElement.prototype, 'offsetWidth', 'get').mockImplementation(() => 240)

    // The virtualizer observes the scroller and rows; jsdom ships no observer,
    // so install a no-op one (initialRect + fixed row heights drive the mount).
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(_callback: ResizeObserverCallback) {}
        disconnect = vi.fn()
        observe = vi.fn()
        unobserve = vi.fn()
      } as unknown as typeof ResizeObserver
    )
  })

  afterEach(() => {
    cleanup()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    $reviewFiles.set([])
    $sidebarWorkspaceNodeOpen.set({})
    $reviewOpen.set(false)
    $reviewScopeCwd.set(null)
    $reviewTreeMode.set('tree')
  })

  it.each(['panel.tsx', 'src/editor'])('shows the pinned repo path when hovering %s', async label => {
    $reviewScopeCwd.set('/Users/dev/atlas')
    $reviewTreeMode.set('list')
    // Flush the scheduled repo refresh before seeding the list for the hover delay.
    await refreshReview()
    $reviewFiles.set([file('src/editor/panel.tsx')])

    renderTree()

    fireEvent.pointerMove(screen.getByText(label), { pointerType: 'mouse' })
    expect((await screen.findByRole('tooltip')).textContent).toBe('~/atlas/src/editor/panel.tsx')
  })

  it('virtualizes heavy trees: only the visible window is mounted', () => {
    $reviewFiles.set(topLevelFiles(5000))

    const { container } = renderTree()

    const mounted = container.querySelectorAll('[data-index]')
    expect(mounted.length).toBeGreaterThan(0)
    // 5,000 files would be ~5,000 rows in the DOM without virtualization.
    expect(mounted.length).toBeLessThan(100)

    // The scroller still accounts for the full 5,000 × 24px list height.
    const spacer = container.querySelector<HTMLDivElement>('[style*="120000px"]')
    expect(spacer).not.toBeNull()

    // The window starts at the top, so the first rows are mounted.
    expect(screen.getByText('file-0000.ts')).toBeTruthy()
  })

  it('starts heavy trees collapsed and reveals children on expand, still bounded', () => {
    $reviewFiles.set(filesUnderPublish(5000))

    const { container } = renderTree()

    // Collapsed by default: just the publish/ folder row, no file rows yet.
    expect(screen.getByText('publish')).toBeTruthy()
    expect(container.querySelectorAll('[data-index]').length).toBe(1)

    fireEvent.click(screen.getByText('publish'))

    // Children appear as virtualized rows — a handful, not 5,000.
    const mounted = container.querySelectorAll('[data-index]')
    expect(mounted.length).toBeGreaterThan(1)
    expect(mounted.length).toBeLessThan(100)
    expect(screen.getByText('file-0000.so')).toBeTruthy()
  })

  it('starts dependency and build folders folded, one click away', () => {
    $reviewFiles.set([file('scripts/build/desktop.mjs'), file('src/app.ts')])

    renderTree()

    expect(screen.getByText('app.ts')).toBeTruthy()
    expect(screen.queryByText('desktop.mjs')).toBeNull()

    fireEvent.click(screen.getByText('scripts/build'))

    expect(screen.getByText('desktop.mjs')).toBeTruthy()
  })

  it('keeps other folders open when only a vendor update makes the tree heavy', () => {
    $reviewFiles.set([file('src/app.ts'), ...Array.from({ length: 200 }, (_, i) => file(`vendor/lib/file-${i}.go`))])

    renderTree()

    expect(screen.getByText('app.ts')).toBeTruthy()
    expect(screen.queryByText('file-0.go')).toBeNull()

    fireEvent.click(screen.getByText('vendor/lib'))
    expect(screen.getByText('file-0.go')).toBeTruthy()

    fireEvent.click(screen.getByText('src'))
    expect(screen.queryByText('app.ts')).toBeNull()
  })

  it('keeps rendering small trees in full (animated path untouched)', () => {
    $reviewFiles.set([file('a.ts'), file('b.ts'), file('src/c.ts')])

    renderTree()

    expect(screen.getByText('a.ts')).toBeTruthy()
    expect(screen.getByText('b.ts')).toBeTruthy()
    expect(screen.getByText('src')).toBeTruthy()
    expect(screen.getByText('c.ts')).toBeTruthy()
  })
})
