// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { PaneGroupContext } from '@/components/pane-shell/pane-visibility'
import { findGroup, findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import {
  $activeTreeGroup,
  $layoutTree,
  activateTreePane,
  declareDefaultTree,
  isPaneVisible,
  noteActiveTreeGroup,
  setTreeGroupMinimized,
  trackActiveTreeGroup,
  watchContributedPanes
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { localPreviewTarget } from '@/lib/local-preview'
import { selectRightRailTab } from '@/store/layout'
import { $previewTabs, $previewTarget, openPreview } from '@/store/preview'
import { $connection, $selectedStoredSessionId } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'

import { watchPreviewTiles } from '../preview-tile'

import { LocalFilePreview, MarkdownPreview } from './preview-file'

const scroll = vi.fn()
const originalScroll = HTMLElement.prototype.scrollIntoView

beforeAll(() => {
  $shellChoice.set(false)
  HTMLElement.prototype.scrollIntoView = scroll
  for (const id of ['workspace', 'files', 'review']) {
    registry.register({
      area: 'panes',
      data: { placement: 'main', uncloseable: true },
      id,
      render: () => null,
      title: id
    })
  }
  declareDefaultTree(group(['workspace'], { id: 'main' }))
  watchContributedPanes()
  watchPreviewTiles()
})

afterAll(() => {
  HTMLElement.prototype.scrollIntoView = originalScroll
})

beforeEach(() => {
  $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
  $selectedStoredSessionId.set('here')
  selectRightRailTab(null)
  scroll.mockClear()

  return trackActiveTreeGroup()
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  $previewTabs.set([])
  $connection.set(null)
  $selectedStoredSessionId.set(null)
  $layoutTree.set(group(['workspace'], { id: 'main' }))
  noteActiveTreeGroup(null)
})

function press(id: string) {
  const button = screen.getByRole('button', { name: id })
  fireEvent.pointerDown(button)
  act(() => button.focus())

  return button
}

function tabFor(name: string) {
  return $previewTabs.get().find(tab => tab.target.path === `/vault/${name}`)
}

const pane = (name: string) => `preview-tile:${tabFor(name)!.id}`
const active = (id: string) => findGroup($layoutTree.get()!, id)?.active

// Run the real pointer and tile mirrors while the literal path check is pending.
async function start(order: 'ab' | 'ba', initial = 'workspace', literal = false) {
  const gate = Promise.withResolvers<void>()
  const normalize = vi.fn(async (raw: string, cwd: string) => {
    if (raw.includes('#')) {
      await gate.promise
      if (!literal) {
        return { previewKind: 'missing' }
      }
    }

    return localPreviewTarget(raw, cwd)
  })
  vi.stubGlobal('hermesDesktop', {
    normalizePreviewTarget: normalize,
    readFileText: async (path: string) => ({
      path,
      text: '# Target document\n\n## Reporting identity',
      language: 'markdown'
    })
  })

  const targetSelected = initial === 'target' || initial === 'minimized'
  const reuse = targetSelected || initial === 'hidden'
  if (reuse) {
    openPreview(localPreviewTarget('/vault/target.md')!)
  }
  openPreview(localPreviewTarget('/vault/other.md')!)
  openPreview(localPreviewTarget('/vault/source.md')!)
  const other = pane('other.md')
  const a = group([pane('source.md'), 'review'], { active: pane('source.md'), id: 'a' })
  const panes = ['workspace', 'files', other]
  if (reuse) {
    panes.push(pane('target.md'))
  }
  const selected = targetSelected ? pane('target.md') : initial === 'workspace' ? 'workspace' : other
  const b = group(panes, { active: selected, id: 'b', minimized: initial === 'minimized' })
  $layoutTree.set(split('row', order === 'ab' ? [a, b] : [b, a]))

  const href = literal ? 'target.md#cover.png' : 'target.md#reporting-identity'
  render(
    <PaneGroupContext.Provider value="a">
      <button data-tree-group="a" type="button">
        a
      </button>
      <button data-tree-group="b" type="button">
        b
      </button>
      <MarkdownPreview filePath="/vault/source.md" sessionId="here" text={`[go](${href}) [later](later.md)`} />
    </PaneGroupContext.Provider>
  )
  press('a')
  fireEvent.click(screen.getByRole('link', { name: 'go' }))
  await waitFor(() => expect(normalize).toHaveBeenCalledOnce())
  expect(normalize).toHaveBeenCalledWith(href, '/vault')

  return { finish: () => act(async () => gate.resolve()), normalize, other }
}

async function checkHeading() {
  const tab = tabFor('target.md')!
  const { container } = render(<LocalFilePreview reloadKey={0} sessionId={tab.sessionId} target={tab.target} />)
  await waitFor(() => expect(scroll).toHaveBeenCalledOnce())
  expect(scroll.mock.contexts[0]).toBe(container.querySelector('h2#reporting-identity'))
}

describe('Markdown links in classic splits', () => {
  it.each([
    ['preview', 'ab'],
    ['preview', 'ba'],
    ['fromPreview', 'ab'],
    ['fromPreview', 'ba'],
    ['backToSource', 'ab'],
    ['backToSource', 'ba'],
    ['files', 'ab'],
    ['hidden', 'ba']
  ] as const)('opens the heading in its source group after %s (%s)', async (mode, order) => {
    const initial = mode === 'fromPreview' ? 'other' : mode === 'hidden' ? 'hidden' : 'workspace'
    const { finish, other } = await start(order, initial)
    const button = press('b')
    if (initial !== 'workspace') {
      // Pointerdown has already mirrored the preview before Files is selected.
      expect($previewTarget.get()?.path).toBe('/vault/other.md')
    }
    const pick = mode === 'preview' || mode === 'backToSource' ? other : 'files'
    act(() => activateTreePane('b', pick))
    const focused = mode === 'backToSource' ? press('a') : button
    await finish()

    expect($previewTabs.get().filter(tab => tab.target.path === '/vault/target.md')).toHaveLength(1)
    expect(findGroupOfPane($layoutTree.get()!, pane('target.md'))?.id).toBe('a')
    expect(active('a')).toBe(pane('target.md'))
    expect(active('b')).toBe(pick)
    expect($previewTarget.get()?.path).toBe(mode === 'preview' ? '/vault/other.md' : '/vault/target.md')
    await checkHeading()
    expect($activeTreeGroup.get()).toBe(focused.dataset.treeGroup)
    expect(focused.ownerDocument.activeElement).toBe(focused)
  })

  it('reuses a destination already visible in the other group without displacing it', async () => {
    const { finish } = await start('ba', 'target')
    const button = press('b')
    await finish()
    expect(active('a')).toBe(pane('source.md'))
    expect(active('b')).toBe(pane('target.md'))
    await checkHeading()
    expect(button.ownerDocument.activeElement).toBe(button)
  })

  it.each(['background', 'unopened'])('cancels the link when the source is minimized (%s target)', async mode => {
    const { finish, other } = await start('ab', mode === 'background' ? 'hidden' : 'other')
    const target = tabFor('target.md')?.id
    act(() => setTreeGroupMinimized('a', true))
    const focused = press('b')
    await finish()

    expect(findGroup($layoutTree.get()!, 'a')?.minimized).toBe(true)
    expect(active('a')).toBe(pane('source.md'))
    expect(active('b')).toBe(other)
    expect(tabFor('target.md')?.id).toBe(target)
    if (mode === 'background') {
      expect(findGroupOfPane($layoutTree.get()!, pane('target.md'))?.id).toBe('b')
    }
    expect($activeTreeGroup.get()).toBe('b')
    expect(focused.ownerDocument.activeElement).toBe(focused)
    expect(scroll).not.toHaveBeenCalled()
  })

  it('allows a fresh jump after the user restores the source split', async () => {
    const { finish } = await start('ab')
    act(() => setTreeGroupMinimized('a', true))
    await finish()
    expect(tabFor('target.md')).toBeUndefined()

    act(() => setTreeGroupMinimized('a', false))
    fireEvent.click(screen.getByRole('link', { name: 'go' }))
    await waitFor(() => expect(tabFor('target.md')).toBeDefined())
    expect(active('a')).toBe(pane('target.md'))
    await checkHeading()
  })

  it.each(['before', 'during'])('reuses a tab from a group minimized %s lookup in the source group', async timing => {
    const { finish, other } = await start('ab', timing === 'before' ? 'minimized' : 'target')
    const target = pane('target.md')
    if (timing === 'during') {
      act(() => setTreeGroupMinimized('b', true))
    }
    expect(active('b')).toBe(target)
    expect(isPaneVisible(target)).toBe(false)
    await finish()

    expect(findGroup($layoutTree.get()!, 'b')?.minimized).toBe(true)
    expect(active('b')).toBe(other)
    expect(active('a')).toBe(target)
    expect(isPaneVisible(target)).toBe(true)
    expect($activeTreeGroup.get()).toBe('a')
    await checkHeading()
  })

  it('keeps the focused group minimized when its remaining tab becomes active', async () => {
    const { finish, other } = await start('ba', 'target')
    const target = pane('target.md')
    press('b')
    expect($previewTarget.get()?.path).toBe('/vault/target.md')
    act(() => setTreeGroupMinimized('b', true))
    expect(isPaneVisible(target)).toBe(false)
    await finish()

    expect(active('a')).toBe(target)
    expect(active('b')).toBe(other)
    expect(isPaneVisible(other)).toBe(false)
    expect($previewTarget.get()?.path).toBe('/vault/target.md')
    expect($activeTreeGroup.get()).toBe('b')
    await checkHeading()

    act(() => setTreeGroupMinimized('b', false))
    expect(isPaneVisible(other)).toBe(true)
    expect($previewTarget.get()?.path).toBe('/vault/other.md')
  })

  it('opens a literal image in the source group while another preview has focus', async () => {
    const { finish, normalize, other } = await start('ba', 'workspace', true)
    press('b')
    act(() => activateTreePane('b', other))
    await finish()
    expect(normalize).toHaveBeenCalledOnce()
    expect(tabFor('target.md#cover.png')?.target.previewKind).toBe('image')
    expect(active('a')).toBe(pane('target.md#cover.png'))
    expect(active('b')).toBe(other)
    expect($previewTarget.get()?.path).toBe('/vault/other.md')
  })

  it.each(['pane', 'back', 'session', 'link'])('honors a later %s choice after another group synced', async choice => {
    const { finish, other } = await start('ab')
    press('b')
    act(() => activateTreePane('b', other))
    press('a')
    if (choice === 'session') {
      act(() => $selectedStoredSessionId.set('away'))
      act(() => $selectedStoredSessionId.set('here'))
    } else if (choice === 'link') {
      fireEvent.click(screen.getByRole('link', { name: 'later' }))
      await waitFor(() => expect(tabFor('later.md')).toBeDefined())
    } else {
      act(() => activateTreePane('a', 'review'))
      if (choice === 'back') {
        act(() => activateTreePane('a', pane('source.md')))
      }
    }
    const selected = active('a')
    await finish()
    expect(tabFor('target.md')).toBeUndefined()
    expect(active('a')).toBe(selected)
  })
})
