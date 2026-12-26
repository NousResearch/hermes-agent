// @vitest-environment jsdom
import { afterEach, beforeAll, describe, expect, it } from 'vitest'

import { findGroupOfPane, group, split } from '@/components/pane-shell/tree/model'
import { $hiddenTreePanes, $layoutTree, isPaneVisible } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $previewTabs, type PreviewTab } from '@/store/preview'
import { setPreviewDirty } from '@/store/preview-edit'
import { $shellChoice } from '@/store/shell-variant'

import { handleSidePaneEscape } from './side-pane-escape'

// Esc with focus in a side pane used to fall through to the chat's global
// Esc-to-cancel and abort the running turn; it must put the pane away instead
// and leave the key claimed so the cancel listener stands down.

const DRAFT = 'file:///work/draft.txt'

beforeAll(() => {
  const placements = {
    sessions: 'left',
    files: 'right',
    review: 'right',
    workspace: 'main',
    'plugin-workspace:room': 'main',
    'preview-tile:draft': 'main'
  }

  for (const [id, placement] of Object.entries(placements)) {
    registry.register({ id, area: 'panes', title: id, data: { placement }, render: () => null })
  }
})

afterEach(() => {
  $layoutTree.set(null)
  $hiddenTreePanes.set(new Set())
  $shellChoice.set(null)
  $previewTabs.set([])
  setPreviewDirty(DRAFT, false)
  document.body.innerHTML = ''
})

function pressEscapeIn(zoneId: string, repeat = false): KeyboardEvent {
  const zone = document.createElement('div')
  zone.dataset.treeGroup = zoneId
  const button = document.createElement('button')
  zone.append(button)
  document.body.append(zone)

  const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, key: 'Escape', repeat })
  document.addEventListener('keydown', handleSidePaneEscape)
  button.dispatchEvent(event)
  document.removeEventListener('keydown', handleSidePaneEscape)

  return event
}

const minimized = (paneId: string) => Boolean(findGroupOfPane($layoutTree.get()!, paneId)?.minimized)

describe('Escape in a side pane', () => {
  it.each([
    ['folds the zone in classic', false],
    ['hides the tool panel in the redesign, with no rail left behind', true]
  ])('%s and claims the key', (_name, redesign) => {
    $shellChoice.set(redesign)
    const tools = group(['files', 'review'], { active: 'files' })
    $layoutTree.set(split('row', [group(['sessions']), group(['workspace']), tools]))

    expect(pressEscapeIn(tools.id).defaultPrevented).toBe(true)
    expect(isPaneVisible('files')).toBe(false)
    expect(minimized('files')).toBe(!redesign)
  })

  it('puts away only the focused zone, never a neighbour holding an unsaved edit', () => {
    $shellChoice.set(true)
    const files = group(['files'])
    const tools = group(['review', 'preview-tile:draft'], { active: 'preview-tile:draft' })
    $layoutTree.set(split('row', [group(['workspace']), files, tools]))
    $previewTabs.set([{ id: 'draft', target: { url: DRAFT } } as unknown as PreviewTab])
    setPreviewDirty(DRAFT, true, 'dirty tab')
    // A second, clean tab on the same file reports itself clean.
    setPreviewDirty(DRAFT, false, 'clean tab')

    expect(pressEscapeIn(files.id).defaultPrevented).toBe(true)
    expect(isPaneVisible('files')).toBe(false)
    expect(isPaneVisible('preview-tile:draft')).toBe(true)

    pressEscapeIn(tools.id)
    expect(isPaneVisible('preview-tile:draft')).toBe(true)
    setPreviewDirty(DRAFT, false, 'dirty tab')
  })

  it('ignores a held key, so leaving another layer does not also close the pane', () => {
    const files = group(['files'])
    $layoutTree.set(split('row', [group(['workspace']), files]))

    pressEscapeIn(files.id, true)
    expect(isPaneVisible('files')).toBe(true)
  })

  it('leaves chats, the sessions column and an unsaved file edit in place', () => {
    const sessions = group(['sessions'])
    const main = group(['workspace', 'files'])
    const room = group(['plugin-workspace:room'])
    const draft = group(['preview-tile:draft'])
    $layoutTree.set(split('row', [sessions, main, room, draft]))
    $previewTabs.set([{ id: 'draft', target: { url: DRAFT } } as unknown as PreviewTab])
    setPreviewDirty(DRAFT, true)

    for (const zone of [sessions, main, room]) {
      expect(pressEscapeIn(zone.id).defaultPrevented).toBe(false)
    }

    // Claimed, so the reply keeps running, but the editor holding the edit stays mounted.
    expect(pressEscapeIn(draft.id).defaultPrevented).toBe(true)
    expect(['workspace', 'plugin-workspace:room', 'preview-tile:draft'].map(minimized)).toEqual([false, false, false])
  })
})
