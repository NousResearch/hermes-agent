// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { $paneStates, setPaneHeightOverride, setPaneWidthOverride } from '@/store/panes'

import { group, split } from './model'
import { registerPaneCloser, registerPaneIntent } from './pane-handlers'
import { applyLayoutPreset, deleteUserPreset, saveCurrentLayoutAs } from './presets'
import { $dismissedPanes, $hiddenTreePanes, $layoutTree } from './store'

// Saved layouts: a deck came back with the dragged chats-list width and
// terminal row height reset, and a deck saved while files was hidden only
// for lack of a workspace closed the whole right column (terminal with it).

const deck = () =>
  split(
    'row',
    [
      group(['sessions'], { id: 'grp-sessions' }),
      group(['workspace'], { id: 'grp-main' }),
      split('column', [group(['files'], { id: 'grp-files' }), group(['terminal'], { id: 'grp-terminal' })], [1.6, 1])
    ],
    [1, 3.4, 1.25]
  )

const other = () => split('row', [group(['sessions']), group(['workspace', 'files', 'terminal'])], [1, 4])

let closed: string[] = []

beforeEach(() => {
  window.localStorage.clear()
  closed = []
  $dismissedPanes.set(new Set())
  $hiddenTreePanes.set(new Set())
  $paneStates.set({})
  registerPaneCloser('files', () => closed.push('files'))
})

afterEach(() => {
  deleteUserPreset('user-review')
  registerPaneCloser('files')
})

describe('saved layout round trip', () => {
  it('restores the dragged widths and heights after another layout was applied', () => {
    $layoutTree.set(deck())
    setPaneWidthOverride('sessions', 380)
    setPaneHeightOverride('terminal', 280)
    saveCurrentLayoutAs('Review')

    applyLayoutPreset('other', other())
    expect($paneStates.get().sessions?.widthOverride).toBeUndefined()

    applyLayoutPreset('user-review', deck())
    expect($paneStates.get().sessions?.widthOverride).toBe(380)
    expect($paneStates.get().terminal?.heightOverride).toBe(280)
  })

  it('does not rest a pane hidden only by its gate while its toggle reads open', () => {
    registerPaneIntent('files', () => true)
    $hiddenTreePanes.set(new Set(['files']))
    $layoutTree.set(deck())
    saveCurrentLayoutAs('Review')

    applyLayoutPreset('user-review', deck())
    expect(closed).toEqual([])

    registerPaneIntent('files', () => false)
    saveCurrentLayoutAs('Review')
    applyLayoutPreset('user-review', deck())
    expect(closed).toEqual(['files'])
  })
})
