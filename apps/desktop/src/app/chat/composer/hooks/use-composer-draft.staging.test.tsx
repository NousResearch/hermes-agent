import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { clearSessionDraft, mainComposerScope, stashSessionDraft } from '@/store/composer'
import { browseBackward, resetBrowseState } from '@/store/composer-input-history'

import type { QueueEditState } from '../composer-utils'
import { stageComposerReview } from '../focus'
import { composerPlainText } from '../rich-editor'
import { ComposerScopeProvider, MAIN_COMPOSER_SCOPE } from '../scope'

import { useComposerDraft } from './use-composer-draft'

vi.mock('@assistant-ui/react', () => ({
  useAui: () => ({ composer: () => ({ setText: vi.fn() }) }),
  useAuiState: (selector: (state: { composer: { text: string } }) => unknown) => selector({ composer: { text: '' } }),
  useComposerRuntime: () => ({ getState: () => ({ text: '' }), subscribe: () => () => undefined })
}))

const SESSION = 'session-stage'

const queuedEdit: QueueEditState = { attachments: [], draft: 'queued prompt', entryId: 'q-1', sessionKey: SESSION }

function renderComposer(queueEdit: QueueEditState | null = null) {
  function Harness() {
    const draft = useComposerDraft({
      activeQueueSessionKey: SESSION,
      focusKey: null,
      inputDisabled: false,
      queueEditRef: { current: queueEdit },
      sessionId: SESSION
    })

    return <div contentEditable data-slot="composer-rich-input" ref={draft.editorRef} />
  }

  render(
    <ComposerScopeProvider value={MAIN_COMPOSER_SCOPE}>
      <Harness />
    </ComposerScopeProvider>
  )

  return () =>
    composerPlainText(globalThis.document.querySelector<HTMLDivElement>('[data-slot="composer-rich-input"]')!)
}

describe('useComposerDraft — review staging only lands on the real draft (#171786)', () => {
  afterEach(() => {
    cleanup()
    resetBrowseState(SESSION)
    mainComposerScope.clear()
    clearSessionDraft(SESSION)
  })

  it('appends staged notes after the ordinary draft', async () => {
    stashSessionDraft(SESSION, 'my draft', [])
    const text = renderComposer()

    await expect(stageComposerReview([SESSION], 'note A', () => true)).resolves.toBe(true)
    expect(text()).toBe('my draft\n\nnote A')
  })

  it.each([
    ['editing a queued prompt', () => renderComposer(queuedEdit)],
    [
      'browsing input history',
      () => {
        const text = renderComposer()
        browseBackward(SESSION, 'my draft', ['earlier prompt'])

        return text
      }
    ]
  ])('refuses staging while %s, so the notes stay with the stager', async (_mode, mount) => {
    stashSessionDraft(SESSION, 'my draft', [])
    const text = mount()
    const before = text()

    await expect(stageComposerReview([SESSION], 'note A', () => true)).resolves.toBe(false)
    expect(text()).toBe(before)
  })
})
