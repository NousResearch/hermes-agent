import type { NavigateFunction } from 'react-router'

import type { ArtifactRecord } from '@/app/artifacts/artifact-utils'
import type { IndexedChat } from '@/app/artifacts/item-index-snapshot'
import { requestComposerFocus } from '@/app/chat/composer/focus'
import { startSimplifiedAgentSession } from '@/app/chat/sidebar/simplified-new-session-model'
import { getRuntimeI18nLocale } from '@/i18n/runtime'
import { freshDraftScope, requestComposerDraftSync, stashSessionDraft } from '@/store/composer'
import { $activeConnectionId } from '@/store/connections'
import { notify } from '@/store/notifications'
import { freshSessionServed } from '@/store/profile'

import type { ItemSource } from './item-source'
import { jumpToItemSource } from './item-source-jump'
import { openItemChat } from './library-actions'
import { librarySourceCopy } from './library-source-copy'

/** Open the item's chat at the message that delivered it. */
export async function openItemSource(
  item: ArtifactRecord,
  chat: IndexedChat | undefined,
  source: ItemSource,
  navigate: NavigateFunction
): Promise<void> {
  openItemChat(item, chat, navigate)

  if (!(await jumpToItemSource(item.sessionId, source))) {
    notify({ kind: 'info', message: librarySourceCopy(getRuntimeI18nLocale()).jumpFailed })
  }
}

/** Put the request that made the item into a new chat's message box, with the same agent on the same
 *  machine. It is only a draft: the user edits it and sends it. */
export async function reuseItemRequest(
  item: ArtifactRecord,
  chat: IndexedChat | undefined,
  text: string
): Promise<void> {
  const connectionId = chat?.connectionId ?? 'local'

  startSimplifiedAgentSession({
    // Without a machine list there is only this computer, and its agents open by profile alone.
    connectionId: connectionId !== 'local' || $activeConnectionId.get() ? connectionId : null,
    profile: chat?.profile ?? item.profile ?? 'default'
  })
  await freshSessionServed()

  // The message box may already be mounted: save what it holds, then have it load the new draft.
  requestComposerDraftSync('flush')
  stashSessionDraft(freshDraftScope(), text, [])
  requestComposerDraftSync('reload')
  requestComposerFocus('main')
}
