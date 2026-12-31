import { claimFloatingComposer } from '@/app/chat/composer/floating-target'
import { getActiveComposer, getVisibleComposerSurfaceId } from '@/app/chat/composer/focus'
import { $previewTabs } from '@/store/preview'
import { previewTabComposerTarget } from '@/store/preview-ownership'
import { $currentCwd } from '@/store/session'
import { sessionWorkspaceCwd } from '@/store/session-cwd'

const TILE = 'tile:'

/**
 * Hand the composer over to the chat that owns preview tab `tabId`, as clicking that chat does, so what
 * goes to the `'active'` composer next lands there and may take focus. A pinned tab belongs to every
 * chat: it leaves the active composer alone, as does a tab whose chat is not on screen. Returns the
 * folder of the chat that will receive it, which file references are written against.
 */
export function activatePreviewChat(tabId: string): string {
  const owner = previewTabComposerTarget($previewTabs.get(), tabId)
  const surface = owner === 'active' ? null : getVisibleComposerSurfaceId(owner)

  if (surface) {
    claimFloatingComposer(surface)
  }

  const chat = getActiveComposer('insertRefs')

  return chat.startsWith(TILE) ? sessionWorkspaceCwd(chat.slice(TILE.length)) : $currentCwd.get()
}
