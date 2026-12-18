import { $freshDraftKey, requestComposerDraftSync, stashSessionDraft, takeSessionDraft } from './composer'

/** How long a seed waits for the new chat it was asked for to open before giving up. */
const FRESH_CHAT_WAIT_MS = 5000
/** Lets the new chat's composer mount and adopt its draft key before the seed lands. */
const SEED_SETTLE_MS = 300

/** Starts the new chat that was just requested on a suggested sentence, never over words the user
 *  already typed there. Call it right after asking for the new chat: the seed belongs to the fresh
 *  draft key that request mints, so a second New Chat opened meanwhile keeps its own empty
 *  composer. The words stay an editable draft: nothing is sent. The editor owns its text and only
 *  reads the per-scope stash, so the sentence goes into that chat's stash and the composer
 *  repaints from it while that chat is still the one on screen. */
export function seedFreshChatDraft(text: string) {
  let settle: ReturnType<typeof setTimeout> | undefined

  const stop = $freshDraftKey.listen(key => {
    stop()
    clearTimeout(expire)
    settle = setTimeout(() => seedDraftKey(key, text), SEED_SETTLE_MS)
  })

  const expire = setTimeout(stop, FRESH_CHAT_WAIT_MS)

  return () => {
    stop()
    clearTimeout(expire)
    clearTimeout(settle)
  }
}

function seedDraftKey(key: string, text: string) {
  const onScreen = $freshDraftKey.get() === key

  if (onScreen) {
    requestComposerDraftSync('flush')
  }

  const current = takeSessionDraft(key)

  if (current.text.trim()) {
    return
  }

  stashSessionDraft(key, text, current.attachments)

  if (onScreen) {
    requestComposerDraftSync('reload')
  }
}
