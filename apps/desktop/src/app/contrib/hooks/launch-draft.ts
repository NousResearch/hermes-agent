import { requestComposerFocus, requestComposerInsertAcked } from '@/app/chat/composer/focus'
import { translateNow } from '@/i18n/runtime'
import { isSlashCommandText } from '@/lib/chat-runtime'
import { $composerDraft } from '@/store/composer'
import { notify } from '@/store/notifications'
import { freshSessionServed, requestFreshSession } from '@/store/profile'

export type LaunchDraftPayload =
  | { ok: true; source: string; text: string }
  | { ok: false; limitBytes: number; reason: 'empty' | 'not-text' | 'too-large' | 'unreadable'; source: string }

interface LaunchDraftDeps {
  draft: () => string
  freshChat: () => Promise<void>
  focus: () => void
  insert: (text: string) => Promise<boolean>
  notify: typeof notify
  t: (key: string, ...args: unknown[]) => string
}

const defaultDeps: LaunchDraftDeps = {
  draft: () => $composerDraft.get(),
  freshChat: async () => {
    requestFreshSession()
    await freshSessionServed()
  },
  focus: () => requestComposerFocus('main'),
  insert: text => requestComposerInsertAcked(text, { mode: 'block', target: 'main' }),
  notify,
  t: translateNow
}

/**
 * Show a `hermes desktop --draft-file` draft in a new chat, unsent.
 *
 * The text goes into the composer literally (nothing is sent, run or
 * attached) and a notice names where it came from. Text already in the new
 * chat's composer is never replaced: the draft is then left out and the
 * notice says so.
 */
export async function openLaunchDraft(payload: LaunchDraftPayload, deps: LaunchDraftDeps = defaultDeps): Promise<void> {
  const { t } = deps

  if (!payload.ok) {
    const limitKb = Math.floor(payload.limitBytes / 1024)
    deps.notify({
      kind: 'error',
      title: t('launchDraft.refusedTitle', payload.source),
      message: payload.reason === 'too-large' ? t('launchDraft.tooLarge', limitKb) : t('launchDraft.unreadable')
    })

    return
  }

  await deps.freshChat()

  if (deps.draft().trim()) {
    deps.notify({ kind: 'warning', title: t('launchDraft.keptTitle'), message: t('launchDraft.kept', payload.source) })

    return
  }

  if (!(await deps.insert(payload.text))) {
    deps.notify({
      kind: 'error',
      title: t('launchDraft.refusedTitle', payload.source),
      message: t('launchDraft.unreadable')
    })

    return
  }

  deps.focus()
  deps.notify({
    kind: isSlashCommandText(payload.text) ? 'warning' : 'info',
    title: t('launchDraft.openedTitle', payload.source),
    message: isSlashCommandText(payload.text) ? t('launchDraft.slash') : t('launchDraft.opened'),
    placement: 'default'
  })
}
