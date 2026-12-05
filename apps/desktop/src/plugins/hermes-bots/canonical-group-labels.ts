import { useI18n } from '@hermes/plugin-sdk'
import { useMemo } from 'react'

import { useBots } from './i18n'

/** The room's copy: ``canonical``'s own strings plus the core controls the canonical pages reuse. */
export type CanonicalGroupLabels = ReturnType<typeof useCanonicalGroupLabels>

/** Hosted group copy stays plugin-owned; generic controls reuse the core catalog. One object per locale: the
 *  history rows are memoised on it, so a fresh object each render would re-render every row on every keystroke. */
export function useCanonicalGroupLabels() {
  const { t } = useI18n()
  const { canonical, group } = useBots()

  return useMemo(() => ({
    ...canonical,
    back: t.common.back,
    cancel: t.common.cancel,
    close: t.common.close,
    refresh: t.common.refresh,
    retry: t.common.retry,
    send: t.common.send,
    stop: t.composer.stop,
    discard: t.composer.queueLostDiscard,
    details: t.notifications.details,
    download: t.fileMenu.download,
    rename: t.fileMenu.renameTitle,
    renameLabel: t.fileMenu.renameLabel,
    save: t.common.save,
    disband: group.disbandAction,
    disbanding: group.disbanding,
    disbandDone: group.disbandDone,
    disbanded: group.disbanded,
    disbandDescPrefix: group.disbandDescPrefix,
    disbandDescSuffix: group.disbandDescSuffix,
    disbandTitle: group.disbandTitle
  }), [canonical, group, t])
}
