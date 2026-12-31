import type { QueryClient } from '@tanstack/react-query'
import type { ChangeEvent, RefObject } from 'react'

import { saveHermesConfig } from '@/hermes'
import { confirm } from '@/store/confirm'
import { notify, notifyError } from '@/store/notifications'
import type { HermesConfigRecord } from '@/types/hermes'

import { hermesConfigCacheWriter, hermesConfigKey } from '../hooks/use-config-record'

import { type ConfigSettingsDraft, importedOwnedWrites, withWritten } from './config-draft'
import { clearsEnabledToolsets, isPlainObject, mergeConfig, setNested } from './helpers'
import { STT_TOOLSET_QUERY_PREFIX } from './stt-provider-field'

interface OwnedConfigWritesDeps {
  draft: RefObject<ConfigSettingsDraft | null>
  queryClient: QueryClient
  setConfig: (config: HermesConfigRecord) => void
  /** The page's ordinary edit (owned keys in *proposed* are ignored there). */
  applyConfig: (proposed: HermesConfigRecord) => void
  /** Queue a save of the draft; resolves once it has run, saved or refused. */
  saveDraft: () => Promise<void> | undefined
  failedMessage: string
  wipeConfirmTitle: string
}

/**
 * The writes of backend-owned keys (`selection_keys`, e.g. the STT provider): a pick through
 * `PUT .../provider`, or a plain save of just those keys, each joining the page's save queue. The
 * page's value for them comes from the write's answer, so it always equals what the backend has;
 * they are never inferred from a whole-config proposal (only an import reads them, and only the
 * ones its file contains).
 */
export function ownedConfigWrites({
  draft,
  queryClient,
  setConfig,
  applyConfig,
  saveDraft,
  failedMessage,
  wipeConfirmTitle
}: OwnedConfigWritesDeps) {
  /** Register the keys the backend owns for this page (from `selection_keys`). */
  const registerOwnedKeys = (keys: readonly string[]) => {
    const pending = draft.current

    if (pending && keys.some(key => !pending.ownedKeys.includes(key))) {
      pending.ownedKeys = [...new Set([...pending.ownedKeys, ...keys])]
    }
  }

  const runBackendWrite = <T extends { written?: Record<string, unknown> }>(
    write: () => Promise<T>,
    expected: Record<string, unknown>
  ) => {
    const pending = draft.current

    if (!pending) {
      return write()
    }

    registerOwnedKeys(Object.keys(expected))

    for (const [key, value] of Object.entries(expected)) {
      pending.ownedIntent[key] = { value, open: (pending.ownedIntent[key]?.open ?? 0) + 1 }
    }

    const close = () => {
      for (const key of Object.keys(expected)) {
        const intent = pending.ownedIntent[key]

        if (intent && --intent.open === 0) {
          delete pending.ownedIntent[key]
        }
      }
    }

    const run = pending.queue
      .then(write)
      .finally(close)
      .then(async result => {
        // Older backends do not report what the pick wrote: it wrote what was asked.
        const written = result.written ?? expected
        pending.baseline = withWritten(pending.baseline, written)
        pending.config = withWritten(pending.config, written)
        await queryClient.cancelQueries({ queryKey: hermesConfigKey(pending.writeScope), exact: true })
        hermesConfigCacheWriter(pending.writeScope)(pending.baseline)
        setConfig(pending.config)

        if (Object.keys(written).some(key => key.startsWith('stt.'))) {
          void queryClient.invalidateQueries({ queryKey: STT_TOOLSET_QUERY_PREFIX })
        }

        return result
      })

    pending.queue = run.then(
      () => undefined,
      () => undefined
    )

    return run
  }

  /** A plain save of just the owned keys *owned* (dotted key -> value; null: removed). */
  const runOwnedSave = (owned: Record<string, unknown>) => {
    const entries = Object.entries(owned)

    const patch = entries.reduce(
      (next, [key, value]) => (value === null ? next : setNested(next, key, value)),
      {} as HermesConfigRecord
    )

    const unset = entries.filter(([, value]) => value === null).map(([key]) => key.split('.'))

    return runBackendWrite(async () => {
      const result = await saveHermesConfig(patch, draft.current?.writeScope, { unset })

      if (!result.ok) {
        throw new Error(failedMessage)
      }

      return { written: owned }
    }, owned)
  }

  // Merged over the page as the backend merges it over the file, so what the file leaves out keeps
  // showing its saved value. The only place an owned key is read from a whole config: each owned key
  // the imported file contains is its own write, queued after any in flight (absent keys stay
  // untouched); the rest is an ordinary edit, saved at once. An import the user cancels (it would
  // clear Enabled Toolsets) writes neither. Resolves true once all of it is saved; a refused plain
  // save has already said so.
  const importConfig = async (imported: HermesConfigRecord): Promise<boolean> => {
    const pending = draft.current

    if (!pending) {
      return false
    }

    if (
      clearsEnabledToolsets(pending.config, imported) &&
      (!(await confirm({ destructive: true, title: wipeConfirmTitle })) || draft.current !== pending)
    ) {
      return false
    }

    const owned = importedOwnedWrites(pending, imported)
    const ownedSave = Object.keys(owned).length > 0 ? runOwnedSave(owned) : undefined

    pending.imported = mergeConfig(pending.imported ?? {}, imported)
    applyConfig(mergeConfig(pending.config, imported))
    const version = pending.version

    await Promise.all([ownedSave, saveDraft()])

    return pending.savedVersion >= version
  }

  /** Read a settings file chosen in the import input and import it. */
  const importFile = (e: ChangeEvent<HTMLInputElement>, copy: { imported: string; invalidJson: string }) => {
    const file = e.target.files?.[0]

    if (!file) {
      return
    }

    const importText = async (text: string) => {
      let imported: unknown

      try {
        imported = JSON.parse(text)
      } catch (err) {
        notifyError(err, copy.invalidJson, { durationMs: 0 })

        return
      }

      if (!isPlainObject(imported)) {
        notify({ kind: 'error', durationMs: 0, message: copy.invalidJson })

        return
      }

      try {
        if (await importConfig(imported)) {
          notify({ kind: 'success', message: copy.imported })
        }
      } catch (err) {
        notifyError(err, failedMessage, { durationMs: 0 })
      }
    }

    const reader = new FileReader()

    reader.onload = () => void importText(String(reader.result))
    reader.readAsText(file)
    e.target.value = ''
  }

  /** After a plain save: what autodetect runs (and whether speech-to-text is off) follows stt.*. */
  const afterPlainSave = (patch: HermesConfigRecord) => {
    if ('stt' in patch) {
      void queryClient.invalidateQueries({ queryKey: STT_TOOLSET_QUERY_PREFIX })
    }
  }

  return { afterPlainSave, importFile, registerOwnedKeys, runBackendWrite, runOwnedSave }
}
