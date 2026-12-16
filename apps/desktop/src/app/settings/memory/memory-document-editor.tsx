import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { $apiRequestScope } from '@/api/client'
import { Button } from '@/components/ui/button'
import {
  getMemoryDocument,
  type MemoryDocument,
  type MemoryTarget,
  type ResolvedOwner,
  resolveOwnerNow,
  saveMemoryDocument
} from '@/hermes'
import { useI18n } from '@/i18n'
import { BrowserApiError } from '@/lib/browser-transport'
import { confirm } from '@/store/confirm'
import { refreshMemoryStatus } from '@/store/memory-status'

import { MemoryDocumentDialog } from './memory-document-dialog'

function sameScope(a: ResolvedOwner, b: ResolvedOwner): boolean {
  return a.connectionId === b.connectionId && a.profile === b.profile
}

export function MemoryDocumentEditor({
  onClose,
  ownerScope,
  target
}: {
  onClose: () => void
  ownerScope: ResolvedOwner
  target: MemoryTarget
}) {
  const { t } = useI18n()
  const m = t.settings.memoryLayers
  const [owner] = useState(() => ownerScope)
  const [ambient] = useState(resolveOwnerNow)
  const scope = useStore($apiRequestScope)
  const moved = !sameScope(scope, ambient) || !sameScope(ownerScope, owner)
  const [base, setBase] = useState<MemoryDocument | null>(null)
  const [latest, setLatest] = useState<MemoryDocument | null>(null)
  const [draft, setDraft] = useState('')
  const action = useRef<'close' | 'save' | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const label = target === 'memory' ? 'MEMORY.md' : 'USER.md'

  useEffect(() => {
    let cancelled = false
    void getMemoryDocument(owner, target)
      .then(doc => {
        if (!cancelled) {
          setBase(doc)
          setDraft(doc.content)
        }
      })
      .catch(err => {
        if (!cancelled) {
          setError(String(err))
        }
      })
    return () => {
      cancelled = true
    }
  }, [owner, target])

  const dirty = !!base && draft !== base.content
  const content = draft
    .split('\n§\n')
    .map(s => s.trim())
    .filter(Boolean)
    .join('\n§\n')
  const chars = Array.from(content).length
  const rest = content.replace(/[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]/gu, '')
  const tokens = chars - Array.from(rest).length + Math.ceil(new TextEncoder().encode(rest).length / 4)

  const canSave = !moved && !latest && dirty && !!base?.enabled && chars > 0 && chars <= base.limit

  async function save() {
    const currentOwner = resolveOwnerNow()
    if (!base || !canSave || action.current || !sameScope(currentOwner, ambient)) {
      return
    }

    action.current = 'save'
    setBusy(true)
    setError('')
    try {
      await saveMemoryDocument(owner, target, base.revision, draft)
      refreshMemoryStatus()
      onClose()
    } catch (err) {
      const current =
        err instanceof BrowserApiError && err.status === 409
          ? await getMemoryDocument(owner, target).catch(() => null)
          : null
      if (current && current.revision !== base.revision) {
        setLatest(current)
      } else {
        setError(t.preview.saveFailed(String(err)))
      }
    } finally {
      action.current = null
      setBusy(false)
    }
  }

  async function cancel() {
    if (action.current) {
      return
    }

    action.current = 'close'
    try {
      if (!dirty || (await confirm({ destructive: true, title: m.editorDiscard }))) {
        onClose()
      }
    } finally {
      action.current = null
    }
  }

  return (
    <MemoryDocumentDialog
      afterEditor={
        <>
          {base && <p className="text-xs text-(--ui-text-tertiary)">{base.enabled ? m.editorHint : m.off}</p>}
          {error && (
            <p className="text-destructive" role="alert">
              {error}
            </p>
          )}
          {latest && (
            <div className="flex flex-col items-start gap-2">
              <p role="alert">
                {t.preview.diskChangedTitle}. {m.editorConflict}
              </p>
              <pre className="max-h-44 w-full overflow-auto whitespace-pre-wrap break-words">{latest.content}</pre>
              <Button
                disabled={moved}
                onClick={() => {
                  setBase(latest)
                  setLatest(null)
                }}
                size="xs"
                variant="text"
              >
                {m.editorReviewed}
              </Button>
            </div>
          )}
        </>
      }
      beforeEditor={
        <>
          {moved && <p role="alert">{t.preview.saveScopeChanged}</p>}
          {base ? (
            <p className={chars > base.limit ? 'text-xs text-destructive' : 'text-xs text-muted-foreground'}>
              {chars} / {base.limit} {m.editorChars} · ≈ {tokens} tokens
            </p>
          ) : (
            !error && <p role="status">{t.common.loading}</p>
          )}
        </>
      }
      canSave={canSave}
      filename={label}
      initialValue={base?.content ?? null}
      onChange={setDraft}
      onClose={() => void cancel()}
      onSave={() => void save()}
      profileLabel={owner.profile ?? undefined}
      readOnly={moved || !base?.enabled}
      saving={busy}
    />
  )
}
