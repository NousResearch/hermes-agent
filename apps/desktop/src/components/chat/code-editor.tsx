import { lazy, type RefObject, Suspense, useImperativeHandle, useMemo, useRef } from 'react'

import { cn } from '@/lib/utils'

import type { CodeEditorApi, CodeEditorProps } from './code-editor-impl'

export type { CodeEditorApi }

const CodeEditorImpl = lazy(async () => ({
  default: (await import('./code-editor-impl')).CodeEditor
}))

export function CodeEditor({ apiRef, ...rest }: CodeEditorProps) {
  const realApiRef = useRef<CodeEditorApi | null>(null)
  const pendingCursorRef = useRef<null | number>(null)
  const pendingFocusRef = useRef(false)

  // Expose a proxy while the lazy CodeMirror chunk loads so calls like
  // AddServerDialog's setCursor() replay once the real editor mounts.
  useImperativeHandle(
    apiRef,
    () => ({
      focus: () => {
        if (realApiRef.current) {
          realApiRef.current.focus()
        } else {
          pendingFocusRef.current = true
        }
      },
      formatJson: () => realApiRef.current?.formatJson() ?? { error: 'Editor is still loading', ok: false },
      setCursor: (pos: number) => {
        if (realApiRef.current) {
          realApiRef.current.setCursor(pos)
        } else {
          pendingCursorRef.current = pos
        }
      }
    }),
    []
  )

  const forwardedRef = useMemo<RefObject<CodeEditorApi | null>>(
    () => ({
      get current() {
        return realApiRef.current
      },
      set current(api: CodeEditorApi | null) {
        realApiRef.current = api

        if (!api) {
          return
        }

        if (pendingCursorRef.current !== null) {
          const pos = pendingCursorRef.current
          pendingCursorRef.current = null
          api.setCursor(pos)
        }

        if (pendingFocusRef.current) {
          pendingFocusRef.current = false
          api.focus()
        }
      }
    }),
    []
  )

  return (
    <Suspense fallback={<div className={cn('h-full min-h-0 overflow-hidden', rest.className)} />}>
      <CodeEditorImpl {...rest} apiRef={apiRef ? forwardedRef : undefined} />
    </Suspense>
  )
}
