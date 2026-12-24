import { type ComponentProps, lazy, Suspense } from 'react'

import type { CodeEditorApi, CodeEditor as CodeEditorComponent } from './code-editor'

export type { CodeEditorApi }

const LazyCodeEditorImpl = lazy(() => import('./code-editor').then(mod => ({ default: mod.CodeEditor })))

/**
 * Lazy-loaded CodeMirror editor wrapper (#174029). Keeps `@codemirror/*` and
 * `@codemirror/language-data` (100+ language grammars) out of the cold-start
 * entry bundle until a user opens an edit dialog or file editor.
 */
export function LazyCodeEditor(props: ComponentProps<typeof CodeEditorComponent>) {
  return (
    <Suspense fallback={null}>
      <LazyCodeEditorImpl {...props} />
    </Suspense>
  )
}
