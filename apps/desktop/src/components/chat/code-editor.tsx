import { lazy, Suspense } from 'react'

import { cn } from '@/lib/utils'

import type { CodeEditorApi, CodeEditorProps } from './code-editor-impl'

export type { CodeEditorApi }

const CodeEditorImpl = lazy(async () => ({
  default: (await import('./code-editor-impl')).CodeEditor
}))

export function CodeEditor(props: CodeEditorProps) {
  return (
    <Suspense fallback={<div className={cn('h-full min-h-0 overflow-hidden', props.className)} />}>
      <CodeEditorImpl {...props} />
    </Suspense>
  )
}
