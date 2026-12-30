import type { EditorState } from '@codemirror/state'
import { EditorView } from '@codemirror/view'
import { type ReactNode, useCallback, useRef } from 'react'

import {
  requestComposerAttachText,
  requestComposerFocus,
  requestComposerInsert,
  requestComposerInsertRefs
} from '@/app/chat/composer/focus'
import { droppedFileInlineRef } from '@/app/chat/composer/inline-refs'
import { shouldConvertPasteToAttachment } from '@/app/chat/composer/large-paste'
import { registerSelectionSender } from '@/app/chat/composer/selection-chord'
import { contextPath } from '@/lib/chat-runtime'

import { activatePreviewChat } from './preview-chat-target'

function selectedCode({ doc, selection }: EditorState) {
  const { from, to } = selection.main
  const last = doc.lineAt(to)
  const start = doc.lineAt(from).number

  // Ending at column 0 selects the break before that line, not the line.
  return {
    end: to === last.from ? Math.max(start, last.number - 1) : last.number,
    start,
    text: doc.sliceString(from, to)
  }
}

/** `text` as a fenced block under its file and lines. The fence outgrows any backticks inside. */
export function codeBlockForChat(path: string, start: number, end: number, text: string): string {
  const longest = Array.from(text.matchAll(/`+/g)).reduce((most, [run]) => Math.max(most, run.length), 0)
  const fence = '`'.repeat(Math.max(3, longest + 1))

  // The name is in backticks, or a message that starts with `/notes.txt:1` reads as a slash command.
  return `\`${path}:${end > start ? `${start}-${end}` : start}\`\n${fence}\n${text}${text.endsWith('\n') ? '' : '\n'}${fence}`
}

/** Code with an `@` goes as the attachment a long paste becomes. In the message itself `@app.get("/x")`
 *  would be sent as a file reference, and `@file:x` or `@diff` expanded, inside a code block too. */
function sendBlock(block: string): void {
  const literal = block.includes('@') || shouldConvertPasteToAttachment(block)

  if (!literal || !requestComposerAttachText(block)) {
    requestComposerInsert(block)
  }
}

/**
 * The box around the file editor. ⌘/Ctrl+L in the focused editor sends its selection to the tab's chat. While
 * the file on disk holds the text, that is the same line reference the read view sends. With unsaved
 * changes, or a disk that differs or may differ (`diskMatches`), it is the text itself, because the agent
 * would read other text at those lines.
 */
export function EditorSelectionToChat({
  children,
  dirty,
  diskMatches,
  filePath,
  tabId
}: {
  children: ReactNode
  dirty: boolean
  diskMatches: () => boolean
  filePath: string
  tabId: string
}) {
  const latest = useRef({ dirty, diskMatches, filePath, tabId })
  latest.current = { dirty, diskMatches, filePath, tabId }

  const rootRef = useCallback((root: HTMLElement | null) => {
    if (!root) {
      return
    }

    return registerSelectionSender(root, () => {
      const dom = root.querySelector<HTMLElement>('.cm-editor')
      const view = dom && EditorView.findFromDOM(dom)

      if (!view?.hasFocus || view.state.selection.main.empty) {
        return null
      }

      const { filePath: path, tabId: tab } = latest.current
      const inline = latest.current.dirty || !latest.current.diskMatches()
      const { end, start, text } = selectedCode(view.state)

      return () => {
        const cwd = activatePreviewChat(tab)
        const ref = droppedFileInlineRef({ line: start, lineEnd: end > start ? end : undefined, path }, cwd)

        if (inline || !ref) {
          sendBlock(codeBlockForChat(contextPath(path, cwd), start, end, text))
        } else {
          requestComposerInsertRefs([ref])
        }

        requestComposerFocus('active')
      }
    })
  }, [])

  return (
    <div className="h-full overflow-hidden" ref={rootRef}>
      {children}
    </div>
  )
}
