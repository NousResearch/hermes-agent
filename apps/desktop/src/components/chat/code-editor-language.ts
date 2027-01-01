import { LanguageDescription } from '@codemirror/language'
import { languages } from '@codemirror/language-data'
import type { Extension } from '@codemirror/state'

import { shikiLanguageForFilename } from '@/lib/markdown-code'
import { classifyLocalPreviewFile, fileBasename } from '@/lib/preview-file-target'

import { lineComment, readViewHighlighting } from './code-editor-highlight'

/** Read-view language → its CodeMirror name, only where the two names differ. */
const CODEMIRROR_NAME: Record<string, string> = {
  docker: 'dockerfile',
  dotenv: 'shell',
  mdx: 'markdown'
}

/** Languages only the read view's highlighter knows, and how each starts a line comment.
 *  JSON with comments is here because CodeMirror's JSON marks every comment as an error. */
const READ_VIEW_ONLY: Record<string, string> = {
  elixir: '#',
  fish: '#',
  graphql: '#',
  ini: '#',
  json5: '//',
  jsonc: '//',
  make: '#',
  nix: '#',
  terraform: '#',
  zig: '//'
}

/** Syntax support for a file: CodeMirror's grammar when it has one, else the read view's colors. */
export async function loadEditorLanguage(filePath: string): Promise<Extension> {
  const language = shikiLanguageForFilename(filePath) || classifyLocalPreviewFile(filePath).language
  const comment = READ_VIEW_ONLY[language]

  const known =
    LanguageDescription.matchFilename(languages, fileBasename(filePath)) ??
    (comment ? null : LanguageDescription.matchLanguageName(languages, CODEMIRROR_NAME[language] ?? language, false))

  if (known) {
    return known.load()
  }

  if (language === 'text') {
    return []
  }

  return [readViewHighlighting(language), comment ? lineComment(comment) : []]
}
