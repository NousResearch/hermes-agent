import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

// A theme's surface can render dark while the stored light/dark preference says
// "light" (themes/context `renderedModeFor` decides from the background). The
// CodeMirror token palette must follow what was painted (renderedMode), not the
// preference (resolvedMode) — otherwise the editor draws GitHub-light ink
// (#1f2328) on a dark surface.
vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', renderedMode: 'dark' })
}))

vi.mock('./code-editor-theme', () => ({
  githubEditorTheme: vi.fn((_dark: boolean) => [])
}))

import { CodeEditor } from './code-editor'
import { githubEditorTheme } from './code-editor-theme'

const paletteSpy = vi.mocked(githubEditorTheme)

afterEach(() => {
  cleanup()
  paletteSpy.mockClear()
})

describe('CodeEditor token palette', () => {
  it('keys the syntax palette off the rendered surface, not resolvedMode', () => {
    render(<CodeEditor filePath="SOUL.md" framed initialValue="# notes" onChange={() => {}} />)

    expect(paletteSpy).toHaveBeenCalled()
    expect(paletteSpy).toHaveBeenCalledWith(true)
  })
})
