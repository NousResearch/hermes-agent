import { EditorState, type Extension, RangeSetBuilder, StateEffect, StateField } from '@codemirror/state'
import { Decoration, type DecorationSet, EditorView, ViewPlugin } from '@codemirror/view'
import type { TokensResult } from '@pierre/highlights'

import { SOURCE_VIEW_THEME } from './shiki-config'

// Measured in the app: a pass takes about 50 ms at this size, and up to 290 ms at 240,000 characters.
const MAX_CHARS = 150_000
const RECOLOR_MS = 100

const setColors = StateEffect.define<DecorationSet>()

const colors = StateField.define<DecorationSet>({
  create: () => Decoration.none,
  // A keystroke only shifts the colors already there; the next pass corrects them.
  update: (value, tr) => tr.effects.find(effect => effect.is(setColors))?.value ?? value.map(tr.changes),
  provide: field => EditorView.decorations.from(field)
})

// The highlighter hands equal tokens one shared style object. Reusing its mark across passes lets the
// editor see at a glance which text kept its color.
const marks = new WeakMap<object, Decoration>()

function toDecorations({ tokens }: TokensResult): DecorationSet {
  const builder = new RangeSetBuilder<Decoration>()

  for (const { content, htmlStyle, offset } of tokens.flat()) {
    if (!htmlStyle || !content.trim()) {
      continue
    }

    let mark = marks.get(htmlStyle)

    if (!mark) {
      const style = Object.entries(htmlStyle)
        .map(([property, value]) => `${property}:${value}`)
        .join(';')

      mark = Decoration.mark({ attributes: { style } })
      marks.set(htmlStyle, mark)
    }

    builder.add(offset, offset + content.length, mark)
  }

  return builder.finish()
}

/**
 * Colors the editor with the read view's own highlighter, for the languages CodeMirror has no grammar for.
 * The `light-dark()` colors follow the app's mode by themselves.
 */
export function readViewHighlighting(language: string): Extension {
  const recolor = ViewPlugin.define(view => {
    let destroyed = false
    let timer: ReturnType<typeof setTimeout> | undefined

    const schedule = () => {
      timer ??= setTimeout(run, RECOLOR_MS)
    }

    const run = () => {
      timer = undefined

      // Dynamic import keeps the highlighter off the cold-start path. Without it the text stays plain.
      void import('./highlight-engine')
        .then(({ highlightDualTokens }) => {
          if (destroyed) {
            return
          }

          // Redrawing the line under an input method would break the character being composed.
          if (view.composing) {
            return schedule()
          }

          // Read only now, so the colors always belong to the text on screen.
          const { doc } = view.state

          view.dispatch({
            effects: setColors.of(
              doc.length > MAX_CHARS
                ? Decoration.none
                : toDecorations(highlightDualTokens(doc.toString(), language, SOURCE_VIEW_THEME))
            )
          })
        })
        .catch(() => undefined)
    }

    run()

    return {
      destroy: () => {
        destroyed = true
        clearTimeout(timer)
      },
      update: ({ docChanged }) => {
        if (docChanged) {
          schedule()
        }
      }
    }
  })

  // `.dark .shiki` (styles.css) softens the read view's colors in dark mode; the same class softens these.
  return [colors, recolor, EditorView.contentAttributes.of({ class: 'shiki' })]
}

/** What Mod-/ writes, for a language without a CodeMirror grammar to say so. */
export const lineComment = (line: string): Extension => EditorState.languageData.of(() => [{ commentTokens: { line } }])
