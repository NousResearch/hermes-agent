/**
 * The guest expression behind a page read. `innerText` of the top document stops
 * at every frame boundary (and is empty for a `<frameset>`), so same-origin
 * frames are walked too, each as a labelled section. A frame the guest may not
 * enter is named rather than dropped. Frames inside a shadow root, or nested
 * more than five levels deep, are not visited.
 *
 * A source string, not a stringified function: it runs inside the webview, where
 * no bundler helper exists.
 */
export const PREVIEW_PAGE_TEXT_SCRIPT = `(() => {
  const sections = []
  const walk = (doc, depth) => {
    for (const frame of doc.querySelectorAll('iframe, frame')) {
      if (frame.checkVisibility && !frame.checkVisibility({ checkVisibilityCSS: true, visibilityProperty: true })) {
        continue
      }

      let child = null

      try {
        child = frame.contentDocument
      } catch {
        child = null
      }

      if (!child) {
        sections.push('[Frame not readable from this page: ' + (frame.src || 'no URL').slice(0, 300) + ']')
        continue
      }

      const text = child.body ? child.body.innerText || '' : ''

      if (text.trim()) {
        sections.push('[Frame: ' + child.URL + ']\\n' + text)
      }

      if (depth < 5) {
        walk(child, depth + 1)
      }
    }
  }

  const top = document.body ? document.body.innerText || '' : ''
  walk(document, 1)

  return [top, ...sections].filter(part => part.trim()).join('\\n\\n')
})()`
