/**
 * Clipboard text shaped like a dictation app's paste (Wispr Flow pads its
 * transcript with a leading space so it joins prior text). Paired with the
 * clipboard's concealed-paste marker before a paste auto-sends; the shape check
 * keeps a password manager's concealed paste (no leading space) out.
 */
export function isDictationPasteShape(raw: string): boolean {
  return /^[ \t]/.test(raw) && raw.trim().length > 0
}

/**
 * A dictation app's paste is a finished utterance, so send it like Enter would.
 * The clipboard probe settles after the paste handler has inserted the text, so
 * `submit` reads the complete draft.
 */
export async function sendIfDictatedPaste(raw: string, submit: () => void): Promise<void> {
  if (!isDictationPasteShape(raw)) {
    return
  }

  const dictated = await window.hermesDesktop?.clipboardIsDictation?.().catch(() => false)

  if (dictated) {
    submit()
  }
}
