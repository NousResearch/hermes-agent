/** Fence languages whose body is a shell command a person could paste into a terminal. */
const SHELL_FENCE_LANGUAGES = /^(?:bash|sh|shell|zsh)$/i

/** Control characters (beyond tab and newline) and bidi overrides. A fence carrying one can show
 *  one command and run another (an escape sequence, a hidden reorder), so it never gets Run. */
const HIDDEN_INPUT = /[\p{Cc}\p{Bidi_Control}]/u

/** Whether a chat code fence can offer "Run in terminal": a shell language, a non-empty body, and
 *  nothing in it that the terminal would act on differently from what the fence shows. */
export function isRunnableShellFence(language: string | undefined, code: string): boolean {
  if (!language || !SHELL_FENCE_LANGUAGES.test(language.trim())) {
    return false
  }

  const body = code.replace(/\r\n/g, '\n').trim()

  return Boolean(body) && !HIDDEN_INPUT.test(body.replace(/[\t\n]/g, ''))
}
