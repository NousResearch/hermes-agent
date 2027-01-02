export const INTERPOLATION_RE = /\{!(.+?)\}/g

export const hasInterpolation = (s: string) => /\{!.+?\}/.test(s)

/**
 * Whether a composer line runs in the shell (`!git status`) instead of going to the model. Text after
 * two or more `!` is a message (`!!! that is wrong`): there is no shell history for `!!` to repeat.
 * The `!` must be the first character, so an indented `  ![chart](a.png)` is a message; the classic CLI
 * (`is_bang_command`, hermes_cli/bang_shell.py) has the same rule but ignores leading spaces.
 */
export const isBangCommand = (s: string) => /^!(?!!)|^!!\s*$/.test(s)
