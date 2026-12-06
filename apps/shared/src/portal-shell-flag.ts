/**
 * Release kill switch for the redesigned (Portal) desktop shell.
 *
 * Flip this single constant to `false` to ship a patch from `main` without the
 * redesign: both Electron main (window chrome, titlebar height, traffic lights)
 * and the renderer default to classic, ignore persisted opt-in values, and hide
 * the Settings toggle and its search entry from users.
 *
 * Developers can still preview the redesign locally with `?shell=redesign`.
 */
export const PORTAL_SHELL_RELEASE_ENABLED: boolean = true
