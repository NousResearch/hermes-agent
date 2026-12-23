// Kept in its own module so esbuild puts the ~695 KB base64-inlined OAuth
// callback fonts into a lazy chunk instead of the eager main-process bundle.
declare const __HERMES_CALLBACK_FONTS__: string

export const callbackFonts = typeof __HERMES_CALLBACK_FONTS__ === 'undefined' ? '' : __HERMES_CALLBACK_FONTS__
