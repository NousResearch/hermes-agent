import { expect, it } from 'vitest'

import styles from './styles.css?inline'

// A transition or animation started in a window without frames never ends, and
// keeps the DOM it ran on alive after removal.
it('starts no transition or animation while the window is hidden', () => {
  const rule = styles.match(
    /:root\[data-renderer-animations-paused\] \*,\s*:root\[data-renderer-animations-paused\] \*::before,\s*:root\[data-renderer-animations-paused\] \*::after\s*\{([^}]*)\}/
  )?.[1]

  expect(rule).toMatch(/transition:\s*none\s*!important/)
  expect(rule).toMatch(/animation:\s*none\s*!important/)
})
