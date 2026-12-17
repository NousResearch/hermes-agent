// @vitest-environment node
// D2 contract: the thinking/tool-group disclosure header is a <button>, so the
// stylesheet's button kill-rule used to make a reply's first line unselectable.
// The header text must stay selectable while real controls elsewhere do not.
import { describe, expect, it } from 'vitest'

import styles from '../../../styles.css?inline'

const TOGGLE_RULE = /\[data-slot='disclosure-row-toggle'\]\s*\{[^}]*user-select:\s*text/
const BUTTON_KILL_RULE = /button\s*,\s*\[role='button'\]\s*\{[^}]*user-select:\s*none/

describe('disclosure row selection (D2)', () => {
  it('keeps the disclosure header text selectable', () => {
    expect(styles).toMatch(TOGGLE_RULE)
  })

  it('leaves generic button chrome unselectable', () => {
    expect(styles).toMatch(BUTTON_KILL_RULE)
  })
})