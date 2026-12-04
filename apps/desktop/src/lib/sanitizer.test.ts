import DOMPurify from 'dompurify'
import { describe, expect, it } from 'vitest'

// Nothing in the renderer sets SAFE_FOR_TEMPLATES today, so the sanitizer's
// template guarantee is only a version floor: GHSA-hrxw-jjj6-2g2j (CVE-2026-144292)
// let a nested <form> survive sanitize() as separate text-node braces that merge
// into a live `{{…}}` expression on the consumer's reparse of innerHTML. Anything
// below 3.5.0 passes the first assertion and fails the second.
const nestedForm = `<form><div>{</form><form>{constructor.constructor('alert(1)')()}</form>}`

const reparse = (clean: string): string => {
  const host = document.createElement('div')
  host.innerHTML = clean

  return host.textContent ?? ''
}

describe('DOMPurify SAFE_FOR_TEMPLATES', () => {
  it('leaves no live template expression when a nested form is reparsed', () => {
    const clean = DOMPurify.sanitize(nestedForm, { SAFE_FOR_TEMPLATES: true })

    expect(clean).not.toContain('{{')
    expect(reparse(clean)).not.toContain('{{')
  })

  it('still scrubs a plain expression', () => {
    const clean = DOMPurify.sanitize(`<p>{{constructor.constructor('alert(1)')()}}</p>`, {
      SAFE_FOR_TEMPLATES: true
    })

    expect(reparse(clean)).not.toContain('{{')
  })
})
