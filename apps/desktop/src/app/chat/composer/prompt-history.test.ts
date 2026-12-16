import { describe, expect, it } from 'vitest'

import { suggestFromHistory } from './prompt-history'

describe('suggestFromHistory', () => {
  it("completes the draft's last line from the newest matching history line, as the CLI does", () => {
    const entries = ['fix the lint errors', 'deploy staging\nfix the tests in gateway/', 'fix the tests']

    expect(suggestFromHistory('fix the', entries)).toBe(' lint errors')
    expect(suggestFromHistory('notes:\nfix the t', entries)).toBe('ests in gateway/')
    expect(suggestFromHistory('fix the lint errors', entries)).toBeNull()
    expect(suggestFromHistory('   ', entries)).toBeNull()
    expect(suggestFromHistory('Fix', entries)).toBeNull()
  })
})
