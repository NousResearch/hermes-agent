import { describe, expect, it } from 'vitest'

import { agentModelLabel } from './agent-model-label'

describe('agentModelLabel', () => {
  it('has nothing to say without a model', () => {
    expect(agentModelLabel(null)).toBeNull()
    expect(agentModelLabel('   ')).toBeNull()
    expect(agentModelLabel(undefined)).toBeNull()
  })

  it('shows the short name the composer pill uses', () => {
    expect(agentModelLabel('claude-opus-4-5-20251101')).toBe('Opus 4.5')
    expect(agentModelLabel('openai/gpt-5.1')).toBe('GPT-5.1')
  })

  it('keeps a long unknown id readable', () => {
    expect(agentModelLabel('acme-labs/very-long-experimental-checkpoint-model-name-v17-rc3-thinking')).toBe(
      'Very Long Experimental Checkpoint Model Name V17 Rc3 · Thinking'
    )
  })
})
