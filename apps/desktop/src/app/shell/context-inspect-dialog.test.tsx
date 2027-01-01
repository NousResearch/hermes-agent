import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { ContextInspectDialog, splitPromptSections } from './context-inspect-dialog'

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('ContextInspectDialog', () => {
  it('shows the prompt by top-level section and filters the tool definitions', async () => {
    const prompt = 'You are Hermes.\n# Skills\nlist\n## nested stays inside\n# Memory\nfacts'

    expect(splitPromptSections(prompt).map(section => section.title)).toEqual([null, 'Skills', 'Memory'])

    const fenced = '# Rules\n```bash\n# install\nnpm i\n```\n# Next\nx'
    expect(splitPromptSections(fenced).map(section => section.title)).toEqual(['Rules', 'Next'])

    const requestGateway = vi.fn().mockResolvedValue({
      source: 'live',
      system_prompt: prompt,
      system_prompt_tokens: 12,
      tools: [
        { description: 'Read a file.', name: 'read_file', parameters: { type: 'object' }, tokens: 30 },
        { description: 'Run a command.', name: 'terminal', parameters: null, tokens: 20 }
      ]
    })

    render(<ContextInspectDialog onOpenChange={() => {}} open requestGateway={requestGateway} sessionId="s-1" />)

    await waitFor(() => expect(screen.getByText('Skills')).toBeTruthy())
    expect(requestGateway).toHaveBeenCalledWith('session.context_inspect', { session_id: 's-1' })
    fireEvent.click(screen.getByText('Skills'))
    expect(screen.getByText(/## nested stays inside/)).toBeTruthy()

    fireEvent.change(screen.getByLabelText('Filter tools'), { target: { value: 'command' } })
    expect(screen.queryByText('read_file')).toBeNull()
    expect(screen.getByText('terminal')).toBeTruthy()
  })
})
