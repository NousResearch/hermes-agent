import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

async function renderShellForSearch(search: string) {
  vi.resetModules()
  window.history.replaceState({}, '', `/${search}`)
  const { ContribShellFrame } = await import('./shell-frame')

  return render(
    <ContribShellFrame>
      <div data-slot="layout-cover" />
    </ContribShellFrame>
  )
}

afterEach(() => {
  cleanup()
  window.history.replaceState({}, '', '/')
})

describe('ContribShellFrame data-auxiliary-window stamp', () => {
  it.each([
    { expected: true, label: 'secondary popout window (?win=secondary)', search: '?win=secondary' },
    { expected: true, label: 'subagent watch window (?win=secondary&watch=1)', search: '?win=secondary&watch=1' },
    { expected: false, label: 'primary main window (no query)', search: '' },
    { expected: false, label: 'peer window (?peer=1)', search: '?peer=1' }
  ])('$label -> data-auxiliary-window=$expected', async ({ expected, search }) => {
    const { container } = await renderShellForSearch(search)
    const shell = container.querySelector('[data-contrib-shell]')

    expect(shell).not.toBeNull()
    expect(shell?.hasAttribute('data-auxiliary-window')).toBe(expected)
  })
})
