// @vitest-environment jsdom
import { act } from 'react'
import { createRoot, type Root } from 'react-dom/client'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider, useI18n } from './context'

let container: HTMLDivElement | undefined
let root: Root | undefined
const storage = new Map<string, string>()

function Readout() {
  const { locale, t } = useI18n()
  return <span>{locale}:{t.common.save}</span>
}

beforeEach(() => {
  storage.clear()
  vi.stubGlobal('IS_REACT_ACT_ENVIRONMENT', true)
  vi.stubGlobal('localStorage', {
    getItem: (key: string) => storage.get(key) ?? null,
    setItem: (key: string, value: string) => storage.set(key, value),
    clear: () => storage.clear(),
  })
  container = document.createElement('div')
  document.body.appendChild(container)
  root = createRoot(container)
})

afterEach(() => {
  act(() => root?.unmount())
  container?.remove()
  vi.unstubAllGlobals()
})

describe('web Polish locale', () => {
  it('loads Polish from storage and renders Polish strings', async () => {
    localStorage.setItem('hermes-locale', 'pl')

    await act(async () => {
      root!.render(<I18nProvider><Readout /></I18nProvider>)
    })

    expect(container?.textContent).toBe('pl:Zapisz')
  })
})
