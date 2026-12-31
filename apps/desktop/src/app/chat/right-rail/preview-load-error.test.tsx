import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { createPreviewConsoleState } from './preview-console-state'
import { PreviewLoadError, PreviewPane } from './preview-pane'

afterEach(cleanup)

const renderError = (consoleOpen: boolean) => {
  const consoleState = createPreviewConsoleState()
  consoleState.setHeight(240)
  consoleState.setOpen(consoleOpen)

  const { container } = render(
    <I18nProvider configClient={null} initialLocale="en">
      <PreviewLoadError
        consoleOpen={consoleOpen}
        consoleState={consoleState}
        error={{ code: 0, description: 'offline', url: 'http://127.0.0.1:9/' }}
        onRetry={() => {}}
      />
    </I18nProvider>
  )

  const panel = container.querySelector('[style*="--preview-error-bottom"]') as HTMLElement | null

  return panel?.style.getPropertyValue('--preview-error-bottom') ?? null
}

describe('preview load-error console inset', () => {
  it('does not reserve console height while the console is closed', () => {
    expect(renderError(false)).toBe('0px')
  })

  it('reserves the console height while the console is open', () => {
    expect(renderError(true)).toBe('240px')
  })
})

describe('preview certificate error', () => {
  const renderCertificateError = (url: string) => {
    const onOpenAnyway = vi.fn()
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <PreviewLoadError
          consoleOpen={false}
          consoleState={createPreviewConsoleState()}
          error={{ code: -202, description: 'ERR_CERT_AUTHORITY_INVALID', url }}
          onOpenAnyway={onOpenAnyway}
          onRetry={() => {}}
        />
      </I18nProvider>
    )
    expect(screen.getByText("This site's certificate is not trusted")).toBeTruthy()

    return onOpenAnyway
  }

  it('offers a way past an untrusted certificate on a local address', () => {
    const onOpenAnyway = renderCertificateError('https://192.168.1.1:8443/')
    fireEvent.click(screen.getByRole('button', { name: 'Open anyway' }))
    expect(onOpenAnyway).toHaveBeenCalledOnce()
  })

  it('offers none on a public address', () => {
    renderCertificateError('https://example.com/')
    expect(screen.queryByRole('button', { name: 'Open anyway' })).toBeNull()
  })

  // Electron rejects a typed address with its own wrapper around the network error; the pane
  // must still know a certificate problem when it sees one.
  it('offers Open anyway when a typed local address has an untrusted certificate', async () => {
    let rendered!: ReturnType<typeof render>
    await act(async () => {
      rendered = render(
        <PreviewPane
          target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
        />
      )
    })

    const failure = new Error(
      "Error invoking remote method 'GUEST_VIEW_MANAGER_CALL': Error: ERR_CERT_AUTHORITY_INVALID (-202) loading 'https://localhost:8443/'"
    )

    Object.assign(rendered.container.querySelector('webview')!, { loadURL: () => Promise.reject(failure) })
    const address = rendered.getByRole('textbox', { name: 'Address' })

    await act(async () => {
      fireEvent.focus(address)
      fireEvent.change(address, { target: { value: 'https://localhost:8443' } })
      fireEvent.keyDown(address, { key: 'Enter' })
    })

    expect(await rendered.findByRole('button', { name: 'Open anyway' })).toBeTruthy()
    expect(rendered.container.textContent).not.toContain('GUEST_VIEW_MANAGER_CALL')
  })

  it.each([
    ['ERR_FAILED (-2)', 'stopped'],
    ['ERR_ABORTED (-3)', 'replaced']
  ])('shows no error page for a typed address whose load ends with %s: it was %s', async code => {
    const rendered = render(
      <PreviewPane
        target={{ kind: 'url', label: 'Preview', source: 'http://localhost:5174', url: 'http://localhost:5174' }}
      />
    )
    const loadURL = vi.fn(() => Promise.reject(new Error(`Error: ${code} loading 'https://slow.test/'`)))
    Object.assign(rendered.container.querySelector('webview')!, { loadURL })
    const address = rendered.getByRole('textbox', { name: 'Address' })

    await act(async () => {
      fireEvent.focus(address)
      fireEvent.change(address, { target: { value: 'https://slow.test/' } })
      fireEvent.keyDown(address, { key: 'Enter' })
    })
    await vi.waitFor(() => expect(loadURL).toHaveBeenCalledOnce())
    await act(async () => undefined)

    expect(rendered.container.textContent).not.toContain('Preview failed to load')
  })
})
