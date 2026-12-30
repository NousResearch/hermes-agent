import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { createPreviewConsoleState } from './preview-console-state'
import { PreviewLoadError } from './preview-pane'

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
})
