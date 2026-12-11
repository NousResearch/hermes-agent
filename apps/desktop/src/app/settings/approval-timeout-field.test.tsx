import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { ConfigField } from './config-field'

afterEach(cleanup)

function unitCombobox(name: RegExp | string = 'Approval timeout unit') {
  return screen.getByRole('combobox', { name })
}

function selectUnit(unitLabel: string) {
  fireEvent.keyDown(unitCombobox(/unit/i), { key: 'Enter' })
  fireEvent.click(screen.getByRole('option', { name: unitLabel }))
}

function ControlledTimeoutField({
  initialValue,
  onChange
}: {
  initialValue: unknown
  onChange: (value: unknown) => void
}) {
  const [timeout, setTimeoutValue] = useState(initialValue)

  return (
    <ConfigField
      onChange={next => {
        onChange(next)
        setTimeoutValue(next)
      }}
      schema={{ type: 'number' }}
      schemaKey="approvals.timeout"
      value={timeout}
    />
  )
}

describe('ApprovalTimeoutField', () => {
  it('defaults clean minute multiples like 300s to min and non-multiples like 90s to sec', () => {
    const onChange = vi.fn()

    const { rerender } = render(
      <ConfigField onChange={onChange} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={300} />
    )

    const input = screen.getByRole('spinbutton', { name: 'Approval Timeout' }) as HTMLInputElement
    expect(input.value).toBe('5')
    expect(input.inputMode).toBe('decimal')
    expect(unitCombobox().textContent).toContain('min')

    rerender(<ConfigField onChange={onChange} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={600} />)
    expect(input.value).toBe('10')

    cleanup()

    render(<ConfigField onChange={onChange} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={90} />)
    const secInput = screen.getByRole('spinbutton', { name: 'Approval Timeout' }) as HTMLInputElement
    expect(secInput.value).toBe('90')
    expect(secInput.inputMode).toBe('numeric')
    expect(unitCombobox().textContent).toContain('sec')
  })

  it('adopts initial unit on async load unless the user already chose a unit', () => {
    const { rerender } = render(
      <ConfigField onChange={vi.fn()} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={undefined} />
    )

    const input = screen.getByRole('spinbutton', { name: 'Approval Timeout' }) as HTMLInputElement
    expect(input.value).toBe('')
    expect(unitCombobox().textContent).toContain('sec')

    rerender(<ConfigField onChange={vi.fn()} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={300} />)
    expect(input.value).toBe('5')
    expect(unitCombobox().textContent).toContain('min')

    cleanup()

    const manual = render(
      <ConfigField onChange={vi.fn()} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={undefined} />
    )
    selectUnit('min')
    manual.rerender(
      <ConfigField onChange={vi.fn()} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={90} />
    )
    expect((screen.getByRole('spinbutton', { name: 'Approval Timeout' }) as HTMLInputElement).value).toBe('1.5')
    expect(unitCombobox().textContent).toContain('min')
  })

  it('converts losslessly between min and sec on unit switch without mutating the saved timeout', () => {
    const onChange = vi.fn()

    render(<ConfigField onChange={onChange} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={100} />)

    const input = screen.getByRole('spinbutton', { name: 'Approval Timeout' }) as HTMLInputElement
    expect(input.value).toBe('100')

    selectUnit('min')
    expect(input.value).toBe('1.67')
    expect(onChange).not.toHaveBeenCalled()

    selectUnit('sec')
    expect(input.value).toBe('100')
    expect(onChange).not.toHaveBeenCalled()
  })

  it('sends seconds as-is in sec mode and converts minutes (including decimals) to integer seconds', () => {
    const onChange = vi.fn()

    render(<ControlledTimeoutField initialValue={300} onChange={onChange} />)

    const input = screen.getByRole('spinbutton', { name: 'Approval Timeout' }) as HTMLInputElement

    fireEvent.change(input, { target: { value: '2' } })
    expect(onChange).toHaveBeenLastCalledWith(120)

    fireEvent.change(input, { target: { value: '1.5' } })
    expect(onChange).toHaveBeenLastCalledWith(90)

    selectUnit('sec')
    expect(input.value).toBe('90')

    fireEvent.change(input, { target: { value: '45' } })
    expect(onChange).toHaveBeenLastCalledWith(45)
  })

  it('normalizes rounded values, restores blank or negative drafts, and reconciles external rollbacks on blur', () => {
    const onChange = vi.fn()

    const { rerender } = render(
      <ConfigField onChange={onChange} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={300} />
    )

    const input = screen.getByRole('spinbutton', { name: 'Approval Timeout' }) as HTMLInputElement

    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: '' } })
    expect(onChange).not.toHaveBeenCalled()
    fireEvent.blur(input)
    expect(input.value).toBe('5')

    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: '-10' } })
    expect(onChange).not.toHaveBeenCalled()
    fireEvent.blur(input)
    expect(input.value).toBe('5')

    // External update or save rollback arriving while focused must reconcile on blur.
    fireEvent.focus(input)
    fireEvent.change(input, { target: { value: '2' } })
    expect(onChange).toHaveBeenLastCalledWith(120)
    rerender(<ConfigField onChange={onChange} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={600} />)
    fireEvent.blur(input)
    expect(input.value).toBe('10')

    // Sub-second minutes and fractional seconds normalize on blur to the saved integer seconds.
    cleanup()
    const controlledChange = vi.fn()
    render(<ControlledTimeoutField initialValue={300} onChange={controlledChange} />)
    const controlledInput = screen.getByRole('spinbutton', { name: 'Approval Timeout' }) as HTMLInputElement

    fireEvent.focus(controlledInput)
    fireEvent.change(controlledInput, { target: { value: '0.005' } })
    expect(controlledChange).toHaveBeenLastCalledWith(0)
    fireEvent.blur(controlledInput)
    expect(controlledInput.value).toBe('0')

    selectUnit('sec')
    fireEvent.focus(controlledInput)
    fireEvent.change(controlledInput, { target: { value: '30.7' } })
    expect(controlledChange).toHaveBeenLastCalledWith(31)
    fireEvent.blur(controlledInput)
    expect(controlledInput.value).toBe('31')
  })

  it('ignores non-numeric or blank-string stored values instead of coercing them to 0', () => {
    for (const badValue of ['   ', true, false, -5]) {
      render(
        <ConfigField onChange={vi.fn()} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={badValue} />
      )
      const input = screen.getByRole('spinbutton', { name: 'Approval Timeout' }) as HTMLInputElement
      expect(input.value).toBe('')
      cleanup()
    }
  })

  it('renders localized unit labels across desktop locales', () => {
    render(
      <I18nProvider configClient={null} initialLocale="fr">
        <ConfigField onChange={vi.fn()} schema={{ type: 'number' }} schemaKey="approvals.timeout" value={300} />
      </I18nProvider>
    )

    expect(unitCombobox("Unité du délai d'expiration de l'approbation").textContent).toContain('min')
  })
})
