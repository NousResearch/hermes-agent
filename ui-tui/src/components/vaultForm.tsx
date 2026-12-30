// TUI form for storing a login in the vault. Multi-field, every secret
// masked, and the payload goes straight to the `vault.add` RPC — the value
// never lands in the transcript, the model, or a log line.
import { Box, Text, useInput } from '@hermes/ink'
import { useRef, useState } from 'react'

import { useGateway } from '../app/gatewayContext.js'
import { patchOverlayState } from '../app/overlayStore.js'
import { useT } from '../i18n/useT.js'
import type { Theme } from '../theme.js'

import { TextInput } from './textInput.js'

const IDENTIFIER_TYPES = ['email', 'phone', 'username'] as const
type IdentifierType = (typeof IDENTIFIER_TYPES)[number]

export interface VaultFormValues {
  label: string
  origin: string
  identifierType: IdentifierType
  identifier: string
  password: string
  otp: string
}

export type VaultFormErrors = Partial<Record<'label' | 'origin' | 'identifier' | 'password', true>>

const EMPTY_VALUES: VaultFormValues = {
  label: '',
  origin: '',
  identifierType: 'email',
  identifier: '',
  password: '',
  otp: ''
}

const FIELD_COUNT = 6

export function isValidOrigin(value: string): boolean {
  try {
    const url = new URL(value.trim())

    return (url.protocol === 'https:' || url.protocol === 'http:') && Boolean(url.hostname)
  } catch {
    return false
  }
}

export function validateLoginForm(values: VaultFormValues): VaultFormErrors {
  const errors: VaultFormErrors = {}

  if (!values.label.trim()) {
    errors.label = true
  }
  if (!isValidOrigin(values.origin)) {
    errors.origin = true
  }
  if (!values.identifier.trim()) {
    errors.identifier = true
  }
  if (!values.password) {
    errors.password = true
  }

  return errors
}

export function buildLoginSecret(values: VaultFormValues): Record<string, string> {
  return {
    identifier_type: values.identifierType,
    identifier: values.identifier.trim(),
    password: values.password,
    ...(values.otp.trim() ? { otp_secret: values.otp.trim() } : {})
  }
}

interface Props {
  cols: number
  t: Theme
}

export function VaultForm({ cols, t }: Props) {
  const tv = useT().vaultForm
  const { gw } = useGateway()
  const [values, setValues] = useState<VaultFormValues>(EMPTY_VALUES)
  const [focus, setFocus] = useState(0)
  const [errors, setErrors] = useState<VaultFormErrors>({})
  const [error, setError] = useState<string | null>(null)
  const [status, setStatus] = useState<null | { ok: true; id: string } | { ok: false; message: string }>(null)
  const busy = useRef(false)

  const patch = (next: Partial<VaultFormValues>) => setValues(current => ({ ...current, ...next }))

  const close = () => {
    patchOverlayState({ vaultForm: false })
  }

  const submit = async () => {
    if (busy.current) {
      return
    }

    const found = validateLoginForm(values)
    setErrors(found)

    if (Object.keys(found).length > 0) {
      setError(tv.errorFix)

      return
    }

    busy.current = true
    setError(null)

    try {
      const result = (await gw.request('vault.add', {
        kind: 'login',
        label: values.label.trim(),
        origin: values.origin.trim(),
        secret: buildLoginSecret(values)
      })) as { id: string }
      setStatus({ ok: true, id: result.id })
    } catch (err) {
      setStatus({ ok: false, message: err instanceof Error ? err.message : tv.errorGeneric })
    } finally {
      busy.current = false
    }
  }

  const move = (delta: number) => setFocus(current => (current + delta + FIELD_COUNT) % FIELD_COUNT)

  useInput((ch, key) => {
    if (status) {
      if (key.return || ch) {
        close()
      }

      return
    }

    if (key.escape) {
      close()

      return
    }

    if (key.tab && !key.shift) {
      move(1)

      return
    }

    if (key.shift && key.tab) {
      move(-1)

      return
    }

    // The identifier-type row is a selector, not a text field: ←/→ (or ↵/space) cycles it.
    if (focus === 2) {
      if (key.leftArrow) {
        const index = IDENTIFIER_TYPES.indexOf(values.identifierType)
        const next = IDENTIFIER_TYPES[(index - 1 + IDENTIFIER_TYPES.length) % IDENTIFIER_TYPES.length]

        patch({ identifierType: next })

        return
      }

      if (key.rightArrow || key.return || ch === ' ') {
        const index = IDENTIFIER_TYPES.indexOf(values.identifierType)
        const next = IDENTIFIER_TYPES[(index + 1) % IDENTIFIER_TYPES.length]

        patch({ identifierType: next })

        return
      }
    }
  })

  const textInput = (
    index: number,
    options: {
      mask?: string
      placeholder?: string
      value: string
      onChange: (value: string) => void
      onSubmit: () => void
    }
  ) => (
    <TextInput
      columns={Math.max(20, cols - 6)}
      focus={index === focus}
      mask={options.mask}
      onChange={options.onChange}
      onSubmit={options.onSubmit}
      placeholder={options.placeholder}
      value={options.value}
    />
  )

  const fieldError = (key: keyof VaultFormErrors) =>
    errors[key] ? <Text color={t.color.error}> {tv.errorFix}</Text> : null

  return (
    <Box flexDirection="column">
      <Text bold color={t.color.warn}>
        🔐 {tv.title}
      </Text>
      <Text color={t.color.muted}> {tv.subtitle}</Text>

      <Box flexDirection="column" marginTop={1}>
        <Box flexDirection="column">
          <Text color={focus === 0 ? t.color.label : t.color.muted}>
            {focus === 0 ? '› ' : '  '}
            {tv.label}
          </Text>
          {textInput(0, {
            value: values.label,
            placeholder: tv.labelPlaceholder,
            onChange: value => patch({ label: value }),
            onSubmit: () => move(1)
          })}
          {errors.label ? fieldError('label') : null}
        </Box>

        <Box flexDirection="column">
          <Text color={focus === 1 ? t.color.label : t.color.muted}>
            {focus === 1 ? '› ' : '  '}
            {tv.origin}
          </Text>
          {textInput(1, {
            value: values.origin,
            placeholder: tv.originPlaceholder,
            onChange: value => patch({ origin: value }),
            onSubmit: () => move(1)
          })}
          {errors.origin ? <Text color={t.color.error}> {tv.errorOriginInvalid}</Text> : null}
        </Box>

        <Box flexDirection="column">
          <Text color={focus === 2 ? t.color.label : t.color.muted}>
            {focus === 2 ? '› ' : '  '}
            {tv.identifierType}
          </Text>
          <Text color={t.color.text}>
            {' '}
            ◀ {values.identifierType} ▶ ({tv.identifierTypesHint})
          </Text>
        </Box>

        <Box flexDirection="column">
          <Text color={focus === 3 ? t.color.label : t.color.muted}>
            {focus === 3 ? '› ' : '  '}
            {tv.identifier}
          </Text>
          {textInput(3, {
            value: values.identifier,
            placeholder: tv.identifierPlaceholder,
            onChange: value => patch({ identifier: value }),
            onSubmit: () => move(1)
          })}
          {errors.identifier ? <Text color={t.color.error}> {tv.errorIdentifierRequired}</Text> : null}
        </Box>

        <Box flexDirection="column">
          <Text color={focus === 4 ? t.color.label : t.color.muted}>
            {focus === 4 ? '› ' : '  '}
            {tv.password}
          </Text>
          {textInput(4, {
            value: values.password,
            mask: '*',
            placeholder: tv.passwordPlaceholder,
            onChange: value => patch({ password: value }),
            onSubmit: () => void submit()
          })}
          {errors.password ? <Text color={t.color.error}> {tv.errorPasswordRequired}</Text> : null}
        </Box>

        <Box flexDirection="column">
          <Text color={focus === 5 ? t.color.label : t.color.muted}>
            {focus === 5 ? '› ' : '  '}
            {tv.otp}
          </Text>
          {textInput(5, {
            value: values.otp,
            mask: '*',
            placeholder: tv.otpPlaceholder,
            onChange: value => patch({ otp: value }),
            onSubmit: () => void submit()
          })}
          <Text color={t.color.muted}> {tv.otpHint}</Text>
        </Box>
      </Box>

      <Box flexDirection="column" marginTop={1}>
        {error ? <Text color={t.color.error}>{error}</Text> : null}
        <Text color={t.color.muted}>{tv.hint}</Text>
        {status?.ok ? <Text color={t.color.ok}>{tv.saved(status.id)}</Text> : null}
        {status && !status.ok ? <Text color={t.color.error}>{status.message}</Text> : null}
      </Box>
    </Box>
  )
}
