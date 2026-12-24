// TUI strings for the multi-field vault form. Top-level namespace: `vaultForm`.
export const vaultFormEn = {
  vaultForm: {
    title: 'New vault login',
    subtitle: 'stored encrypted on this machine · the agent never sees the password',
    label: 'Label',
    labelPlaceholder: 'e.g. GitHub work',
    origin: 'Site origin',
    originPlaceholder: 'https://github.com',
    identifierType: 'Identifier type',
    identifierTypesHint: '←/→ to change',
    identifier: 'Identifier',
    identifierPlaceholder: 'you@example.com',
    password: 'Password',
    passwordPlaceholder: 'hidden',
    otp: 'Authenticator key (optional)',
    otpPlaceholder: 'otpauth:// link or base32 seed',
    otpHint: 'stored encrypted; leave empty to skip',
    hint: 'Tab/Shift+Tab move · Enter next · Esc cancel',
    errorFix: 'Fix the highlighted fields.',
    errorGeneric: 'Could not save. Nothing was written.',
    errorOriginInvalid: 'Enter a valid http(s) origin, e.g. https://example.com',
    errorIdentifierRequired: 'Identifier is required.',
    errorPasswordRequired: 'Password is required.',
    saved: (id: string) => `Saved login · ${id}`,
    usage:
      'Usage: /vault add — stores a login (label, origin, identifier, password, optional authenticator key) in the vault.'
  }
}
