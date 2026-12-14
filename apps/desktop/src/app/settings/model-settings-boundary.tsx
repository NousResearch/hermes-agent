import { type ReactNode } from 'react'

import { SettingsErrorFallback } from '@/app/settings/settings-error-fallback'
import { ErrorBoundary } from '@/components/error-boundary'

/** The model-settings section, wrapped in a boundary of its own.
 *
 *  A crash in the settings page used to reach the root boundary, whose
 *  fallback replaces the whole window — including the sidebar the user
 *  needs to leave the page. This boundary keeps the blast radius to the
 *  section that broke: the rest of the interface survives, and the
 *  fallback is a quiet notice in the section's own space.
 */
export function ModelSettingsBoundary({ children }: { children: ReactNode }) {
  return (
    <ErrorBoundary
      fallback={({ error, reset, componentStack }) => (
        <SettingsErrorFallback componentStack={componentStack} error={error} reset={reset} />
      )}
      label="settings:model"
    >
      {children}
    </ErrorBoundary>
  )
}
