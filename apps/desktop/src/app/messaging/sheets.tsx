import './messaging.css'

import type * as React from 'react'
import { useState } from 'react'

import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { DisclosureCaret } from '@/components/ui/disclosure-caret'
import { ErrorBanner } from '@/components/ui/error-state'
import { Input } from '@/components/ui/input'
import { SegmentedControl } from '@/components/ui/segmented-control'
import { Sheet, SheetCloseButton, SheetContent, SheetTitle } from '@/components/ui/sheet'
import { Skeleton } from '@/components/ui/skeleton'
import { Switch } from '@/components/ui/switch'
import { Tip } from '@/components/ui/tooltip'
import {
  type MessagingCatalogPlatform,
  type MessagingEnvVarInfo,
  type MessagingPlatformInfo,
  type PairingUser,
  type ProfileScope,
  profileScopeKey,
  type TelegramOnboardingApplyResponse
} from '@/hermes'
import { useI18n } from '@/i18n'
import { openExternalLink } from '@/lib/external-link'
import { handleExternalAnchorAuxClick, handleExternalAnchorClick } from '@/lib/external-open'
import { ExternalLink, Trash2 } from '@/lib/icons'
import { platformLoadFailed } from '@/lib/platform-status'
import { useRootAttribute } from '@/lib/root-attribute'

import { PageCard } from '../redesign/page-section'
import { CREDENTIAL_CONTROL_CLASS } from '../settings/credential-key-ui'
import { credentialPreview } from '../settings/helpers'
import { ListRow } from '../settings/primitives'

import { AllowlistField } from './allowlist-field'
import { type CatalogInstallHandlers, CatalogPlatformDetail } from './catalog-platforms'
import { fieldCopy, introCopy, pairingKey, pairingLabel, platformError } from './platform-copy'
import { MessagingChips } from './portal-list'
import { RelayLinkSetup } from './relay-link'
import { TelegramQrSetup } from './telegram-qr-setup'

export function MessagingField({
  edits,
  field,
  onClear,
  onEdit,
  saving,
  variant = 'classic'
}: {
  edits: Record<string, string>
  field: MessagingEnvVarInfo
  onClear: (key: string) => void
  onEdit: (key: string, value: string) => void
  saving: string | null
  /** The portal drawer stacks the label, help and control inside a card (Figma `2937:10668`). */
  variant?: 'classic' | 'sheet'
}) {
  const { t } = useI18n()
  const m = t.messaging
  const copy = fieldCopy(field, m)
  const fieldId = `messaging-field-${field.key}`
  const options = field.options || []
  const selectedValue = edits[field.key] || field.value || field.default_value || options[0]?.value || ''
  const choiceControl = options.length > 0 ? (
    <SegmentedControl
      onChange={value => onEdit(field.key, value)}
      options={options.map(option => ({ id: option.value, label: option.label }))}
      value={selectedValue}
    />
  ) : null

  const tools = (
    <>
      {field.url && (
        <Tip label={m.openDocs}>
          <Button asChild className="size-9 shrink-0" variant="ghost">
            <a
              href={field.url}
              onAuxClick={event => handleExternalAnchorAuxClick(event, field.url)}
              onClick={event => handleExternalAnchorClick(event, field.url)}
              rel="noreferrer"
              target="_blank"
            >
              <ExternalLink className="size-3.5" />
            </a>
          </Button>
        </Tip>
      )}
      {/* A list clears by removing its last entry and saving; a second trash icon would read as "remove row". */}
      {field.is_set && !field.is_list && (
        <Tip label={m.clearField(field.key)}>
          <Button
            aria-label={m.clearField(field.key)}
            className="size-9 shrink-0"
            disabled={saving === `clear:${field.key}`}
            onClick={() => onClear(field.key)}
            variant="ghost"
          >
            <Trash2 className="size-3.5" />
          </Button>
        </Tip>
      )}
    </>
  )

  if (variant === 'sheet') {
    return (
      <div className="msg-field">
        <div className="msg-field-head">
          <label className="msg-field-label" htmlFor={fieldId}>
            {copy.label}
          </label>
          {field.is_set && <span className="msg-field-saved">{m.saved}</span>}
        </div>
        {copy.help ? <p className="msg-field-help">{copy.help}</p> : null}
        <div className="msg-field-control">
          {choiceControl || (field.is_list ? (
            <AllowlistField
              field={field}
              fieldId={fieldId}
              label={copy.label}
              onEdit={onEdit}
              pending={edits[field.key]}
              tools={tools}
            />
          ) : (
            <div className="msg-field-input-row">
              <Input
                className={CREDENTIAL_CONTROL_CLASS}
                id={fieldId}
                onChange={event => onEdit(field.key, event.target.value)}
                placeholder={
                  field.is_set ? credentialPreview(field.redacted_value) || m.replaceValue : copy.placeholder
                }
                type={field.is_password ? 'password' : 'text'}
                value={edits[field.key] || ''}
              />
              {tools}
            </div>
          ))}
        </div>
      </div>
    )
  }

  return (
    <ListRow
      action={
        choiceControl || (field.is_list ? (
          <AllowlistField
            field={field}
            fieldId={fieldId}
            label={copy.label}
            onEdit={onEdit}
            pending={edits[field.key]}
            tools={tools}
          />
        ) : (
          <div className="flex w-full items-center gap-2 @2xl:w-88">
            <Input
              className={CREDENTIAL_CONTROL_CLASS}
              id={fieldId}
              onChange={event => onEdit(field.key, event.target.value)}
              placeholder={field.is_set ? credentialPreview(field.redacted_value) || m.replaceValue : copy.placeholder}
              type={field.is_password ? 'password' : 'text'}
              value={edits[field.key] || ''}
            />
            {tools}
          </div>
        ))
      }
      description={copy.help}
      title={
        <span className="flex flex-wrap items-center gap-2">
          <label htmlFor={fieldId}>{copy.label}</label>
          {field.is_set && <span className="text-xs font-medium text-primary">{m.saved}</span>}
        </span>
      }
    />
  )
}


export function PlatformHint({ platform }: { platform: MessagingPlatformInfo }) {
  const { t } = useI18n()

  // A served secondary's api_server/webhook live on the shared gateway listener under
  // /p/<profile>/: the state pill says connected, this line says where to point the client.
  if (platform.ingress_url) {
    return (
      <p className="mt-2 text-xs leading-5 text-muted-foreground break-all">
        {t.messaging.sharedListenerUrl}{' '}
        <code className="font-mono text-foreground" data-slot="ingress-url">
          {platform.ingress_url}
        </code>
      </p>
    )
  }

  if (!platform.enabled || platform.state === 'connected' || platformLoadFailed(platform)) {
    return null
  }

  const hint =
    platform.state === 'pending_restart'
      ? t.messaging.hintPendingRestart
      : platform.gateway_running
        ? null
        : t.messaging.hintGatewayStopped

  return hint ? <p className="mt-2 text-xs leading-5 text-muted-foreground">{hint}</p> : null
}


/** The portal list's first paint: the loaded sections' shape on the token surfaces. */
export function MessagingPortalSkeleton({ label }: { label: string }) {
  return (
    <div aria-busy="true" aria-label={label} className="conn-sections msg-sections" role="status">
      {[0, 1].map(section => (
        <section className="portal-section conn-section msg-section" key={section}>
          <div className="portal-section-head">
            <Skeleton className="h-3.5 w-24" />
          </div>
          <PageCard>
            <div className="conn-grid msg-grid">
              {[0, 1, 2, 3].map(row => (
                <div className="conn-app-row msg-app-row conn-skeleton-row" key={row}>
                  <span className="conn-skeleton-tile" />
                  <span className="conn-skeleton-lines">
                    <span className="conn-skeleton-line" />
                    <span className="conn-skeleton-line is-short" />
                  </span>
                  <span className="conn-skeleton-cta" />
                </div>
              ))}
            </div>
          </PageCard>
        </section>
      ))}
    </div>
  )
}

interface PlatformSheetProps {
  approved: PairingUser[]
  approving: null | string
  edits: Record<string, string>
  hasEdits: boolean
  onApprove: (user: PairingUser) => void
  onClear: (key: string) => void
  onClose: () => void
  onEdit: (key: string, value: string) => void
  onExitComplete: () => void
  onRevoke: (user: PairingUser) => void
  onSave: () => void
  onTelegramApplied: (result: TelegramOnboardingApplyResponse) => void
  onToggle: (enabled: boolean) => void
  open: boolean
  pending: PairingUser[]
  platform: MessagingPlatformInfo
  /** The page's restart banner, repeated inside the drawer so it is not hidden behind the scrim. */
  restartNotice?: React.ReactNode
  revokeDialog: React.ReactNode
  saving: null | string
  scopeProfile: ProfileScope | undefined
}

/** One platform's 640px drawer (Figma `2937:10668`): header, the Turn on row, sentence-case setup
 *  sections, then the save footer. Every platform flow inside is the page's own. */
export function PlatformSheet({
  approved,
  approving,
  edits,
  hasEdits,
  onApprove,
  onClear,
  onClose,
  onEdit,
  onExitComplete,
  onRevoke,
  onSave,
  onTelegramApplied,
  onToggle,
  open,
  pending,
  platform,
  restartNotice,
  revokeDialog,
  saving,
  scopeProfile
}: PlatformSheetProps) {
  const { t } = useI18n()
  const m = t.messaging
  const errorText = platformError(platform, m)
  const [showAdvanced, setShowAdvanced] = useState(false)
  const [telegramReady, setTelegramReady] = useState(false)
  const [telegramFooter, setTelegramFooter] = useState<HTMLElement | null>(null)
  useRootAttribute('data-messaging-sheet', true)
  const viaRelay = Boolean(platform.relay_exclusive)
  const isSavingEnv = saving === `env:${platform.id}`
  const enabling = saving === `enabled:${platform.id}`

  return (
    <Sheet
      onOpenChange={next => {
        if (!next) {
          onClose()
        }
      }}
      open={open}
    >
      <SheetContent
        aria-describedby={undefined}
        aria-label={platform.name}
        className="conn-sheet msg-sheet gap-0 p-0 outline-none sm:max-w-none"
        data-page-surface=""
        data-slot="platform-sheet"
        onExitComplete={onExitComplete}
        showCloseButton={false}
        side="right"
      >
        <div className="msg-sheet-scroll" data-sheet-scroll="">
          <header className="msg-sheet-head">
            <div className="msg-sheet-titlerow">
              <div className="msg-sheet-titlegroup">
                <SheetTitle asChild>
                  <h2 className="msg-sheet-title">{platform.name}</h2>
                </SheetTitle>
                <MessagingChips pending={pending.length} platform={platform} />
              </div>
              <SheetCloseButton
                aria-label={t.common.close}
                asDialogClose
                className="conn-sheet-close msg-sheet-close"
                srLabel={t.common.close}
              />
            </div>
            <p className="msg-sheet-desc">{platform.description}</p>
            <PlatformHint platform={platform} />
            {errorText ? <ErrorBanner className="msg-sheet-error">{errorText}</ErrorBanner> : null}
          </header>

          <div className="msg-sheet-body">
            {restartNotice ? <div className="msg-notices">{restartNotice}</div> : null}

            {viaRelay ? (
              <p className="msg-sheet-help">{m.relayLink.managed}</p>
            ) : (
              <div className="msg-sheet-card msg-toggle-card">
                <label className="msg-toggle-label" htmlFor={`msg-enable-${platform.id}`}>
                  {m.turnOn(platform.name)}
                </label>
                <Switch
                  aria-label={platform.enabled ? m.disableAria(platform.name) : m.enableAria(platform.name)}
                  checked={platform.enabled}
                  disabled={platform.disabled_by_relay || enabling}
                  id={`msg-enable-${platform.id}`}
                  onCheckedChange={onToggle}
                  size="xs"
                />
              </div>
            )}

            {platform.disabled_by_relay && !viaRelay ? (
              <p className="msg-sheet-help">{m.relayLink.managedNote(platform.name)}</p>
            ) : null}

            {platform.relay_fronted ? (
              <section className="msg-sheet-section">
                <h3 className="msg-sheet-section-title">{m.relayLink.title}</h3>
                <RelayLinkSetup key={profileScopeKey(scopeProfile)} platform={platform} scopeProfile={scopeProfile} />
              </section>
            ) : null}

            {pending.length > 0 ? (
              <section className="msg-sheet-section">
                <h3 className="msg-sheet-section-title">{m.pendingRequests(pending.length)}</h3>
                <div className="msg-sheet-card msg-users">
                  {pending.map(user => {
                    const busy = approving === pairingKey(user)
                    const waited = typeof user.age_minutes === 'number' ? m.waitingSince(user.age_minutes) : null

                    return (
                      <div className="msg-user-row" key={pairingKey(user)}>
                        <div className="msg-user-text">
                          <p className="msg-user-name">{pairingLabel(user)}</p>
                          {(user.user_name ? user.user_id : waited) ? (
                            <p className="msg-user-desc">
                              {[user.user_name ? user.user_id : null, waited].filter(Boolean).join(' · ')}
                            </p>
                          ) : null}
                        </div>
                        <button
                          className="msg-row-btn"
                          disabled={busy || !user.request_id}
                          onClick={() => onApprove(user)}
                          type="button"
                        >
                          {busy ? m.approving : m.approve}
                        </button>
                      </div>
                    )
                  })}
                </div>
              </section>
            ) : null}

            {approved.length > 0 ? (
              <section className="msg-sheet-section">
                <h3 className="msg-sheet-section-title">{m.approvedUsers(approved.length)}</h3>
                <div className="msg-sheet-card msg-users">
                  {approved.map(user => (
                    <div className="msg-user-row" key={pairingKey(user)}>
                      <div className="msg-user-text">
                        <p className="msg-user-name">{pairingLabel(user)}</p>
                        {user.user_name ? <p className="msg-user-desc">{user.user_id}</p> : null}
                      </div>
                      <button
                        aria-label={m.revokeAria(pairingLabel(user))}
                        className="msg-row-btn"
                        onClick={() => onRevoke(user)}
                        type="button"
                      >
                        {m.revoke}
                      </button>
                    </div>
                  ))}
                </div>
              </section>
            ) : null}

            {!viaRelay ? (
              <SheetSetupSections
                edits={edits}
                footerSlot={telegramFooter}
                onClear={onClear}
                onEdit={onEdit}
                onReadyChange={setTelegramReady}
                onTelegramApplied={onTelegramApplied}
                platform={platform}
                saving={saving}
                scopeProfile={scopeProfile}
                showAdvanced={showAdvanced}
                toggleAdvanced={() => setShowAdvanced(value => !value)}
              />
            ) : null}

            {!viaRelay && telegramReady ? (
              <footer className="msg-sheet-footer" ref={setTelegramFooter} />
            ) : null}

            {!viaRelay && !telegramReady ? (
              <footer className="msg-sheet-footer">
                <span className="msg-sheet-status">{hasEdits ? m.unsavedChanges : m.noChanges}</span>
                <button
                  className="msg-sheet-save"
                  disabled={!hasEdits || isSavingEnv}
                  onClick={onSave}
                  type="button"
                >
                  {isSavingEnv ? m.saving : m.saveChanges}
                </button>
              </footer>
            ) : null}
          </div>
        </div>
        {revokeDialog}
      </SheetContent>
    </Sheet>
  )
}

/** The drawer's sentence-case setup blocks: Quick setup (Telegram), credentials, then the
 *  Required / Recommended / Advanced field cards. */
function SheetSetupSections({
  edits,
  footerSlot,
  onClear,
  onEdit,
  onReadyChange,
  onTelegramApplied,
  platform,
  saving,
  scopeProfile,
  showAdvanced,
  toggleAdvanced
}: {
  edits: Record<string, string>
  /** The sheet's footer element Telegram's ready-state actions render into. */
  footerSlot: HTMLElement | null
  onClear: (key: string) => void
  onEdit: (key: string, value: string) => void
  onReadyChange: (ready: boolean) => void
  onTelegramApplied: (result: TelegramOnboardingApplyResponse) => void
  platform: MessagingPlatformInfo
  saving: null | string
  scopeProfile: ProfileScope | undefined
  showAdvanced: boolean
  toggleAdvanced: () => void
}) {
  const { t } = useI18n()
  const m = t.messaging

  const effectiveValues = Object.fromEntries(
    platform.env_vars.map(field => [field.key, edits[field.key] || field.value || field.default_value || ''])
  )
  const visibleFields = platform.env_vars.filter(field =>
    !field.visible_when || field.visible_when.values.includes(effectiveValues[field.visible_when.key] || '')
  )
  const choiceFields = visibleFields.filter(field => (field.options?.length ?? 0) > 0)
  const requiredFields = visibleFields.filter(field => field.required && !field.options?.length)
  const optionalFields = visibleFields.filter(field => !field.required && !field.options?.length && !fieldCopy(field, m).advanced)
  const advancedFields = visibleFields.filter(field => !field.required && !field.options?.length && fieldCopy(field, m).advanced)
  const hiddenCount = advancedFields.length

  return (
    <>
      {choiceFields.map(field => (
        <MessagingField
          edits={edits}
          field={field}
          key={field.key}
          onClear={onClear}
          onEdit={onEdit}
          saving={saving}
          variant="sheet"
        />
      ))}
      {platform.id === 'telegram' ? (
        <section className="msg-sheet-section" data-sheet-section="quick-setup">
          <h3 className="msg-sheet-section-title msg-quick-setup-head">
            {m.telegramQr.quickSetup}
            <Badge variant="success">{m.telegramQr.recommended}</Badge>
          </h3>
          <div className="msg-sheet-card">
            <TelegramQrSetup
              actionsSlot={footerSlot}
              onApplied={onTelegramApplied}
              onReadyChange={onReadyChange}
              platform={platform}
              scopeProfile={scopeProfile}
              variant="sheet"
            />
          </div>
        </section>
      ) : null}

      <section className="msg-sheet-section">
        <h3 className="msg-sheet-section-title">{m.getCredentials}</h3>
        <p className="msg-sheet-help">{introCopy(platform, m)}</p>
        {platform.docs_url ? (
          <button
            className="msg-quiet-link"
            onClick={() => openExternalLink(platform.docs_url)}
            type="button"
          >
            {m.openSetupGuide}
            <ExternalLink className="size-3.5" />
          </button>
        ) : null}
      </section>

      <section className="msg-sheet-section">
        <h3 className="msg-sheet-section-title">{m.required}</h3>
        {requiredFields.length > 0 ? (
          <div className="msg-sheet-card msg-fields-card">
            {requiredFields.map(field => (
              <MessagingField
                edits={edits}
                field={field}
                key={field.key}
                onClear={onClear}
                onEdit={onEdit}
                saving={saving}
                variant="sheet"
              />
            ))}
          </div>
        ) : (
          <p className="msg-sheet-help">{m.noTokenNeeded}</p>
        )}
      </section>

      {optionalFields.length > 0 ? (
        <section className="msg-sheet-section">
          <h3 className="msg-sheet-section-title">{m.recommended}</h3>
          <div className="msg-sheet-card msg-fields-card">
            {optionalFields.map(field => (
              <MessagingField
                edits={edits}
                field={field}
                key={field.key}
                onClear={onClear}
                onEdit={onEdit}
                saving={saving}
                variant="sheet"
              />
            ))}
          </div>
        </section>
      ) : null}

      {hiddenCount > 0 ? (
        <section className="msg-sheet-section">
          <button
            aria-expanded={showAdvanced}
            className="msg-advanced-toggle"
            onClick={toggleAdvanced}
            type="button"
          >
            <span className="msg-sheet-section-title">{m.advanced(hiddenCount)}</span>
            <DisclosureCaret open={showAdvanced} size="0.875rem" />
          </button>
          {showAdvanced ? (
            <div className="msg-sheet-card msg-fields-card">
              {advancedFields.map(field => (
                <MessagingField
                  edits={edits}
                  field={field}
                  key={field.key}
                  onClear={onClear}
                  onEdit={onEdit}
                  saving={saving}
                  variant="sheet"
                />
              ))}
            </div>
          ) : null}
        </section>
      ) : null}
    </>
  )
}

/** A catalog platform's drawer: what it is, then Cancel + Install and the lazy-install refusal. */
export function CatalogSheet({
  catalogInstall,
  onClose,
  onExitComplete,
  open,
  row,
  scopeProfile
}: {
  catalogInstall: CatalogInstallHandlers
  onClose: () => void
  onExitComplete: () => void
  open: boolean
  row: MessagingCatalogPlatform
  scopeProfile: ProfileScope | undefined
}) {
  useRootAttribute('data-messaging-sheet', true)

  return (
    <Sheet
      onOpenChange={next => {
        if (!next) {
          onClose()
        }
      }}
      open={open}
    >
      <SheetContent
        aria-describedby={undefined}
        aria-label={row.title}
        className="conn-sheet msg-sheet gap-0 p-0 outline-none sm:max-w-none"
        data-page-surface=""
        data-slot="catalog-sheet"
        onExitComplete={onExitComplete}
        showCloseButton={false}
        side="right"
      >
        <div className="msg-sheet-scroll" data-sheet-scroll="">
          <CatalogPlatformDetail {...catalogInstall} onCancel={onClose} row={row} scopeProfile={scopeProfile} variant="sheet" />
        </div>
      </SheetContent>
    </Sheet>
  )
}

