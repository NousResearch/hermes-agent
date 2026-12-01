import { useStore } from '@nanostores/react'
import { useQuery } from '@tanstack/react-query'
import { createContext, type Dispatch, type ReactNode, type SetStateAction, useContext, useState } from 'react'
import { useLocation, useNavigate } from 'react-router'

import { CodeEditor } from '@/components/chat/code-editor'
import { PageLoader } from '@/components/page-loader'
import { AgentOrb } from '@/components/ui/agent-orb'
import { AgentOrbPicker } from '@/components/ui/agent-orb-picker'
import { Button } from '@/components/ui/button'
import { CopyButton } from '@/components/ui/copy-button'
import { ErrorState } from '@/components/ui/error-state'
import { PathText } from '@/components/ui/path-text'
import { Switch } from '@/components/ui/switch'
import { getProfileSoul, updateProfileSoul } from '@/hermes'
import { useI18n } from '@/i18n'
import { PORTAL_AGENT_MASKS, portalAgentSwatch } from '@/lib/portal-profile-color'
import { PROFILE_SWATCHES, resolveProfileColor } from '@/lib/profile-color'
import {
  $portalAgentAvatars,
  resolvePortalAgentAvatar,
  setPortalAgentAvatar
} from '@/store/portal-agent-avatar'
import { $profileColors, normalizeProfileKey, setProfileColor } from '@/store/profile'
import { usePortalShell } from '@/store/shell-variant'

import { ListRow, ToggleRow } from '../settings/primitives'
import { settingsScopeLabel } from '../settings/profile-scope'

import { agentProfilesQuery, useAgentDialogs } from './agent-dialogs'
import { type AgentRouteOwner, agentSettingsKey, type AgentSettingsOwner } from './data'
import { useDefaultAgent } from './default-agent'
import { useOverviewActionsCopy } from './overview-actions-copy'
import { useAgentSettingsEditorCopy } from './settings-copy'
import { agentSettingsSearch } from './settings-routes'

interface AgentInstructionsDraft {
  text: string | null
  revision: number
  saving: boolean
  error: string
}

export const EMPTY_AGENT_INSTRUCTIONS_DRAFT: AgentInstructionsDraft = {
  text: null,
  revision: 0,
  saving: false,
  error: ''
}

export const AgentInstructionsDraftContext = createContext<
  [AgentInstructionsDraft, Dispatch<SetStateAction<AgentInstructionsDraft>>] | null
>(null)

export function AgentGeneralSettings({
  owner,
  onProfileRenamed
}: {
  owner: AgentRouteOwner
  onProfileRenamed: (name: string) => Promise<void>
}) {
  const { t } = useI18n()
  const c = useAgentSettingsEditorCopy()
  const g = c.generalPage
  const actions = useOverviewActionsCopy()
  const navigate = useNavigate()
  const location = useLocation()

  const openKeys = () =>
    navigate({ pathname: location.pathname, search: agentSettingsSearch(location.search, 'providers') })

  const { open, dialogs } = useAgentDialogs({ onRenamed: onProfileRenamed })
  const redesign = usePortalShell()
  const profiles = useQuery(agentProfilesQuery(owner))
  const profile = profiles.data?.profiles.find(item => item.name === owner.profile)
  const defaultAgent = useDefaultAgent(owner, profile)

  if (profiles.isPending) {
    return <PageLoader />
  }

  if (profiles.isError) {
    return (
      <ErrorState description={profiles.error.message} title={t.profiles.failedLoad}>
        <Button onClick={() => void profiles.refetch()} variant="secondary">
          {t.common.retry}
        </Button>
      </ErrorState>
    )
  }

  if (!profile) {
    return <p role="status">{t.errors.genericFailure}</p>
  }

  return (
    <>
      <AgentSettingsGroup title={g.identity}>
        <ListRow
          action={
            redesign ? (
              // 1036:7189 draws the name in a 220px field; editing it is the rename flow (it can
              // move the agent's folder), so the field opens that dialog with the name selected.
              <button
                aria-label={`${t.profiles.rename}: ${settingsScopeLabel(profile)}`}
                className="agent-settings-name-field"
                onClick={() => open({ kind: 'rename', owner, profile })}
                type="button"
              >
                {settingsScopeLabel(profile)}
              </button>
            ) : (
              <>
                <span className="agent-settings-value">{settingsScopeLabel(profile)}</span>
                <Button onClick={() => open({ kind: 'rename', owner, profile })} variant="secondary">
                  {t.profiles.rename}
                </Button>
              </>
            )
          }
          description={g.nameDescription}
          title={t.profiles.nameLabel}
        />
        <ListRow
          action={
            redesign ? (
              <PortalColorSwatches label={g.colorSwatch} profile={owner.profile} />
            ) : (
              <AgentColorSwatches label={g.colorSwatch} profile={owner.profile} />
            )
          }
          description={g.colorDescription}
          title={g.color}
        />
        {redesign ? <PortalAvatarRow label={g.colorSwatch} profile={owner.profile} /> : null}
      </AgentSettingsGroup>
      {profile.path && (
        <AgentSettingsGroup title={g.profile}>
          <ListRow
            action={
              redesign ? (
                // 895:9683: the home-relative path on one line beside its Copy action.
                <span className="agent-settings-path">
                  <PathText className="agent-settings-value" path={profile.path} />
                  <CopyButton buttonVariant="secondary" label={t.fileMenu.copyPath} text={profile.path} />
                </span>
              ) : (
                <CopyButton buttonVariant="secondary" label={actions.copyPath} text={profile.path} />
              )
            }
            description={g.folderDescription}
            hint={redesign ? undefined : profile.path}
            title={g.folder}
          />
          <ListRow
            action={
              <Button onClick={openKeys} variant="secondary">
                {g.editKeys}
              </Button>
            }
            description={g.envKeysDescription}
            title={g.envKeys}
          />
          {redesign && defaultAgent.isDefault ? (
            // Set-only: the default agent's switch is on and stays on; another agent takes it over.
            <ListRow
              action={
                <Switch aria-disabled aria-label={g.defaultAgent} checked className="agent-settings-locked-switch" />
              }
              description={g.isDefaultAgentDescription}
              title={g.defaultAgent}
            />
          ) : (
            <ToggleRow
              checked={defaultAgent.isDefault}
              description={defaultAgent.canSetDefault ? g.defaultAgentDescription : actions.defaultUnavailable}
              disabled={defaultAgent.isDefault || !defaultAgent.canSetDefault || defaultAgent.saving}
              label={g.defaultAgent}
              onChange={on => on && void defaultAgent.makeDefault()}
            />
          )}
        </AgentSettingsGroup>
      )}
      <AgentSettingsGroup title={g.manage}>
        <ListRow
          action={
            <Button onClick={() => open({ kind: 'duplicate', owner })} variant="secondary">
              {c.duplicate}
            </Button>
          }
          description={g.duplicateDescription}
          title={c.duplicate}
        />
        {!profile.is_default && owner.profile !== 'default' && (
          <ListRow
            action={
              <Button onClick={() => open({ kind: 'delete', owner, profile })} variant="destructiveOutline">
                {g.deleteTitle}
              </Button>
            }
            description={g.deleteDescription}
            title={g.deleteTitle}
          />
        )}
      </AgentSettingsGroup>
      {dialogs}
    </>
  )
}

export function AgentInstructionsSettings({ owner }: { owner: AgentSettingsOwner }) {
  const { locale, t } = useI18n()
  const c = useAgentSettingsEditorCopy()
  const redesign = usePortalShell()
  const retainedDraft = useContext(AgentInstructionsDraftContext)
  const localDraft = useState(EMPTY_AGENT_INSTRUCTIONS_DRAFT)
  const [draft, setDraft] = retainedDraft ?? localDraft

  const soul = useQuery({
    queryKey: [...agentSettingsKey(owner), 'soul'],
    queryFn: () => getProfileSoul(owner.profile, owner)
  })

  async function save() {
    if (draft.saving || draft.text === null) {
      return
    }

    const submittedRevision = draft.revision
    setDraft(current => ({ ...current, saving: true, error: '' }))

    try {
      await updateProfileSoul(owner.profile, draft.text, owner)
      await soul.refetch()
      setDraft(current => (current.revision === submittedRevision ? { ...current, text: null } : current))
    } catch (err) {
      setDraft(current => ({ ...current, error: err instanceof Error ? err.message : t.profiles.failedSaveSoul }))
    } finally {
      setDraft(current => ({ ...current, saving: false }))
    }
  }

  if (soul.isPending) {
    return <PageLoader />
  }

  if (soul.isError) {
    return (
      <ErrorState description={soul.error.message} title={t.profiles.failedLoadSoul}>
        <Button onClick={() => void soul.refetch()} variant="secondary">
          {t.common.retry}
        </Button>
      </ErrorState>
    )
  }

  return (
    <>
      {soul.data.exists === false && <p>{t.profiles.soulMissing}</p>}
      <section className="agent-settings-instructions-section">
        {redesign && (
          <header>
            <h3>SOUL.md</h3>
            <p>{c.soulDescription}</p>
          </header>
        )}
        <div className="agent-settings-instructions">
          <CodeEditor
            className="rounded-none border-0"
            disabled={draft.saving}
            filePath="SOUL.md"
            framed
            initialValue={draft.text ?? soul.data.content}
            onChange={text => setDraft(current => ({ ...current, text, revision: current.revision + 1 }))}
            onSave={() => void save()}
          />
          <div className="agent-settings-instructions-footer">
            {redesign && (
              <span className="agent-settings-instructions-meta">
                SOUL.md · {c.characters}: {(draft.text ?? soul.data.content).length.toLocaleString(locale)}
              </span>
            )}
            <Button
              aria-label={t.profiles.saveSoul}
              className="h-9"
              disabled={draft.saving || draft.text === null}
              loading={draft.saving}
              onClick={() => void save()}
            >
              {redesign ? t.common.save : t.profiles.saveSoul}
            </Button>
          </div>
        </div>
      </section>
      {draft.error && <p role="alert">{draft.error}</p>}
    </>
  )
}

interface AgentSettingsGroupProps {
  title: string
  children: ReactNode
}

/** A titled card of settings rows (895:9666): 15 Medium heading, 12px to an r4 card. */
function AgentSettingsGroup({ title, children }: AgentSettingsGroupProps) {
  return (
    <section className="agent-settings-group">
      <h3>{title}</h3>
      <div className="agent-settings-card">{children}</div>
    </section>
  )
}

// Six of the rail's twelve evenly spaced hues: enough to tell agents apart in one row (895:9675).
const AGENT_SWATCHES = PROFILE_SWATCHES.filter((_, index) => index % 2 === 0)

interface AgentColorSwatchesProps {
  profile: string
  label: string
}

/** Figma's eight cyanotype theme color masks (17032:1351) with HADESK-233 light-mode contrast. */
function PortalColorSwatches({ profile, label }: AgentColorSwatchesProps) {
  const colors = useStore($profileColors)
  const key = normalizeProfileKey(profile)
  const current = portalAgentSwatch(colors[key] ?? resolveProfileColor(profile, colors)).id

  return (
    <div aria-label={label} className="agent-color-swatches" data-variant="portal" role="group">
      {PORTAL_AGENT_MASKS.map(mask => (
        <button
          aria-label={`${label}: ${mask.label}`}
          aria-pressed={mask.id === current}
          key={mask.id}
          onClick={() => setProfileColor(profile, mask.hue)}
          style={{ color: mask.token }}
          title={mask.label}
          type="button"
        />
      ))}
    </div>
  )
}

/** Redesign artwork orb selector inside Agent Settings → General → Identity (HADESK-232). */
function PortalAvatarRow({ profile, label }: AgentColorSwatchesProps) {
  const storedAvatars = useStore($portalAgentAvatars)
  const colors = useStore($profileColors)
  const [pickerOpen, setPickerOpen] = useState(false)
  const resolved = resolvePortalAgentAvatar(profile, storedAvatars, colors)

  return (
    <div className="agent-avatar-setting">
      <ListRow
        action={
          <div className="agent-avatar-setting-actions">
            <AgentOrb profile={profile} size={36} />
            <Button
              aria-expanded={pickerOpen}
              onClick={() => setPickerOpen(open => !open)}
              size="sm"
              type="button"
              variant="secondary"
            >
              {pickerOpen ? 'Done' : 'Choose artwork'}
            </Button>
          </div>
        }
        description="Pick one of 256 cyanotype artworks and mask mode for this agent."
        title="Artwork"
      />
      {pickerOpen ? (
        <div className="agent-avatar-picker-panel">
          <AgentOrbPicker
            color={resolved.mask.hue}
            colorLabel={label}
            index={resolved.index}
            inverted={resolved.inverted}
            onColor={hue => setProfileColor(profile, hue)}
            onIndex={index => setPortalAgentAvatar(profile, { image: null, index })}
            onInverted={inverted => setPortalAgentAvatar(profile, { image: null, inverted })}
            profile={profile}
          />
        </div>
      ) : null}
    </div>
  )
}

/** The same per-agent color the rail and agent list read; a local, cosmetic preference. */
function AgentColorSwatches({ profile, label }: AgentColorSwatchesProps) {
  const colors = useStore($profileColors)
  const current = resolveProfileColor(profile, colors)

  return (
    <div aria-label={label} className="agent-color-swatches" role="group">
      {AGENT_SWATCHES.map((swatch, index) => (
        <button
          aria-label={`${label} ${index + 1}`}
          aria-pressed={swatch === current}
          key={swatch}
          onClick={() => setProfileColor(profile, swatch)}
          style={{ backgroundColor: swatch }}
          type="button"
        />
      ))}
    </div>
  )
}
