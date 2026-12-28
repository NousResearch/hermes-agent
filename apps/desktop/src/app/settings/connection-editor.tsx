import { RemoteSetupFields } from '@/components/remote-setup/fields'
import { LightPortalConnect } from '@/components/remote-setup/light-portal-connect'
import type { useRemoteSetup } from '@/components/remote-setup/use-remote-setup'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { Switch } from '@/components/ui/switch'
import { useI18n } from '@/i18n'
import { Loader2 } from '@/lib/icons'

import { useCloudMachinesCopy } from './cloud-machines-copy'
import type { CloudMachinesLoad } from './cloud-machines-state'
import type { ConnectionKindMeta } from './connection-row'
import type { EditorState } from './connections-registry'
import { ListRow, Pill } from './primitives'
import { useSshAgentToolsCopy } from './ssh-agent-tools-copy'

interface ConnectionEditorFieldsProps {
  editor: EditorState
  hasLocal: boolean
  kindMeta: ConnectionKindMeta
  remote: ReturnType<typeof useRemoteSetup>
  saving: boolean
  dupeError: null | string
  onEditorChange: (editor: EditorState) => void
  onDupeErrorChange: (error: null | string) => void
  onCancel: () => void
  onSave: () => void
  /** Offer only the editor's own kind (the Webapp's Remote and SSH cards add one kind in place). */
  kindLocked?: boolean
  /** The Hermes Cloud listing; present, the Cloud tab says how machines are saved instead of
   *  showing a URL form, and an auto-saved machine's row edits only its name. */
  cloud?: {
    autoSaved: boolean
    load: CloudMachinesLoad
  }
}

function availableKinds(editor: EditorState, locked: boolean, remoteOnly = false): EditorState['kind'][] {
  if (editor.id || locked) {
    return [editor.kind]
  }

  return remoteOnly ? ['cloud', 'remote', 'ssh'] : ['local', 'cloud', 'remote', 'ssh']
}

/** The add/edit form for one saved connection: kind, name, endpoint and auth, headers, SSH host. */
export function ConnectionEditorFields({
  editor,
  hasLocal,
  kindMeta,
  remote,
  saving,
  dupeError,
  onEditorChange,
  onDupeErrorChange,
  onCancel,
  onSave,
  cloud,
  kindLocked = false
}: ConnectionEditorFieldsProps) {
  const { t } = useI18n()
  const s = t.settings.connections
  const light = window.hermesDesktop?.remoteOnlyBackend
  const addingCloud = editor.kind === 'cloud' && !editor.id
  const kinds = availableKinds(editor, kindLocked, light)

  if (light && addingCloud) {
    return (
      <LightPortalConnect onApplied={onCancel}>
        <Button onClick={onCancel} size="sm" variant="ghost">
          {s.cancel}
        </Button>
      </LightPortalConnect>
    )
  }

  // Hermes Cloud machines are discovered and saved by the gateway: a new Cloud entry explains that,
  // and an auto-saved one keeps only its name editable (its address is the portal's).
  const cloudSignIn = Boolean(cloud) && addingCloud
  const cloudAuto = Boolean(cloud?.autoSaved) && editor.kind === 'cloud'
  const urlForm = (editor.kind === 'remote' || editor.kind === 'cloud') && !cloudSignIn && !cloudAuto

  return (
    <>
      <div className="grid grid-cols-2 gap-2 @2xl:grid-cols-4">
        {kinds.map(kind => (
          <Button
            disabled={Boolean(editor.id) || kindLocked || (kind === 'local' && hasLocal)}
            key={kind}
            onClick={() => {
              onDupeErrorChange(null)

              // Cloud uses browser sign-in even after a token-auth remote edit.
              if (kind === 'cloud') {
                remote.setAuthMode('oauth')
              }

              onEditorChange({ ...editor, kind })
            }}
            size="sm"
            variant={editor.kind === kind ? 'default' : 'outline'}
          >
            {kindMeta[kind].label}
          </Button>
        ))}
      </div>
      <p className="text-xs text-muted-foreground">{kindMeta[editor.kind].desc}</p>
      {!editor.id && hasLocal && !kindLocked ? <p className="text-xs text-muted-foreground">{s.localAddHint}</p> : null}
      {addingCloud && !cloud ? <p className="text-xs text-muted-foreground">{s.cloudAddHint}</p> : null}

      {cloudSignIn && cloud ? (
        <CloudEditorNotice load={cloud.load} onCancel={onCancel} />
      ) : (
        <ConnectionEditorForm
          dupeError={dupeError}
          editor={editor}
          onCancel={onCancel}
          onDupeErrorChange={onDupeErrorChange}
          onEditorChange={onEditorChange}
          onSave={onSave}
          remote={remote}
          saving={saving}
          urlForm={urlForm}
        />
      )}
    </>
  )
}

interface ConnectionEditorFormProps extends Pick<
  ConnectionEditorFieldsProps,
  'dupeError' | 'editor' | 'onCancel' | 'onDupeErrorChange' | 'onEditorChange' | 'onSave' | 'remote' | 'saving'
> {
  urlForm: boolean
}

function ConnectionEditorForm({
  dupeError,
  editor,
  onCancel,
  onDupeErrorChange,
  onEditorChange,
  onSave,
  remote,
  saving,
  urlForm
}: ConnectionEditorFormProps) {
  const { t } = useI18n()
  const s = t.settings.connections
  const agentToolsCopy = useSshAgentToolsCopy()

  return (
    <>
      <ListRow
        action={
          <Input
            onChange={e => onEditorChange({ ...editor, label: e.target.value })}
            placeholder={s.labelPlaceholder}
            value={editor.label}
          />
        }
        description={s.labelDesc}
        title={s.labelTitle}
      />

      {urlForm && (
        <RemoteSetupFields
          disabled={saving}
          onUrlChange={() => onDupeErrorChange(null)}
          setup={remote}
          urlOnly={editor.kind === 'cloud'}
        />
      )}

      {urlForm && editor.kind === 'cloud' && <CloudSignInRow remote={remote} saving={saving} />}

      {urlForm && (
        <ConnectionHeadersField headers={editor.headers} onChange={headers => onEditorChange({ ...editor, headers })} />
      )}

      {editor.kind === 'ssh' && (
        <>
          <ListRow
            action={
              <Input
                onChange={e => {
                  onDupeErrorChange(null)
                  onEditorChange({ ...editor, host: e.target.value })
                }}
                placeholder="user@host:22"
                value={editor.host}
              />
            }
            title={s.sshHostTitle}
          />
          <ListRow
            action={
              <Input
                onChange={e => onEditorChange({ ...editor, remoteHermesPath: e.target.value })}
                placeholder={t.settings.gateway.sshHermesPathPlaceholder}
                value={editor.remoteHermesPath}
              />
            }
            description={t.settings.gateway.sshHermesPathDesc}
            title={t.settings.gateway.sshHermesPathTitle}
          />
          <ListRow
            action={
              <Switch
                aria-label={agentToolsCopy.toggleTitle}
                checked={editor.agentExec}
                onCheckedChange={(checked: boolean) => onEditorChange({ ...editor, agentExec: checked })}
              />
            }
            description={agentToolsCopy.toggleDesc}
            title={agentToolsCopy.toggleTitle}
          />
          {editor.agentExec && (
            <ListRow
              action={
                <Input
                  aria-label={agentToolsCopy.noteTitle}
                  maxLength={200}
                  onChange={e => onEditorChange({ ...editor, description: e.target.value })}
                  placeholder={agentToolsCopy.notePlaceholder}
                  value={editor.description}
                />
              }
              description={agentToolsCopy.noteDesc}
              title={agentToolsCopy.noteTitle}
            />
          )}
        </>
      )}

      {dupeError ? <p className="text-xs text-destructive">{dupeError}</p> : null}

      <div className="flex justify-end gap-2">
        <Button disabled={saving} onClick={onCancel} size="sm" variant="ghost">
          {s.cancel}
        </Button>
        <Button disabled={saving || !editor.label.trim()} onClick={onSave} size="sm">
          {saving ? s.saving : s.save}
        </Button>
      </div>
    </>
  )
}

/** The Cloud tab of the add editor: machines of this Hermes's Nous sign-in are saved by the
 *  gateway itself, so there is nothing to enter; it says where they are, or how to sign in. */
function CloudEditorNotice({ load, onCancel }: { load: CloudMachinesLoad; onCancel: () => void }) {
  const { t } = useI18n()
  const copy = useCloudMachinesCopy()
  const signedIn = load.state === 'ready' && load.snapshot.accounts.length > 0

  return (
    <>
      <ListRow description={signedIn ? copy.editorSignedIn : copy.page.signInDesc} title={copy.title} />
      <div className="flex justify-end gap-2">
        <Button onClick={onCancel} size="sm" variant="ghost">
          {t.settings.connections.cancel}
        </Button>
      </div>
    </>
  )
}

interface ConnectionHeadersFieldProps {
  headers: EditorState['headers']
  onChange: (headers: EditorState['headers']) => void
}

/** Extra HTTP headers sent to a remote or cloud gateway (access proxies such as Cloudflare Access). */
function ConnectionHeadersField({ headers, onChange }: ConnectionHeadersFieldProps) {
  const { t } = useI18n()
  const s = t.settings.connections

  return (
    <div className="grid gap-2">
      <div>
        <div className="text-sm font-medium">{s.headersTitle}</div>
        <p className="mt-1 text-xs text-muted-foreground">{s.headersDesc}</p>
      </div>
      {headers.map((row, index) => (
        <div className="flex items-center gap-2" key={index}>
          <Input
            className="flex-1"
            onChange={e => onChange(headers.map((h, i) => (i === index ? { ...h, name: e.target.value } : h)))}
            placeholder="CF-Access-Client-Id"
            value={row.name}
          />
          <Input
            className="flex-1"
            onChange={e => onChange(headers.map((h, i) => (i === index ? { ...h, value: e.target.value } : h)))}
            placeholder={row.stored ? s.headerValueSaved : s.headerValuePlaceholder}
            type="password"
            value={row.value}
          />
          <Button onClick={() => onChange(headers.filter((_, i) => i !== index))} size="sm" variant="ghost">
            {s.headerRemove}
          </Button>
        </div>
      ))}
      <div>
        <Button
          onClick={() => onChange([...headers, { name: '', stored: false, value: '' }])}
          size="sm"
          variant="outline"
        >
          {s.headerAdd}
        </Button>
      </div>
    </div>
  )
}

/** Hermes Cloud drafts sign in through the browser before they are saved. */
function CloudSignInRow({ remote, saving }: { remote: ReturnType<typeof useRemoteSetup>; saving: boolean }) {
  const { t } = useI18n()

  return (
    <ListRow
      action={
        remote.credentials.oauthConnected ? (
          <Pill tone="primary">{t.settings.gateway.signedIn}</Pill>
        ) : (
          <Button
            disabled={saving || remote.signingIn || !remote.payload.remoteUrl}
            onClick={() => void remote.signIn()}
            size="sm"
          >
            {remote.signingIn ? <Loader2 className="animate-spin" /> : null}
            {remote.isPassword ? t.settings.gateway.signIn : t.settings.gateway.signInWith(remote.providerLabel)}
          </Button>
        )
      }
      description={
        remote.credentials.oauthConnected
          ? remote.isPassword
            ? t.settings.gateway.authSignedInPassword
            : t.settings.gateway.authSignedInOauth
          : remote.isPassword
            ? t.settings.gateway.authNeedsPassword
            : t.settings.gateway.authNeedsOauth(remote.providerLabel)
      }
      title={t.settings.gateway.authTitle}
    />
  )
}
