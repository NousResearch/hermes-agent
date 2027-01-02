import { useStore } from '@nanostores/react'
import type * as React from 'react'
import { type RefObject, Suspense, useCallback, useEffect, useMemo, useRef, useState } from 'react'

import { useDiscardQuestion } from '@/components/chat/discard-changes'
import { DiskChangedNotice } from '@/components/chat/disk-changed-notice'
import { type CodeEditorApi, LazyCodeEditor as CodeEditor } from '@/components/chat/lazy-code-editor'
import { PageLoader } from '@/components/page-loader'
import { Button } from '@/components/ui/button'
import { ProfileGlyph } from '@/components/ui/profile-glyph'
import { getProfileSoul, type ProfileInfo, updateProfileSoul } from '@/hermes'
import { useI18n } from '@/i18n'
import { displayPath } from '@/lib/display-path'
import { AlertTriangle, Save } from '@/lib/icons'
import { lazyView } from '@/lib/lazy-view'
import { resolveProfileColor } from '@/lib/profile-color'
import { saveProfileSoul } from '@/lib/save-profile-soul'
import { normalize } from '@/lib/text'
import { notify, notifyError, readableError } from '@/store/notifications'
import { $profileColors, profileLabel, refreshProfiles } from '@/store/profile'
import { usePortalShell } from '@/store/shell-variant'

import { useRefreshHotkey } from '../hooks/use-refresh-hotkey'
import { AgentsFrameFallback } from '../overlays/page-frame-fallback'
import {
  Panel,
  PanelAddButton,
  PanelBody,
  PanelDetail,
  PanelEmpty,
  PanelHeader,
  PanelList,
  PanelListRow,
  type PanelMenuItem,
  PanelMeta,
  PanelPill,
  PanelSectionLabel
} from '../overlays/panel'

import { CreateProfileDialog } from './create-profile-dialog'
import { DeleteProfileDialog } from './delete-profile-dialog'
import { RenameProfileDialog } from './rename-profile-dialog'
import { UnfinishedDeletesNotice } from './unfinished-deletes'

interface ProfilesViewProps {
  onClose: () => void
}

const AgentDirectory = lazyView(async () => (await import('../agent-settings/directory')).AgentDirectory)

/** The rail warms this chunk too, so Agents paints without a second Suspense wait. */
export const preloadAgentDirectory = AgentDirectory.preload

export function ProfilesView({ onClose }: ProfilesViewProps) {
  return usePortalShell() ? (
    <Suspense fallback={<AgentsFrameFallback onClose={onClose} />}>
      <AgentDirectory onClose={onClose} />
    </Suspense>
  ) : (
    <ProfileManager onClose={onClose} />
  )
}

function ProfileManager({ onClose }: ProfilesViewProps) {
  const { t } = useI18n()
  const p = t.profiles
  const [profiles, setProfiles] = useState<null | ProfileInfo[]>(null)
  const [selectedName, setSelectedName] = useState<null | string>(null)
  const [query, setQuery] = useState('')
  const [createOpen, setCreateOpen] = useState(false)
  const [pendingRename, setPendingRename] = useState<null | ProfileInfo>(null)
  const [pendingDelete, setPendingDelete] = useState<null | ProfileInfo>(null)

  const refresh = useCallback(async () => {
    try {
      const list = await refreshProfiles()
      setProfiles(list)
      setSelectedName(current => {
        if (current && list.some(p => p.name === current)) {
          return current
        }

        return list.find(p => p.is_default)?.name ?? list[0]?.name ?? null
      })
    } catch (err) {
      notifyError(err, p.failedLoad)
    }
  }, [p])

  useRefreshHotkey(refresh)

  useEffect(() => {
    void refresh()
  }, [refresh])

  const selected = useMemo(() => {
    if (!profiles) {
      return null
    }

    return profiles.find(p => p.name === selectedName) ?? profiles[0] ?? null
  }, [profiles, selectedName])

  const visibleProfiles = useMemo(() => {
    const q = normalize(query)

    if (!profiles || !q) {
      return profiles ?? []
    }

    return profiles.filter(
      profile => profile.name.toLowerCase().includes(q) || (profile.model ?? '').toLowerCase().includes(q)
    )
  }, [profiles, query])

  const editorApi = useRef<CodeEditorApi | null>(null)
  const soulDirty = useRef(false)
  const [discards, setDiscards] = useState(0)

  const { askFirst, question, requestClose } = useDiscardQuestion({
    active: selected !== null,
    editorApi,
    isDirty: () => soulDirty.current,
    label: 'SOUL.md',
    onDiscard: onClose
  })

  // A rename gives the open profile a new name, and with it a new editor.
  const startRename = (profile: ProfileInfo) => {
    if (profile.is_default || profile.name !== selected?.name) {
      setPendingRename(profile)
    } else {
      askFirst(() => {
        setDiscards(count => count + 1)
        setPendingRename(profile)
      })
    }
  }

  // The shared Create/Rename dialogs own the createProfile / renameProfile /
  // updateProfileSoul calls; the panel just selects the resulting profile and
  // re-pulls the list.
  const selectAndRefresh = async (name: string) => {
    askFirst(() => setSelectedName(name))
    await refresh()
  }

  return (
    <Panel closeLabel={p.close} hideClose onClose={requestClose}>
      {!profiles ? (
        <PageLoader label={p.loading} />
      ) : profiles.length === 0 ? (
        <PanelEmpty
          action={
            // An isolated backend can list no profiles yet still hold an unfinished delete.
            <div className="grid justify-items-center gap-3">
              <UnfinishedDeletesNotice className="max-w-sm text-left" />
              <Button onClick={() => setCreateOpen(true)} size="sm">
                {p.newProfile}
              </Button>
            </div>
          }
          description={p.createDesc}
          icon="organization"
          title={p.noProfiles}
        />
      ) : (
        <>
          <PanelHeader subtitle={p.count(profiles.length)} title={p.title} />
          <PanelBody>
            <PanelList
              onSearchChange={setQuery}
              searchLabel={p.search}
              searchPlaceholder={p.search}
              searchValue={query}
            >
              {visibleProfiles.map(profile => (
                <ProfileRow
                  active={selected?.name === profile.name}
                  key={profile.name}
                  menuItems={
                    profile.is_default
                      ? // Renaming the default profile sets a presentation-only
                        // display name (the canonical id stays "default").
                        [{ icon: 'edit', label: p.renameMenu, onSelect: () => startRename(profile) }]
                      : [
                          { icon: 'edit', label: p.renameMenu, onSelect: () => startRename(profile) },
                          {
                            icon: 'trash',
                            label: t.common.delete,
                            onSelect: () => setPendingDelete(profile),
                            tone: 'danger'
                          }
                        ]
                  }
                  onSelect={() => {
                    if (profile.name !== selected?.name) {
                      askFirst(() => setSelectedName(profile.name))
                    }
                  }}
                  profile={profile}
                />
              ))}
              <UnfinishedDeletesNotice className="my-1" />
              <PanelAddButton label={p.newProfile} onClick={() => setCreateOpen(true)} />
            </PanelList>

            {selected ? (
              <ProfileDetail
                dirtyRef={soulDirty}
                editorApi={editorApi}
                key={`${selected.name}:${discards}`}
                profile={selected}
              />
            ) : (
              <PanelEmpty description={p.selectPrompt} icon="account" />
            )}
          </PanelBody>
        </>
      )}

      <RenameProfileDialog
        currentName={pendingRename?.name ?? ''}
        isDefault={pendingRename?.is_default ?? false}
        onClose={() => setPendingRename(null)}
        // The default agent only gets a display name: the open editor stays as it is.
        onRenamed={name => (pendingRename?.is_default ? refresh() : selectAndRefresh(name))}
        open={pendingRename !== null}
      />

      <CreateProfileDialog
        onClose={() => setCreateOpen(false)}
        onCreated={selectAndRefresh}
        open={createOpen}
        profiles={profiles ?? []}
      />

      <DeleteProfileDialog
        onClose={() => setPendingDelete(null)}
        onDeleted={async () => {
          // Deleting another agent leaves the open one, and its unsaved text, alone.
          setSelectedName(current => (current === pendingDelete?.name ? null : current))
          await refresh()
        }}
        open={pendingDelete !== null}
        profile={pendingDelete}
      />
      {question}
    </Panel>
  )
}

function ProfileRow({
  active,
  menuItems,
  onSelect,
  profile
}: {
  active: boolean
  menuItems: PanelMenuItem[]
  onSelect: () => void
  profile: ProfileInfo
}) {
  const colors = useStore($profileColors)

  return (
    <PanelListRow
      active={active}
      lead={
        <ProfileGlyph
          aria-hidden="true"
          color={resolveProfileColor(profile.name, colors)}
          isDefault={profile.is_default}
          name={profile.name}
        />
      }
      menuItems={menuItems}
      menuLabel={profileLabel(profile)}
      onSelect={onSelect}
      rowKey={profile.name}
      title={profileLabel(profile)}
    />
  )
}

interface SoulEditorRefs {
  /** Whether SOUL.md holds unsaved text, for the page around it to ask before leaving. */
  dirtyRef: RefObject<boolean>
  editorApi: RefObject<CodeEditorApi | null>
}

function ProfileDetail({ profile, ...refs }: SoulEditorRefs & { profile: ProfileInfo }) {
  const { t } = useI18n()
  const p = t.profiles

  return (
    <PanelDetail>
      <header className="space-y-3">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h3 className="text-[0.95rem] font-semibold tracking-tight text-foreground">{profileLabel(profile)}</h3>
            {profile.is_default && <PanelPill tone="good">{p.defaultBadge}</PanelPill>}
            {profile.has_env && <PanelPill tone="muted">.env</PanelPill>}
          </div>
          <p
            className="mt-1 truncate font-mono text-[0.66rem] text-muted-foreground/55"
            title={displayPath(profile.path)}
          >
            {displayPath(profile.path)}
          </p>
        </div>

        <PanelMeta
          rows={[
            {
              label: p.modelLabel,
              value: profile.model ? (
                <span className="font-mono">
                  {profile.model}
                  {profile.provider ? <span className="text-muted-foreground/55"> · {profile.provider}</span> : null}
                </span>
              ) : (
                <span className="text-muted-foreground/55">{p.notSet}</span>
              )
            },
            { label: p.skillsLabel, value: profile.skill_count }
          ]}
        />
      </header>

      <SoulEditor profileName={profile.name} {...refs} />
    </PanelDetail>
  )
}

function SoulEditor({ dirtyRef, editorApi, profileName }: SoulEditorRefs & { profileName: string }) {
  const { t } = useI18n()
  const p = t.profiles
  const [content, setContent] = useState('')
  const [original, setOriginal] = useState('')
  const [missing, setMissing] = useState(false)
  const [loading, setLoading] = useState(true)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState<null | string>(null)
  const [conflict, setConflict] = useState(false)
  const [reload, setReload] = useState(0)
  // A failed read leaves no editor: an empty one could be saved over the
  // SOUL.md we could not read. Retry re-runs the read.
  const [loadFailed, setLoadFailed] = useState(false)

  useEffect(() => {
    // Set when a newer read starts: a late answer must not replace what is on screen.
    let cancelled = false
    setLoading(true)
    setError(null)
    setLoadFailed(false)
    setContent('')
    setOriginal('')
    setMissing(false)
    setConflict(false)

    void (async () => {
      try {
        const soul = await getProfileSoul(profileName)

        if (!cancelled) {
          setContent(soul.content)
          setOriginal(soul.content)
          setMissing(soul.exists === false)
        }
      } catch (err) {
        if (!cancelled) {
          setLoadFailed(true)
          setError(readableError(err, p.failedLoadSoul).message)
        }
      } finally {
        if (!cancelled) {
          setLoading(false)
        }
      }
    })()

    return () => {
      cancelled = true
    }
  }, [p, profileName, reload])

  const dirty = content !== original
  dirtyRef.current = dirty

  async function handleSave(overwrite = false) {
    setSaving(true)
    setError(null)
    setConflict(false)

    try {
      if (overwrite) {
        await updateProfileSoul(profileName, content)
      } else if ((await saveProfileSoul(profileName, content, original)) === 'conflict') {
        setConflict(true)

        return
      }

      setOriginal(content)
      setMissing(false)
      notify({ kind: 'success', title: p.soulSaved, message: profileName })
    } catch (err) {
      setError(err instanceof Error ? err.message : p.failedSaveSoul)
    } finally {
      setSaving(false)
    }
  }

  return (
    <section className="space-y-2">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div>
          <PanelSectionLabel className="text-[0.7rem] tracking-[0.14em]">SOUL.md</PanelSectionLabel>
          <p className="text-xs text-muted-foreground">{missing ? p.soulMissing : p.soulDesc}</p>
        </div>
        {dirty && <span className="text-[0.65rem] text-muted-foreground">{p.unsavedChanges}</span>}
      </div>

      {conflict && (
        <DiskChangedNotice
          className="rounded"
          onDiscard={() => setReload(value => value + 1)}
          onOverwrite={() => void handleSave(true)}
        />
      )}

      {loading ? (
        <PageLoader className="min-h-44" label={p.loadingSoul} />
      ) : loadFailed ? null : (
        <div className="min-h-48">
          <CodeEditor
            apiRef={editorApi}
            filePath="SOUL.md"
            framed
            initialValue={content}
            key={profileName}
            onChange={setContent}
            onSave={() => void handleSave()}
          />
        </div>
      )}

      {error && (
        <div className="flex items-start gap-2 rounded bg-destructive/10 px-3 py-2 text-xs text-destructive">
          <AlertTriangle className="mt-0.5 size-3.5 shrink-0" />
          <span className="flex-1">{error}</span>
          {loadFailed && (
            <Button onClick={() => setReload(value => value + 1)} size="xs" variant="ghost">
              {t.common.retry}
            </Button>
          )}
        </div>
      )}

      <div className="flex justify-end">
        <Button disabled={!dirty || saving || loading || loadFailed} onClick={() => void handleSave()} size="sm">
          <Save />
          {saving ? p.saving : p.saveSoul}
        </Button>
      </div>
    </section>
  )
}
