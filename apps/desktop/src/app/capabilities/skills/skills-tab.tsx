import { type RefObject, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'

import { ArchiveSkillConfirmDialog } from '@/app/learning/archive-skill-confirm-dialog'
import { CodeEditor, type CodeEditorApi } from '@/components/chat/code-editor'
import { Button } from '@/components/ui/button'
import { ConfirmDialog } from '@/components/ui/confirm-dialog'
import { Loader } from '@/components/ui/loader'
import {
  editLearningNode,
  getLearningNode,
  getSkillContent,
  type ProfileScope,
  profileScopeKey,
  saveSkillFile,
  setSkillEnabled
} from '@/hermes'
import { useI18n } from '@/i18n'
import { Lock } from '@/lib/icons'
import { queryClient } from '@/lib/query-client'
import { invalidateSlashCompletions } from '@/lib/slash-completion-cache'
import { notify, notifyError } from '@/store/notifications'
import { $paneHeightOverride, setPaneHeightOverride } from '@/store/panes'
import { usePortalShell } from '@/store/shell-variant'
import type { SkillInfo } from '@/types/hermes'

import { DetailPane, ListStripMenu, type ListStripMenuToggle } from '../../master-detail'
import { CatalogAlert } from '../catalog/catalog-alert'
import { CatalogSwitch } from '../catalog/catalog-switch'
import { SkillCatalog } from '../catalog/skill-catalog'
import { UpdateSkillsButton } from '../catalog/update-skills-button'

import { SkillDetail } from './skill-detail'
import { skillsQueryKey, usageOf } from './skills-data'

interface SkillsTabProps {
  /** The scope's skill list, straight from the shell's query. */
  skills: SkillInfo[]
  /** Every read and write targets this connection/profile pair. */
  profile: ProfileScope
  query: string
  onQueryChange?: (value: string) => void
  installedPending?: boolean
  installedError?: unknown
  onRefresh: () => void
  agentControls?: boolean
  agentLayout?: boolean
  drilldownActive?: boolean
  onDrilldownChange?: (active: boolean) => void
}

/** One management controller for the unified catalog, remounted on scope changes
 * so an old profile's editor, confirmation or pending write cannot enter another. */
export function SkillsTab(props: SkillsTabProps) {
  return <ScopedSkillsTab key={profileScopeKey(props.profile)} {...props} />
}

function ScopedSkillsTab({
  onRefresh,
  profile,
  query,
  onQueryChange,
  skills,
  installedPending = false,
  installedError,
  agentControls = true,
  agentLayout = false,
  drilldownActive,
  onDrilldownChange
}: SkillsTabProps) {
  const { t } = useI18n()
  // The redesign paints the catalog's frame at once; its add buttons wait for the installed list
  // (disabled), so a spinner above the feed would only push the page down when it goes.
  const redesign = usePortalShell()
  const mounted = useRef(true)
  const mutationBusy = useRef(false)
  const editorRequest = useRef(0)
  // `name` or `name/file` of the editor being opened (SKILL.md and each supporting file are distinct).
  const openingName = useRef<string | null>(null)
  const editorApi = useRef<CodeEditorApi | null>(null)
  const editorContainer = useRef<HTMLElement | null>(null)
  const saving = useRef(false)
  const [busy, setBusy] = useState(false)
  const [editorLoading, setEditorLoading] = useState(false)
  // `file` = a supporting file (`references/…`); null = SKILL.md.
  const [skillEditor, setSkillEditor] = useState<null | { file: null | string; name: string }>(null)
  const [skillDraft, setSkillDraft] = useState('')
  const [draftDirty, setDraftDirty] = useState(false)
  // Another file of the open skill, waiting for the user to give up unsaved edits.
  const [discardFor, setDiscardFor] = useState<null | { file: null | string; inDialog: boolean; name: string }>(null)
  const [skillSaving, setSkillSaving] = useState(false)
  const [archiveTarget, setArchiveTarget] = useState<null | string>(null)

  // eslint-disable-next-line hermes-desktop/no-atom-mirrored-ref -- lifecycle guard drops stale async completions; it does not mirror an atom
  useEffect(() => {
    mounted.current = true

    return () => {
      mounted.current = false
      editorRequest.current += 1
    }
  }, [])

  const setSkills = useCallback(
    (fn: (cur: SkillInfo[] | undefined) => SkillInfo[] | undefined) =>
      queryClient.setQueryData<SkillInfo[]>(skillsQueryKey(profile), prev => fn(prev) ?? prev),
    [profile]
  )

  // The backend saves one disabled-list config value: serialize individual and
  // bulk changes together, not merely the members of a bulk action.
  async function applyEnabled(targets: SkillInfo[], enabled: boolean, bulk = false) {
    if (!agentControls || mutationBusy.current || installedPending || installedError || targets.length === 0) {
      return
    }

    mutationBusy.current = true
    setBusy(true)
    let done = 0

    try {
      await queryClient.cancelQueries({ queryKey: skillsQueryKey(profile), exact: true })

      for (const row of targets) {
        if (!mounted.current) {
          break
        }

        const previous =
          queryClient.getQueryData<SkillInfo[]>(skillsQueryKey(profile))?.find(skill => skill.name === row.name && !skill.revoked) ?? row

        setSkills(current =>
          current?.map(skill => (skill.name === row.name && !skill.revoked ? { ...skill, enabled } : skill))
        )

        try {
          await setSkillEnabled(row.name, enabled, profile)
          done += 1
        } catch (err) {
          if (mounted.current) {
            setSkills(current =>
              current?.map(skill =>
                skill.name === row.name && !skill.revoked && skill.enabled === enabled
                  ? { ...skill, enabled: previous.enabled }
                  : skill
              )
            )
          }

          throw err
        }
      }

      if (bulk && mounted.current) {
        notify({ kind: 'success', title: t.skills.bulkUpdated(done), message: '' })
      }
    } catch (err) {
      if (mounted.current) {
        notifyError(err, t.skills.failedToUpdate(bulk ? t.skills.tabSkills : targets[0].name))
      }
    } finally {
      invalidateSlashCompletions()
      void queryClient.invalidateQueries({ queryKey: skillsQueryKey(profile), exact: true })
      mutationBusy.current = false

      if (mounted.current) {
        setBusy(false)
      }
    }
  }

  const controlsDisabled = busy || installedPending || Boolean(installedError)

  const enabledSwitch = (skill: SkillInfo) => (
    <CatalogSwitch
      aria-label={skill.name}
      checked={skill.enabled}
      disabled={controlsDisabled}
      onCheckedChange={enabled => void applyEnabled([skill], enabled)}
      size="xs"
    />
  )

  // Bulk always means the whole profile, never just a search/filter result.
  const bulkSwitch: ListStripMenuToggle = {
    checked: skills.length > 0 && skills.every(skill => skill.enabled),
    disabled: controlsDisabled || skills.length === 0,
    label: t.skills.all,
    onToggle: checked =>
      void applyEnabled(
        skills.filter(skill => skill.enabled !== checked),
        checked,
        true
      )
  }

  const expandSkillPaneIfCollapsed = () => {
    const height = $paneHeightOverride('skill-editor').get()

    if (height !== undefined && height <= 4) {
      setPaneHeightOverride('skill-editor', undefined)
    }
  }

  const focusSkillEditor = (inDialog: boolean) => {
    if (!inDialog) {
      expandSkillPaneIfCollapsed()
    }

    editorContainer.current?.scrollIntoView?.({ block: 'nearest' })
    editorApi.current?.focus()
  }

  useLayoutEffect(() => {
    if (skillEditor) {
      editorContainer.current?.scrollIntoView?.({ block: 'nearest' })
    }
  }, [skillEditor])

  // An open still loading must never replace what the user does meanwhile.
  const dropPendingOpen = useCallback(() => {
    editorRequest.current += 1
    openingName.current = null
    setEditorLoading(false)
  }, [])

  const openSkillEditor = async (name: string, inDialog: boolean, file: null | string = null, discard = false) => {
    if (saving.current) {
      return
    }

    if (skillEditor?.name === name && skillEditor.file === file) {
      focusSkillEditor(inDialog)

      return
    }

    if (skillEditor?.name === name && draftDirty && !discard) {
      setDiscardFor({ file, inDialog, name })

      return
    }

    const opening = file ? `${name}/${file}` : name

    if (openingName.current === opening) {
      return
    }

    const request = ++editorRequest.current
    openingName.current = opening
    setEditorLoading(true)

    try {
      const content = file
        ? (await getSkillContent(name, profile, file)).content
        : (await getLearningNode(name, profile)).content

      if (!mounted.current || request !== editorRequest.current) {
        return
      }

      if (!inDialog) {
        expandSkillPaneIfCollapsed()
      }

      setSkillEditor({ file, name })
      setSkillDraft(content)
      setDraftDirty(false)
    } catch (err) {
      if (mounted.current && request === editorRequest.current) {
        notifyError(err, file ? `${name}/${file}` : name)
      }
    } finally {
      if (mounted.current && request === editorRequest.current) {
        openingName.current = null
        setEditorLoading(false)
      }
    }
  }

  const closeSkillEditor = useCallback(() => {
    dropPendingOpen()
    setSkillEditor(null)
    setDiscardFor(null)
  }, [dropPendingOpen])

  const changeSkillDraft = (value: string) => {
    dropPendingOpen()
    setSkillDraft(value)
    setDraftDirty(true)
  }

  const saveSkillEdit = async () => {
    if (!skillEditor || saving.current) {
      return
    }

    const editor = skillEditor
    dropPendingOpen()
    const request = editorRequest.current
    saving.current = true
    setSkillSaving(true)

    try {
      if (editor.file) {
        const result = await saveSkillFile(editor.name, editor.file, skillDraft, profile)

        if (!result.success) {
          throw new Error(result.message)
        }
      } else {
        const result = await editLearningNode(editor.name, skillDraft, profile)

        if (!result.ok) {
          throw new Error(result.message)
        }
      }

      void queryClient.invalidateQueries({ queryKey: ['skill-content', editor.name, profileScopeKey(profile)] })
      void queryClient.invalidateQueries({ queryKey: skillsQueryKey(profile), exact: true })
      invalidateSlashCompletions()

      if (!mounted.current) {
        return
      }

      notify({ kind: 'success', title: t.skills.skillUpdated, message: t.skills.appliesToNewSessions(editor.name) })

      if (request === editorRequest.current) {
        setSkillEditor(null)
      }

      onRefresh()
    } catch (err) {
      if (mounted.current) {
        notifyError(err, editor.name)
      }
    } finally {
      saving.current = false

      if (mounted.current) {
        setSkillSaving(false)
      }
    }
  }

  const notice = installedError ? (
    <CatalogAlert onRetry={onRefresh} retryLabel={t.skills.refresh} title={t.skills.skillsLoadFailed}>
      {installedError instanceof Error ? installedError.message : null}
    </CatalogAlert>
  ) : installedPending && !redesign ? (
    <Loader className="mx-auto my-2 grid size-6 text-(--ui-text-tertiary)" label={t.skills.loading} type="rose-curve" />
  ) : null

  return (
    <>
      <SkillCatalog
        actions={
          !redesign || agentControls ? (
            <>
              {!redesign && <UpdateSkillsButton profile={profile} />}
              {agentControls && (
                <ListStripMenu
                  items={[
                    {
                      disabled: controlsDisabled || !skills.some(skill => skill.enabled && usageOf(skill) === 0),
                      label: t.skills.disableUnused,
                      onSelect: () =>
                        void applyEnabled(
                          skills.filter(skill => skill.enabled && usageOf(skill) === 0),
                          false,
                          true
                        )
                    }
                  ]}
                  label={t.skills.tabSkills}
                  toggle={bulkSwitch}
                />
              )}
            </>
          ) : undefined
        }
        agentLayout={agentLayout}
        drilldownActive={drilldownActive}
        headerActions={redesign ? <UpdateSkillsButton profile={profile} /> : undefined}
        installedPending={installedPending || Boolean(installedError)}
        notice={notice}
        onDetailEscape={() => {
          if (!skillEditor) {
            return false
          }

          closeSkillEditor()

          return true
        }}
        onDetailExit={closeSkillEditor}
        onDrilldownChange={onDrilldownChange}
        onQueryChange={onQueryChange}
        profile={profile}
        query={query}
        renderDetailPane={skill =>
          skillEditor?.name === skill.name ? (
            <SkillEditor
              apiRef={editorApi}
              draft={skillDraft}
              file={skillEditor.file}
              mode="pane"
              name={skill.name}
              onCancel={closeSkillEditor}
              onChange={changeSkillDraft}
              onSave={() => void saveSkillEdit()}
              saving={skillSaving}
            />
          ) : null
        }
        renderInstalledAction={(skill, surface = 'item') => {
          // Inside the detail view the interactive Lock/Locked toggle lives in SkillDetail;
          // never place an inert padlock glyph in the dialog title row beside Close.
          const showIndicator = surface !== 'detail' && Boolean(skill.locked)

          if (!showIndicator && !agentControls) {
            return false
          }

          return (
            <span className="inline-flex items-center gap-2">
              {showIndicator && (
                <span
                  aria-label={t.skills.locked}
                  className="inline-flex text-(--ui-text-tertiary)"
                  data-slot="skill-locked-indicator"
                  role="img"
                  title={t.skills.lockHint}
                >
                  <Lock className="size-3.5" />
                </span>
              )}
              {agentControls && enabledSwitch(skill)}
            </span>
          )
        }}
        renderInstalledDetail={(skill, inDialog) => {
          const editing = skillEditor?.name === skill.name
          const openFile = editing ? skillEditor.file : null

          const inlineEditor =
            inDialog && editing ? (
              <SkillEditor
                apiRef={editorApi}
                containerRef={editorContainer}
                draft={skillDraft}
                file={openFile}
                mode="inline"
                name={skill.name}
                onCancel={closeSkillEditor}
                onChange={changeSkillDraft}
                onSave={() => void saveSkillEdit()}
                saving={skillSaving}
              />
            ) : null

          return (
            <>
              {usageOf(skill) > 0 && (
                <p className="text-xs text-(--ui-text-tertiary)">{t.skills.usageCount(usageOf(skill))}</p>
              )}
              <SkillDetail
                editing={editing && !openFile}
                editLoading={editorLoading}
                editor={inlineEditor}
                onArchive={() => {
                  if (!saving.current) {
                    setArchiveTarget(skill.name)
                  }
                }}
                onEdit={() => void openSkillEditor(skill.name, Boolean(inDialog))}
                onEditFile={file => void openSkillEditor(skill.name, Boolean(inDialog), file)}
                openFile={openFile}
                profile={profile}
                skill={skill}
              />
              <p className="text-xs text-(--ui-text-tertiary)">{t.skills.changesApplyNewSessions}</p>
            </>
          )
        }}
        renderManagedToggle={agentControls ? enabledSwitch : undefined}
        skills={skills}
      />
      <ConfirmDialog
        confirmLabel={t.previewDraft.discardConfirm}
        description={skillEditor && `${skillEditor.name}/${skillEditor.file ?? 'SKILL.md'}`}
        destructive
        dismissOnConfirm
        onClose={() => setDiscardFor(null)}
        onConfirm={() => {
          if (discardFor) {
            void openSkillEditor(discardFor.name, discardFor.inDialog, discardFor.file, true)
          }
        }}
        open={discardFor !== null}
        title={t.previewDraft.discardTitle}
      />
      {archiveTarget && (
        <ArchiveSkillConfirmDialog
          onApply={() => {
            const name = archiveTarget

            const snapshot =
              queryClient.getQueryData<SkillInfo[]>(skillsQueryKey(profile))?.find(skill => skill.name === name) ??
              skills.find(skill => skill.name === name)

            void queryClient.cancelQueries({ queryKey: skillsQueryKey(profile), exact: true })
            setSkills(current => current?.filter(skill => skill.name !== name))
            invalidateSlashCompletions()

            if (skillEditor?.name === name) {
              closeSkillEditor()
            }

            // Restore only this row; never clobber intervening toggles or installs.
            return () => {
              if (mounted.current) {
                setSkills(current =>
                  snapshot && current && !current.some(skill => skill.name === name) ? [...current, snapshot] : current
                )
              }

              void queryClient.invalidateQueries({ queryKey: skillsQueryKey(profile), exact: true })
            }
          }}
          onClose={() => setArchiveTarget(null)}
          onFailure={(err, name) => {
            if (mounted.current) {
              notifyError(err, name)
            }
          }}
          onSuccess={() => {
            void queryClient.invalidateQueries({ queryKey: skillsQueryKey(profile), exact: true })

            if (mounted.current) {
              onRefresh()
            }
          }}
          open
          profile={profile}
          skillId={archiveTarget}
          skillName={archiveTarget}
        />
      )}
    </>
  )
}

interface SkillEditorProps {
  apiRef: RefObject<CodeEditorApi | null>
  containerRef?: RefObject<HTMLElement | null>
  draft: string
  /** A supporting file (`references/…`); null = SKILL.md. */
  file: null | string
  mode: 'inline' | 'pane'
  name: string
  onCancel: () => void
  onChange: (value: string) => void
  onSave: () => void
  saving: boolean
}

function SkillEditor({
  apiRef,
  containerRef,
  draft,
  file,
  mode,
  name,
  onCancel,
  onChange,
  onSave,
  saving
}: SkillEditorProps) {
  const { t } = useI18n()
  const filePath = file ?? 'SKILL.md'
  const title = `${name}/${filePath}`
  const saveButton = (
    <Button disabled={saving} onClick={onSave} size="xs">
      {saving ? t.common.saving : t.common.save}
    </Button>
  )
  const editor = (
    <CodeEditor
      apiRef={apiRef}
      disabled={saving}
      filePath={filePath}
      framed={mode === 'inline'}
      initialValue={draft}
      key={title}
      onCancel={onCancel}
      onChange={onChange}
      onSave={onSave}
    />
  )

  if (mode === 'pane') {
    return (
      <DetailPane
        actions={saveButton}
        id="skill-editor"
        onClose={onCancel}
        title={<span className="text-[0.68rem] font-normal text-muted-foreground/60">{title}</span>}
      >
        {editor}
      </DetailPane>
    )
  }

  return (
    <section aria-label={title} className="grid gap-2" data-slot="skill-editor" ref={containerRef}>
      <div className="flex items-center gap-2">
        <span className="min-w-0 flex-1 truncate font-mono text-xs text-(--ui-text-tertiary)">{title}</span>
        <Button disabled={saving} onClick={onCancel} size="xs" variant="ghost">
          {t.common.cancel}
        </Button>
        {saveButton}
      </div>
      <div className="h-[min(20rem,40vh)] min-h-48">{editor}</div>
    </section>
  )
}
