import { useQuery } from '@tanstack/react-query'
import { useEffect } from 'react'

import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { PLUGIN_FOLDER_GRANTS_KEY } from '@/contrib/plugin-files'
import type { PluginRecord } from '@/contrib/plugins-store'
import { useI18n } from '@/i18n'
import { queryClient } from '@/lib/query-client'
import { notify, notifyError } from '@/store/notifications'

interface PluginFolderAccessProps {
  /** The package's desktop half; a package without one has no grants. */
  plugin: null | PluginRecord
  name: string
}

const grantsKey = (pluginId: string) => [...PLUGIN_FOLDER_GRANTS_KEY, pluginId]

// Enough rows to recognise the folder's secrets; the rest is a count.
const EXCLUDED_SHOWN = 8

type FolderAccessCopy = ReturnType<typeof useI18n>['t']['skills']['plugins']['folderAccess']

/** What inside one granted folder the plugin is refused, read from main's
 *  own checks (so it matches what a call gets), never guessed here. Older
 *  shells without the read show nothing rather than a claim. */
function GrantExclusions({ copy, folderId, pluginId }: { copy: FolderAccessCopy; folderId: string; pluginId: string }) {
  const door = window.hermesDesktop?.pluginFiles

  const { t } = useI18n()
  const { data, isError, isFetching, refetch } = useQuery({
    enabled: Boolean(door?.exclusions),
    queryFn: () => door!.exclusions!(pluginId, folderId),
    queryKey: [...grantsKey(pluginId), 'exclusions', folderId],
    retry: false
  })

  if (!door?.exclusions || (!data && !isError)) {
    return null
  }

  const caption = 'text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)'

  if (isError || !data?.ok) {
    return (
      <div className="flex items-center gap-2">
        <span className={caption}>{copy.excludedLoadFailed}</span>
        <Button disabled={isFetching} onClick={() => void refetch()} size="xs" variant="text">
          {t.common.retry}
        </Button>
      </div>
    )
  }

  const shown = data.excluded.slice(0, EXCLUDED_SHOWN)
  const hidden = data.excluded.length - shown.length

  return (
    <div className="flex min-w-0 flex-col gap-0.5" data-testid={`plugin-folder-exclusions-${folderId}`}>
      {data.excluded.length ? (
        <>
          <span className={caption}>{copy.excludedLabel}</span>
          {shown.map(row => (
            <span className={`${caption} flex min-w-0 gap-1.5`} key={row.path}>
              <span className="truncate font-mono">{row.isDirectory ? `${row.path}/` : row.path}</span>
              <span className="shrink-0">
                {row.reason === 'sensitive' ? copy.excludedReasonSensitive : copy.excludedReasonProtected}
              </span>
            </span>
          ))}
          {hidden > 0 && <span className={caption}>{copy.excludedMore(hidden)}</span>}
        </>
      ) : data.truncated ? null : (
        <span className={caption}>{copy.excludedNone}</span>
      )}
      {data.truncated && <span className={caption}>{copy.excludedTruncated}</span>}
    </div>
  )
}

/** The folders the user granted a desktop plugin through `ctx.files`, each
 *  with a Revoke that takes effect on the plugin's next call. Renders nothing
 *  when the plugin holds no grant (or the shell predates the door), and a
 *  retry when the grants could not be read. */
export function PluginFolderAccess({ plugin, name }: PluginFolderAccessProps) {
  const { t } = useI18n()
  const copy = t.skills.plugins.folderAccess
  const door = window.hermesDesktop?.pluginFiles
  const pluginId = plugin?.id ?? ''

  const {
    data: grants = [],
    isError,
    refetch
  } = useQuery({
    enabled: Boolean(door && pluginId),
    queryFn: () => door!.grants(pluginId),
    queryKey: grantsKey(pluginId),
    retry: false
  })

  // A grant made or revoked in another window refreshes this list too.
  useEffect(
    () =>
      door?.onChanged?.(change => {
        if (change.pluginId === pluginId) {
          void queryClient.invalidateQueries({ queryKey: grantsKey(pluginId) })
        }
      }),
    [door, pluginId]
  )

  // A record the app could not read is not "no access": say so, offer a retry.
  if (isError) {
    return (
      <div className="flex flex-col gap-2" data-testid={`plugin-folder-access-${pluginId}`}>
        <div className="text-xs font-medium text-(--ui-text-secondary)">{copy.title}</div>
        <div className="flex min-w-0 items-center gap-2">
          <span className="flex-1 text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
            {copy.loadFailed(name)}
          </span>
          <Button onClick={() => void refetch()} size="xs" variant="text">
            {t.common.retry}
          </Button>
        </div>
      </div>
    )
  }

  if (!grants.length) {
    return null
  }

  const revoke = async (folderId: string, folderPath: string) => {
    try {
      await door!.revoke(pluginId, folderId)
      notify({ kind: 'success', message: copy.revoked(name, folderPath) })
    } catch (error) {
      notifyError(error, copy.revokeFailed(name))
    } finally {
      void queryClient.invalidateQueries({ queryKey: PLUGIN_FOLDER_GRANTS_KEY })
    }
  }

  return (
    <div className="flex flex-col gap-2" data-testid={`plugin-folder-access-${pluginId}`}>
      <div className="text-xs font-medium text-(--ui-text-secondary)">{copy.title}</div>
      <div className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
        {copy.hint(name)}
      </div>
      {grants.map(grant => (
        <div className="flex min-w-0 items-start gap-2" key={grant.id}>
          <Codicon className="mt-0.5" name="folder" size="0.85rem" />
          <span className="flex min-w-0 flex-1 flex-col gap-1">
            <span className="flex min-w-0 flex-col" title={grant.path}>
              <span className="truncate text-xs text-(--ui-text-secondary)">{grant.name}</span>
              <span className="truncate font-mono text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
                {grant.path}
              </span>
            </span>
            <GrantExclusions copy={copy} folderId={grant.id} pluginId={pluginId} />
          </span>
          <Button
            aria-label={copy.revokeLabel(grant.path)}
            className="text-destructive hover:text-destructive"
            onClick={() => void revoke(grant.id, grant.path)}
            size="xs"
            variant="text"
          >
            {copy.revoke}
          </Button>
        </div>
      ))}
      <div className="text-[length:var(--conversation-caption-font-size)] text-(--ui-text-tertiary)">
        {copy.enforcementScope(name)}
      </div>
    </div>
  )
}
