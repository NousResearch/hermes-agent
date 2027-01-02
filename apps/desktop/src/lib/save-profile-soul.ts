import type { ProfileScope } from '@/api/client'
import { getProfileSoul, updateProfileSoul } from '@/hermes'

/** Write SOUL.md only while it still holds `loaded`, the text the editor started from. Another editor, or the
 *  agent itself, may have changed it since: then nothing is written and the caller asks the user. */
export async function saveProfileSoul(
  name: string,
  content: string,
  loaded: string,
  scope?: ProfileScope
): Promise<'conflict' | 'saved'> {
  const current = (await getProfileSoul(name, scope)).content

  if (current !== loaded && current !== content) {
    return 'conflict'
  }

  await updateProfileSoul(name, content, scope)

  return 'saved'
}
