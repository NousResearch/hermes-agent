import { downloadBlob } from '@/lib/download'
import { downloadTextFile } from '@/lib/download-text'

/** A version's whole content, as the owning gateway returned it. */
export interface SavableVersion {
  image?: string
  text?: string
}

const two = (value: number) => String(value).padStart(2, '0')

/** `plan.md` saved on 30 Dec 2026 at 09:05 is offered as `plan 2026-12-30 09-05.md`, never as the original's name. */
export function versionCopyName(name: string, timestamp: number): string {
  const at = new Date(timestamp * 1000)
  const day = [at.getFullYear(), two(at.getMonth() + 1), two(at.getDate())].join('-')
  const dot = name.lastIndexOf('.')
  const stem = dot > 0 ? name.slice(0, dot) : name

  return `${stem} ${day} ${two(at.getHours())}-${two(at.getMinutes())}${dot > 0 ? name.slice(dot) : ''}`
}

export const canSaveVersion = ({ image, text }: SavableVersion) => Boolean(image) || text !== undefined

function imageBlob(dataUrl: string): Blob {
  const comma = dataUrl.indexOf(',')
  const bytes = Uint8Array.from(atob(dataUrl.slice(comma + 1)), char => char.charCodeAt(0))

  return new Blob([bytes], { type: dataUrl.slice('data:'.length, comma).split(';')[0] })
}

/** Save a version's bytes where the user picks; the file on the agent's machine is not touched. Answers true only
 *  when the app wrote the copy itself: a browser download reports its own result, a cancelled dialog saves nothing. */
export async function saveVersionCopy(name: string, version: SavableVersion): Promise<boolean> {
  if (version.image) {
    downloadBlob(imageBlob(version.image), name)

    return false
  }

  const content = version.text ?? ''
  const save = window.hermesDesktop?.saveTextFileAs

  if (!save) {
    downloadTextFile(name, content)

    return false
  }

  return (await save({ content, defaultPath: name })).saved
}
