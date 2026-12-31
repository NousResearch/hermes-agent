// Older gateways sent the review as formatted English. Decode only the known
// review envelope and producer-owned wording. Names, paths and previews are data.
const skillVerbs: Record<string, string> = {
  archived: 'перенесён в архив',
  created: 'создан',
  deleted: 'удалён',
  patched: 'исправлен',
  removed: 'убран',
  rewritten: 'переписан',
  written: 'записан'
}

const simpleUpdates: Record<string, string> = {
  'Memory updated': 'Память обновлена',
  'User profile updated': 'Профиль пользователя обновлён',
  'Skill updated': 'Навык обновлён'
}

function compactAction(line: string): string | undefined {
  if (Object.hasOwn(simpleUpdates, line)) {
    return simpleUpdates[line]
  }

  if (line.startsWith('📝 ')) {
    const action = compactAction(line.slice('📝 '.length))

    return action && '📝 ' + action
  }

  if (
    line ===
      'The proposed memory changes were staged for your approval. Use /memory pending to approve or discard them.' ||
    /^Background review may not delete memory entries unattended[.] The proposed (batch|remove|replace|patch) was staged for your approval — review it with \/memory pending \(approve to apply, discard to drop\)[.]$/.test(
      line
    )
  ) {
    return 'Изменения в памяти ждут вашего подтверждения. Откройте /memory pending, чтобы принять или отклонить их.'
  }

  const edited = /^Skill '([^'\n]+)' updated \(full rewrite\)[.]$/.exec(line)

  if (edited) {
    return `Навык «${edited[1]}» переписан.`
  }

  const patched = /^Patched (.+) in skill '([^'\n]+)' \((\d+) replacements?\)[.]$/.exec(line)

  if (patched) {
    return `Навык «${patched[2]}»: файл ${patched[1]} исправлен. Число замен: ${patched[3]}.`
  }

  const file = /^File '(.+)' (written to|removed from) skill '([^'\n]+)'[.]$/.exec(line)

  if (file) {
    return `Навык «${file[3]}»: ${file[2] === 'written to' ? 'записан' : 'удалён'} файл ${file[1]}.`
  }

  const newFile = /^Skill '([^'\n]+)': (wrote|removed) file (.+)$/.exec(line)

  if (newFile) {
    return `Навык «${newFile[1]}»: ${newFile[2] === 'wrote' ? 'записан' : 'удалён'} файл ${newFile[3]}`
  }

  const skill =
    /^Skill '([^'\n]+)' (archived|created|deleted|patched|removed|rewritten|written)( \([^\n]*\))?([.]?)$/.exec(line)

  if (skill) {
    return `Навык «${skill[1]}» ${skillVerbs[skill[2]]}${skill[3] ?? ''}${skill[4]}`
  }

  return undefined
}

function localizeReviewDetail(detail: string): string {
  // Compact actions have a fixed end. A verbose action can contain the same
  // separator in a quoted preview, description or path; leave its payload whole.
  const separator = detail.indexOf(' · ')

  if (separator >= 0) {
    const first = compactAction(detail.slice(0, separator))

    if (first !== undefined) {
      return first + ' · ' + localizeReviewDetail(detail.slice(separator + 3))
    }
  }

  const compact = compactAction(detail)

  if (compact !== undefined) {
    return compact
  }

  const skill = /^(📝 )?Skill '([^'\n]+)' (patched|created|rewritten): ([\s\S]*)$/.exec(detail)

  if (skill) {
    return `${skill[1] ?? ''}Навык «${skill[2]}» ${skillVerbs[skill[3]]}: ${skill[4]}`
  }

  const memory = /^(Memory|User profile) (➕|✏️|➖) ([\s\S]*)$/.exec(detail)

  if (memory) {
    return `${memory[1] === 'Memory' ? 'Память' : 'Профиль пользователя'} ${memory[2]} ${memory[3]}`
  }

  return detail
}

export function russianReviewNotice(label: string, detail: string) {
  if (
    label === 'Self-improvement review' ||
    label === 'Ревью самосовершенствования' ||
    label === 'Проверка улучшений'
  ) {
    return { label: 'Проверка улучшений', detail: localizeReviewDetail(detail) }
  }

  return { label, detail }
}
