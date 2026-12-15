/**
 * Strings for the evidence replay's patch column, revision warning and frame
 * omission. Kept in its own localized module (English plus per-locale
 * overrides, English fallback per key) so this surface does not grow the
 * shared preview catalog.
 */

export interface EvidenceReplayCopy {
  driftHead: (recorded: string, now: string) => string
  driftUncommitted: (recorded: number, now: number) => string
  driftUnknown: string
  fileTruncated: (lines: number) => string
  frameOmitted: (index: number) => string
  omissionNote: string
  omit: string
  omittedSummary: (list: string) => string
  openReview: string
  patchBranch: string
  patchFilesCapped: (shown: number, total: number) => string
  patchLoading: string
  patchNone: string
  patchTitle: string
  patchUncommitted: string
  patchUnavailable: string
  restore: string
}

const en: EvidenceReplayCopy = {
  driftHead: (recorded, now) =>
    `Revision mismatch: recorded at ${recorded}, the workspace is now at ${now}. The patch shown is the current one, not the build that was recorded.`,
  driftUncommitted: (recorded, now) =>
    `Revision mismatch: uncommitted changes differ from the recording (${recorded} then, ${now} now). The patch shown is the current one.`,
  driftUnknown: 'Revision mismatch: could not re-check this workspace, so the patch may not match the recording.',
  fileTruncated: lines => `${lines} more ${lines === 1 ? 'line' : 'lines'} not shown`,
  frameOmitted: index => `Frame ${index} omitted`,
  omissionNote: 'Omitted frames are hidden in this replay. Nothing is sent anywhere.',
  omit: 'Omit frame',
  omittedSummary: list => `Omitted: ${list}`,
  openReview: 'Open in Review',
  patchBranch: 'Branch changes',
  patchFilesCapped: (shown, total) => `Showing ${shown} of ${total} files. Open Review for the rest.`,
  patchLoading: 'Reading the local patch…',
  patchNone: 'No changes in this workspace.',
  patchTitle: 'Patch under test',
  patchUncommitted: 'Uncommitted changes',
  patchUnavailable: 'No local patch: the recording has no local git workspace.',
  restore: 'Restore frame'
}

const overrides: Record<string, Partial<EvidenceReplayCopy>> = {
  de: {
    driftHead: (recorded, now) =>
      `Revision weicht ab: aufgenommen bei ${recorded}, der Arbeitsbereich steht jetzt bei ${now}. Gezeigt wird der aktuelle Patch, nicht der aufgenommene Stand.`,
    driftUncommitted: (recorded, now) =>
      `Revision weicht ab: nicht committete Änderungen unterscheiden sich von der Aufnahme (damals ${recorded}, jetzt ${now}).`,
    driftUnknown: 'Revision weicht ab: Der Arbeitsbereich ließ sich nicht erneut prüfen; der Patch passt eventuell nicht.',
    frameOmitted: index => `Bild ${index} ausgelassen`,
    omissionNote: 'Ausgelassene Bilder sind in dieser Wiedergabe verborgen. Es wird nichts gesendet.',
    omit: 'Bild auslassen',
    omittedSummary: list => `Ausgelassen: ${list}`,
    openReview: 'In Review öffnen',
    patchBranch: 'Änderungen im Branch',
    patchLoading: 'Lokaler Patch wird gelesen…',
    patchNone: 'Keine Änderungen in diesem Arbeitsbereich.',
    patchTitle: 'Getesteter Patch',
    patchUncommitted: 'Nicht committete Änderungen',
    restore: 'Bild wiederherstellen'
  },
  es: {
    driftHead: (recorded, now) =>
      `La revisión no coincide: grabado en ${recorded}, el espacio de trabajo está ahora en ${now}. El parche mostrado es el actual, no el grabado.`,
    driftUnknown: 'La revisión no coincide: no se pudo volver a comprobar el espacio de trabajo.',
    frameOmitted: index => `Fotograma ${index} omitido`,
    omissionNote: 'Los fotogramas omitidos se ocultan en esta reproducción. No se envía nada.',
    omit: 'Omitir fotograma',
    omittedSummary: list => `Omitidos: ${list}`,
    openReview: 'Abrir en Revisión',
    patchLoading: 'Leyendo el parche local…',
    patchNone: 'No hay cambios en este espacio de trabajo.',
    patchTitle: 'Parche probado',
    patchUncommitted: 'Cambios sin confirmar',
    restore: 'Restaurar fotograma'
  },
  fr: {
    driftHead: (recorded, now) =>
      `Révision différente : enregistré à ${recorded}, l'espace de travail est maintenant à ${now}. Le correctif affiché est l'actuel, pas celui enregistré.`,
    driftUnknown: "Révision différente : impossible de revérifier l'espace de travail.",
    frameOmitted: index => `Image ${index} omise`,
    omissionNote: 'Les images omises sont masquées dans cette relecture. Rien n’est envoyé.',
    omit: "Omettre l'image",
    omittedSummary: list => `Omises : ${list}`,
    openReview: 'Ouvrir dans Revue',
    patchLoading: 'Lecture du correctif local…',
    patchNone: 'Aucune modification dans cet espace de travail.',
    patchTitle: 'Correctif testé',
    patchUncommitted: 'Modifications non validées',
    restore: "Restaurer l'image"
  },
  ja: {
    driftHead: (recorded, now) =>
      `リビジョン不一致: 記録時は ${recorded}、現在のワークスペースは ${now} です。表示中のパッチは現在のものです。`,
    driftUnknown: 'リビジョン不一致: ワークスペースを再確認できませんでした。',
    frameOmitted: index => `フレーム ${index} は省略済み`,
    omissionNote: '省略したフレームはこの再生で非表示になります。何も送信されません。',
    omit: 'フレームを省略',
    omittedSummary: list => `省略: ${list}`,
    openReview: 'レビューで開く',
    patchLoading: 'ローカルのパッチを読み込み中…',
    patchNone: 'このワークスペースに変更はありません。',
    patchTitle: 'テスト対象のパッチ',
    patchUncommitted: '未コミットの変更',
    restore: 'フレームを戻す'
  },
  zh: {
    driftHead: (recorded, now) => `版本不一致：录制时为 ${recorded}，工作区现在为 ${now}。显示的是当前补丁，而非录制时的版本。`,
    driftUnknown: '版本不一致：无法重新检查此工作区。',
    frameOmitted: index => `第 ${index} 帧已省略`,
    omissionNote: '省略的帧在此回放中隐藏。不会发送任何内容。',
    omit: '省略此帧',
    omittedSummary: list => `已省略：${list}`,
    openReview: '在审查中打开',
    patchLoading: '正在读取本地补丁…',
    patchNone: '此工作区没有更改。',
    patchTitle: '测试的补丁',
    patchUncommitted: '未提交的更改',
    restore: '恢复此帧'
  }
}

/** Copy for `locale` ("zh-Hant", "de-DE", …), falling back per key to English. */
export function evidenceReplayCopy(locale: string): EvidenceReplayCopy {
  const lower = locale.toLowerCase()
  const exact = overrides[lower]
  const base = overrides[lower.split('-')[0] ?? '']

  return { ...en, ...(lower.startsWith('zh-hant') ? {} : base), ...exact }
}
