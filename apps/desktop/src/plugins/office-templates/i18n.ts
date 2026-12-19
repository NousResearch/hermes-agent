/** Plugin-scoped strings for the office template gallery (registered via ctx.i18n), one bundle per
 *  bundled Desktop locale. File names, the `office-templates/<name>/` path and helper script names
 *  stay literal: they name things on disk. */

import { type PluginLocaleBundles, usePluginI18n } from '@hermes/plugin-sdk'
import { useMemo } from 'react'

export const PLUGIN_ID = 'office-templates'

export const en = {
  menuLabel: 'Start from a template…',
  title: 'Start from a template',
  description: 'Pick a format, then an approved template. It goes into your draft to edit; nothing runs until you send.',
  format: { docx: 'Document', pptx: 'Presentation', xlsx: 'Spreadsheet' },
  outputName: { docx: 'Word document (.docx)', pptx: 'PowerPoint deck (.pptx)', xlsx: 'Excel workbook (.xlsx)' },
  loading: 'Loading templates…',
  loadFailed: 'Could not load templates.',
  empty:
    'No approved templates for this format in this profile. Add one as office-templates/<name>/manifest.json in the profile folder.',
  noPreview: 'No preview',
  output: 'Output',
  inputs: 'Required inputs',
  noInputs: 'None',
  templateMissing: 'Template file missing',
  helperMissing: 'Office helper not installed',
  cancel: 'Cancel',
  insert: 'Insert into draft',
  draftIntro: (output: string, title: string, path: string) =>
    `Create a ${output} from the approved template "${title}" (${path}).`,
  draftInputs: 'Inputs:',
  draftNotes: 'Template notes (from the template file):',
  draftHelperMissing: (helper: string) => `Note: the office helper ${helper} is not installed in this profile yet.`
}

export type GalleryMessages = typeof en

const zh: GalleryMessages = {
  menuLabel: '从模板开始…',
  title: '从模板开始',
  description: '先选格式，再选一个已批准的模板。它会放进你的草稿供编辑；发送前不会运行任何操作。',
  format: { docx: '文档', pptx: '演示文稿', xlsx: '电子表格' },
  outputName: { docx: 'Word 文档 (.docx)', pptx: 'PowerPoint 演示文稿 (.pptx)', xlsx: 'Excel 工作簿 (.xlsx)' },
  loading: '正在加载模板…',
  loadFailed: '无法加载模板。',
  empty: '此配置档案中没有该格式的已批准模板。请在配置档案文件夹中添加 office-templates/<name>/manifest.json。',
  noPreview: '无预览',
  output: '输出',
  inputs: '必填输入',
  noInputs: '无',
  templateMissing: '模板文件缺失',
  helperMissing: '未安装 Office 辅助脚本',
  cancel: '取消',
  insert: '插入草稿',
  draftIntro: (output, title, path) => `根据已批准的模板“${title}”（${path}）创建一个 ${output}。`,
  draftInputs: '输入：',
  draftNotes: '模板说明（来自模板文件）：',
  draftHelperMissing: helper => `注意：此配置档案尚未安装 Office 辅助脚本 ${helper}。`
}

const zhHant: GalleryMessages = {
  menuLabel: '從範本開始…',
  title: '從範本開始',
  description: '先選格式，再選一個已核准的範本。它會放進你的草稿供編輯；送出前不會執行任何動作。',
  format: { docx: '文件', pptx: '簡報', xlsx: '試算表' },
  outputName: { docx: 'Word 文件 (.docx)', pptx: 'PowerPoint 簡報 (.pptx)', xlsx: 'Excel 活頁簿 (.xlsx)' },
  loading: '正在載入範本…',
  loadFailed: '無法載入範本。',
  empty: '此設定檔中沒有該格式的已核准範本。請在設定檔資料夾中加入 office-templates/<name>/manifest.json。',
  noPreview: '無預覽',
  output: '輸出',
  inputs: '必填輸入',
  noInputs: '無',
  templateMissing: '範本檔案遺失',
  helperMissing: '未安裝 Office 輔助程式',
  cancel: '取消',
  insert: '插入草稿',
  draftIntro: (output, title, path) => `依據已核准的範本「${title}」（${path}）建立一個 ${output}。`,
  draftInputs: '輸入：',
  draftNotes: '範本說明（來自範本檔案）：',
  draftHelperMissing: helper => `注意：此設定檔尚未安裝 Office 輔助程式 ${helper}。`
}

const ja: GalleryMessages = {
  menuLabel: 'テンプレートから始める…',
  title: 'テンプレートから始める',
  description:
    '形式を選び、承認済みのテンプレートを選びます。下書きに挿入されて編集できます。送信するまで何も実行されません。',
  format: { docx: 'ドキュメント', pptx: 'プレゼンテーション', xlsx: 'スプレッドシート' },
  outputName: { docx: 'Word 文書 (.docx)', pptx: 'PowerPoint プレゼンテーション (.pptx)', xlsx: 'Excel ブック (.xlsx)' },
  loading: 'テンプレートを読み込み中…',
  loadFailed: 'テンプレートを読み込めませんでした。',
  empty:
    'このプロファイルには、この形式の承認済みテンプレートがありません。プロファイルのフォルダーに office-templates/<name>/manifest.json を追加してください。',
  noPreview: 'プレビューなし',
  output: '出力',
  inputs: '必須の入力',
  noInputs: 'なし',
  templateMissing: 'テンプレートファイルがありません',
  helperMissing: 'Office ヘルパーが未インストール',
  cancel: 'キャンセル',
  insert: '下書きに挿入',
  draftIntro: (output, title, path) => `承認済みのテンプレート「${title}」（${path}）から ${output} を作成してください。`,
  draftInputs: '入力:',
  draftNotes: 'テンプレートの注記（テンプレートファイルより）:',
  draftHelperMissing: helper => `注意: このプロファイルには Office ヘルパー ${helper} がまだインストールされていません。`
}

const ar: GalleryMessages = {
  menuLabel: 'البدء من قالب…',
  title: 'البدء من قالب',
  description: 'اختر تنسيقًا، ثم قالبًا معتمدًا. يُدرج في مسودتك لتعديله؛ ولا يُنفَّذ شيء حتى ترسل.',
  format: { docx: 'مستند', pptx: 'عرض تقديمي', xlsx: 'جدول بيانات' },
  outputName: { docx: 'مستند Word (.docx)', pptx: 'عرض PowerPoint (.pptx)', xlsx: 'مصنف Excel (.xlsx)' },
  loading: 'جارٍ تحميل القوالب…',
  loadFailed: 'تعذّر تحميل القوالب.',
  empty:
    'لا توجد قوالب معتمدة لهذا التنسيق في هذا الملف الشخصي. أضف واحدًا في office-templates/<name>/manifest.json داخل مجلد الملف الشخصي.',
  noPreview: 'لا معاينة',
  output: 'الناتج',
  inputs: 'المدخلات المطلوبة',
  noInputs: 'لا شيء',
  templateMissing: 'ملف القالب مفقود',
  helperMissing: 'أداة Office المساعدة غير مثبّتة',
  cancel: 'إلغاء',
  insert: 'إدراج في المسودة',
  draftIntro: (output, title, path) => `أنشئ ${output} من القالب المعتمد "${title}" (${path}).`,
  draftInputs: 'المدخلات:',
  draftNotes: 'ملاحظات القالب (من ملف القالب):',
  draftHelperMissing: helper => `ملاحظة: أداة Office المساعدة ${helper} غير مثبّتة في هذا الملف الشخصي بعد.`
}

const ru: GalleryMessages = {
  menuLabel: 'Начать с шаблона…',
  title: 'Начать с шаблона',
  description:
    'Выберите формат, затем одобренный шаблон. Он попадёт в черновик для правки; ничего не запустится, пока вы не отправите.',
  format: { docx: 'Документ', pptx: 'Презентация', xlsx: 'Таблица' },
  outputName: { docx: 'Документ Word (.docx)', pptx: 'Презентация PowerPoint (.pptx)', xlsx: 'Книга Excel (.xlsx)' },
  loading: 'Загрузка шаблонов…',
  loadFailed: 'Не удалось загрузить шаблоны.',
  empty:
    'В этом профиле нет одобренных шаблонов для этого формата. Добавьте шаблон как office-templates/<name>/manifest.json в папке профиля.',
  noPreview: 'Нет превью',
  output: 'Результат',
  inputs: 'Обязательные поля',
  noInputs: 'Нет',
  templateMissing: 'Файл шаблона отсутствует',
  helperMissing: 'Помощник Office не установлен',
  cancel: 'Отмена',
  insert: 'Вставить в черновик',
  draftIntro: (output, title, path) => `Создай файл (${output}) по одобренному шаблону «${title}» (${path}).`,
  draftInputs: 'Поля:',
  draftNotes: 'Заметки шаблона (из файла шаблона):',
  draftHelperMissing: helper => `Примечание: помощник Office ${helper} ещё не установлен в этом профиле.`
}

const fr: GalleryMessages = {
  menuLabel: 'Partir d’un modèle…',
  title: 'Partir d’un modèle',
  description:
    'Choisissez un format, puis un modèle approuvé. Il est inséré dans votre brouillon pour être modifié ; rien ne s’exécute avant l’envoi.',
  format: { docx: 'Document', pptx: 'Présentation', xlsx: 'Feuille de calcul' },
  outputName: { docx: 'Document Word (.docx)', pptx: 'Présentation PowerPoint (.pptx)', xlsx: 'Classeur Excel (.xlsx)' },
  loading: 'Chargement des modèles…',
  loadFailed: 'Impossible de charger les modèles.',
  empty:
    'Aucun modèle approuvé pour ce format dans ce profil. Ajoutez-en un sous office-templates/<name>/manifest.json dans le dossier du profil.',
  noPreview: 'Pas d’aperçu',
  output: 'Sortie',
  inputs: 'Champs requis',
  noInputs: 'Aucun',
  templateMissing: 'Fichier du modèle manquant',
  helperMissing: 'Assistant Office non installé',
  cancel: 'Annuler',
  insert: 'Insérer dans le brouillon',
  draftIntro: (output, title, path) => `Crée un fichier (${output}) à partir du modèle approuvé « ${title} » (${path}).`,
  draftInputs: 'Champs :',
  draftNotes: 'Notes du modèle (issues du fichier du modèle) :',
  draftHelperMissing: helper => `Remarque : l’assistant Office ${helper} n’est pas encore installé dans ce profil.`
}

const de: GalleryMessages = {
  menuLabel: 'Mit einer Vorlage beginnen…',
  title: 'Mit einer Vorlage beginnen',
  description:
    'Wähle ein Format und dann eine freigegebene Vorlage. Sie landet zum Bearbeiten in deinem Entwurf; nichts läuft, bevor du sendest.',
  format: { docx: 'Dokument', pptx: 'Präsentation', xlsx: 'Tabelle' },
  outputName: {
    docx: 'Word-Dokument (.docx)',
    pptx: 'PowerPoint-Präsentation (.pptx)',
    xlsx: 'Excel-Arbeitsmappe (.xlsx)'
  },
  loading: 'Vorlagen werden geladen…',
  loadFailed: 'Vorlagen konnten nicht geladen werden.',
  empty:
    'Keine freigegebenen Vorlagen für dieses Format in diesem Profil. Lege eine als office-templates/<name>/manifest.json im Profilordner an.',
  noPreview: 'Keine Vorschau',
  output: 'Ergebnis',
  inputs: 'Pflichtangaben',
  noInputs: 'Keine',
  templateMissing: 'Vorlagendatei fehlt',
  helperMissing: 'Office-Hilfsskript nicht installiert',
  cancel: 'Abbrechen',
  insert: 'In Entwurf einfügen',
  draftIntro: (output, title, path) => `Erstelle eine Datei (${output}) aus der freigegebenen Vorlage „${title}“ (${path}).`,
  draftInputs: 'Angaben:',
  draftNotes: 'Hinweise der Vorlage (aus der Vorlagendatei):',
  draftHelperMissing: helper => `Hinweis: Das Office-Hilfsskript ${helper} ist in diesem Profil noch nicht installiert.`
}

const es: GalleryMessages = {
  menuLabel: 'Empezar desde una plantilla…',
  title: 'Empezar desde una plantilla',
  description:
    'Elige un formato y luego una plantilla aprobada. Se inserta en tu borrador para editarla; nada se ejecuta hasta que envíes.',
  format: { docx: 'Documento', pptx: 'Presentación', xlsx: 'Hoja de cálculo' },
  outputName: {
    docx: 'Documento de Word (.docx)',
    pptx: 'Presentación de PowerPoint (.pptx)',
    xlsx: 'Libro de Excel (.xlsx)'
  },
  loading: 'Cargando plantillas…',
  loadFailed: 'No se pudieron cargar las plantillas.',
  empty:
    'No hay plantillas aprobadas para este formato en este perfil. Añade una como office-templates/<name>/manifest.json en la carpeta del perfil.',
  noPreview: 'Sin vista previa',
  output: 'Resultado',
  inputs: 'Datos obligatorios',
  noInputs: 'Ninguno',
  templateMissing: 'Falta el archivo de la plantilla',
  helperMissing: 'Asistente de Office no instalado',
  cancel: 'Cancelar',
  insert: 'Insertar en el borrador',
  draftIntro: (output, title, path) => `Crea un archivo (${output}) a partir de la plantilla aprobada «${title}» (${path}).`,
  draftInputs: 'Datos:',
  draftNotes: 'Notas de la plantilla (del archivo de la plantilla):',
  draftHelperMissing: helper => `Nota: el asistente de Office ${helper} aún no está instalado en este perfil.`
}

/** Every bundled Desktop locale (`src/i18n/catalog.ts`); typed so a missing key fails typecheck. */
export const OFFICE_TEMPLATE_MESSAGES: Record<
  'ar' | 'de' | 'en' | 'es' | 'fr' | 'ja' | 'ru' | 'zh' | 'zh-hant',
  GalleryMessages
> = { en, zh, 'zh-hant': zhHant, ja, ar, ru, fr, de, es }

export const OFFICE_TEMPLATE_LOCALES: PluginLocaleBundles = OFFICE_TEMPLATE_MESSAGES

export function useGalleryCopy() {
  const t = usePluginI18n(PLUGIN_ID)

  return useMemo(() => {
    const outputs = { docx: t('outputName.docx'), pptx: t('outputName.pptx'), xlsx: t('outputName.xlsx') }

    return {
      menuLabel: t('menuLabel'),
      title: t('title'),
      description: t('description'),
      format: { docx: t('format.docx'), pptx: t('format.pptx'), xlsx: t('format.xlsx') },
      outputs,
      loading: t('loading'),
      loadFailed: t('loadFailed'),
      empty: t('empty'),
      noPreview: t('noPreview'),
      output: t('output'),
      inputs: t('inputs'),
      noInputs: t('noInputs'),
      templateMissing: t('templateMissing'),
      helperMissing: t('helperMissing'),
      cancel: t('cancel'),
      insert: t('insert'),
      draft: {
        intro: (output: string, title: string, path: string) => t('draftIntro', output, title, path),
        inputs: t('draftInputs'),
        notes: t('draftNotes'),
        outputs,
        helperMissing: (helper: string) => t('draftHelperMissing', helper)
      }
    }
  }, [t])
}
