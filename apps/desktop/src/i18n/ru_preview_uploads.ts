import type { PreviewUploadTranslations } from './types_preview_uploads'

export const ruPreviewUploads: PreviewUploadTranslations = {
  stageMenu: 'Подготовить файл к загрузке…',
  stagePickerTitle: 'Выберите файлы, которые агент может загрузить',
  stagedTitle: 'Готово к загрузке',
  stagedMessage: names => `${names} — доступно агенту 10 минут. Каждую загрузку вы подтверждаете.`,
  stageRefused: names => `Не подготовлено (не читается или больше 25 МБ): ${names}`,
  consentTitle: 'Загрузить этот файл?',
  consentBody: (name, size, origin) => `Агент хочет отправить ${name} (${size}) на ${origin}.`,
  consentFingerprint: hash => `Отпечаток ${hash}`,
  consentNote:
    'Только именно эти байты, только на этот сайт, только один раз. Изменённый файл или другой сайт — новый запрос.',
  upload: 'Загрузить',
  dontUpload: 'Не загружать'
}
