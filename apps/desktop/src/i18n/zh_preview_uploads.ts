import type { PreviewUploadTranslations } from './types_preview_uploads'

export const zhPreviewUploads: PreviewUploadTranslations = {
  stageMenu: '准备要上传的文件…',
  stagePickerTitle: '选择智能体可以上传的文件',
  stagedTitle: '已准备上传',
  stagedMessage: names => `${names} — 智能体可在 10 分钟内使用。每次上传都需你确认。`,
  stageRefused: names => `未准备（无法读取或超过 25 MB）：${names}`,
  consentTitle: '上传此文件？',
  consentBody: (name, size, origin) => `智能体想将 ${name}（${size}）发送到 ${origin}。`,
  consentFingerprint: hash => `指纹 ${hash}`,
  consentNote: '仅限这些确切内容、仅限此网站、仅限一次。文件改变或网站不同都会再次询问。',
  upload: '上传',
  dontUpload: '不上传'
}
