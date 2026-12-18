import type { PreviewUploadTranslations } from './types_preview_uploads'

export const zhHantPreviewUploads: PreviewUploadTranslations = {
  stageMenu: '準備要上傳的檔案…',
  stagePickerTitle: '選擇代理可以上傳的檔案',
  stagedTitle: '已準備上傳',
  stagedMessage: names => `${names} — 代理可在 10 分鐘內使用。每次上傳都需你確認。`,
  stageRefused: names => `未準備（無法讀取或超過 25 MB）：${names}`,
  consentTitle: '上傳此檔案？',
  consentBody: (name, size, origin) => `代理想將 ${name}（${size}）傳送到 ${origin}。`,
  consentFingerprint: hash => `指紋 ${hash}`,
  consentNote: '僅限這些確切內容、僅限此網站、僅限一次。檔案改變或網站不同都會再次詢問。',
  upload: '上傳',
  dontUpload: '不上傳'
}
