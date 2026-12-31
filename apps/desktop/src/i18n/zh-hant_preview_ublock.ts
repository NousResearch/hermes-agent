// Preview's uBlock Origin Lite setting. zh-hant.ts merges it into `settings.config`.

export const zhHantPreviewUblockSettings = {
  previewUblockTitle: '在 Preview 中啟用 uBlock Origin Lite',
  previewUblockDescription:
    '從官方 GitHub 發行版本下載 uBlock Origin Lite，僅在 Preview 中封鎖廣告與追蹤器，並將下載內容保留在本機供日後使用。',
  previewUblockDownloading: '正在下載並啟用 uBlock Origin Lite…',
  previewUblockFailure: '無法更新 Preview 內容封鎖設定。',
  previewUblock: {
    checkingCache: '正在檢查快取版本…',
    downloading: '正在下載 uBlock Origin Lite…',
    extracting: '正在解壓縮版本…',
    loading: '正在載入 Preview 擴充功能…',
    preparing: '正在準備 Electron 相容性…',
    validating: '正在測試內容封鎖…',
    verifying: '正在驗證官方版本…',
    enabled: (version: string) => '已啟用 · ' + version,
    transferred: (amount: string) => '已傳輸 ' + amount,
    downloadProgress: 'uBlock Origin Lite 下載進度',
    retry: '重試'
  }
}
