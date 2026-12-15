import type { MeetCopy } from './types_meet'

export const zhHantMeet = {
  menuItem: '會議筆記…',
  title: '會議筆記',
  description: '為同一房間內的對話記錄無機器人筆記。開始之前不會錄製、安裝或傳送任何內容，筆記也不會自動傳送。',
  modesHeading: '記筆記的方式',
  modes: {
    typedNotes: '手動輸入筆記',
    localMic: '麥克風，在本裝置上轉寫',
    localCall: '線上通話音訊',
    cloudTranscription: '雲端轉寫',
    joiningBot: '會議機器人'
  },
  destination: {
    thisDevice: '保留在本裝置上',
    externalService: '傳送到外部服務',
    meetingParticipants: '以可見參與者身分加入會議'
  },
  permission: {
    microphone: '麥克風',
    systemAudio: '系統音訊',
    meetingAdmission: '會議准入',
    externalAccount: '外部帳戶'
  },
  permissionsNone: '不需要權限',
  providerLabel: (name: string) => `使用 ${name}`,
  reason: {
    localTranscriptionUnverified: '已關閉：無法確認轉寫保留在本裝置上',
    noLocalRecorder: '已關閉：Hermes 尚無裝置端會議錄音',
    transcriptionOnGateway: '已關閉：轉寫在 Hermes 閘道上執行，而非本裝置',
    transcriptionHosted: '已關閉：轉寫使用託管服務商',
    noCallCapturePlugin: '已關閉：沒有已安裝的外掛可擷取通話音訊',
    callCaptureInPlugin: (name: string) => `請從 ${name} 開始`,
    cloudOffByDefault: '已關閉：不會從這裡啟動雲端轉寫',
    botOffByDefault: '已關閉：不會從這裡讓機器人加入會議'
  },
  settingHeading: '大家在哪裡？',
  settingInRoom: '所有人都在這個房間裡',
  settingRemote: '有人遠端加入',
  settingUnsure: '不確定',
  consentLabel: '在場所有人都同意記錄筆記',
  refusal: {
    notInRoom: '這裡只能開始面對面的筆記。遠端或不明確的情況不會開始任何內容。',
    noConsent: '開始前請確認所有人都已同意。',
    modeUnavailable: '此記筆記方式無法使用。',
    ownerChanged: '確認後設定檔已變更，請重新確認。',
    providerChanged: '確認後轉寫服務商已變更，請重新確認。',
    audioNotReady: '錄音前請先完成音訊檢查。'
  },
  testMic: '測試麥克風',
  micWorksRecordingOff: (reason: string) => `麥克風運作正常。錄音仍保持關閉 — ${reason}`,
  start: '開始筆記',
  notesHeading: '筆記',
  notesPlaceholder: '在此輸入筆記，內容保留在本裝置上。',
  notesUnsent: '不會傳送到任何地方。準備好後可複製。',
  copyNotes: '複製筆記',
  discardNotes: '捨棄筆記',
  ownerLocked: (owner: string) => `這些筆記屬於設定檔 ${owner}。切換回去即可檢視。`
} satisfies MeetCopy
