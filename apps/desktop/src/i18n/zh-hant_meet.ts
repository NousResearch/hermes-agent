import type { MeetCopy } from './types_meet'

export const zhHantMeet = {
  menuItem: '會議筆記…',
  title: '會議筆記',
  description: '為同一房間內的對話記錄無機器人筆記。開始之前不會錄製、安裝或傳送任何內容，筆記也不會自動傳送。',
  modesHeading: '記筆記的方式',
  modes: {
    typedNotes: '手動輸入筆記',
    localMic: '麥克風錄音，僅保存在本裝置記憶體中',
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
    noLocalRecorder: '已關閉：Hermes 尚無裝置端會議錄音',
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
  recordingConsentLabel: '在場所有人均已同意錄音和做筆記',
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
  ownerLocked: (owner: string) => `這些筆記屬於設定檔 ${owner}。切換回去即可檢視。`,
  routeMismatch: (agent: string) =>
    `此對話屬於設定檔 ${agent}，而不是此視窗的作用中設定檔。會議筆記在此保持關閉：請從作用中設定檔的對話開啟，或先切換到 ${agent}。`,
  startRecording: '開始錄音和筆記',
  recording: {
    heading: '麥克風錄音',
    destination: '去向：僅本裝置記憶體。不轉寫、不上傳、不傳送給任何模型。',
    state: {
      starting: '正在開始…',
      recording: '正在錄音',
      paused: '已暫停',
      stopped: '已停止',
      failed: '失敗'
    },
    pause: '暫停',
    resume: '繼續',
    stop: '停止',
    discard: '捨棄錄音',
    playback: '播放錄音',
    receipt: (duration: string, size: string) => `已錄製 ${duration} 麥克風音訊（${size}），保存在本裝置記憶體中。未轉寫。待上傳：0。`,
    stopCause: {
      user: '由你停止。',
      hidden: '因視窗被隱藏而停止。',
      sleep: '因電腦睡眠或鎖定而停止。',
      ownerChanged: '因代理或閘道變更而停止。',
      disconnected: '因閘道中斷連線而停止。',
      deviceEnded: '因麥克風中斷而停止。',
      limit: '已達到記憶體大小或時長上限而停止。',
      silence: '因長時間靜音而停止。',
      failed: '錄音失敗，未保留任何內容。'
    },
    dismissWarning: '關閉會議筆記將捨棄此錄音，不會儲存任何內容。',
    discardedNotice: '關閉會議筆記時已捨棄錄音，未儲存或傳送任何內容。',
    ownerLocked: (profile: string) => `若要查看這段錄音，請切換回原連線上的 ${profile} 設定檔。`,
    quiet: {
      toggle: '麥克風持續安靜時先提醒我，然後停止錄音',
      stopAfterLabel: '停止時間',
      minutes: minutes => `${minutes} 分鐘`,
      explain: '除非你開啟，否則保持關閉。Hermes 只檢查本次錄音中傳到這個麥克風的聲音大小，無法判斷是否有其他人在說話。停止前 1 分鐘會提醒你，暫停時安靜計時也會暫停。',
      active: minutes => `安靜停止已開啟：此麥克風安靜 ${minutes - 1} 分鐘後提醒，${minutes} 分鐘後停止。`,
      warning: stopIn => `此麥克風已安靜一段時間。除非你繼續錄音，錄音將在 ${stopIn} 後停止。`,
      keepRecording: '繼續錄音',
      unavailable: '本次錄音的安靜停止已關閉：無法測量麥克風音量。',
      stopped: minutes => `依你開始前的選擇，此麥克風安靜 ${minutes} 分鐘後已停止。`
    }
  },
  reminder: {
    optIn: '通話開始時提醒我',
    optInDetail: '當此代理的會議或行事曆外掛回報通話開始時，提示開啟會議筆記。不會錄音，也不會加入通話。',
    titled: (title: string) => `${title} 即將開始`,
    untitled: '通話即將開始',
    detail: (source: string) => `由 ${source} 回報。開啟會議筆記？`,
    openNotes: '開啟筆記',
    decline: '暫不',
    unsupported: '此閘道無法傳送通話提醒。請更新該閘道上的 Hermes 後再使用。',
    failed: '無法開啟通話提醒。閘道重新連線後 Hermes 會重試。'
  }
} satisfies MeetCopy
