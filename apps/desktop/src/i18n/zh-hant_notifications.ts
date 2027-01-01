// Notification settings copy used when the desktop locale loads.
export const zhHantNotifications = {
  title: '通知',
  intro: '原生桌面通知，與應用程式內提示不同。設定會依裝置保存，每台電腦各自獨立。',
  enableAll: '啟用通知',
  enableAllDesc: '關閉後靜音下方所有通知。',
  focusedHint: '完成提醒僅在 Hermes 位於背景時觸發。',
  kinds: {
    approval: {
      label: '需要核准',
      description: '有指令正在等待你核准或拒絕。'
    },
    input: {
      label: '需要輸入',
      description: 'Hermes 提出了問題，或需要密碼或密鑰。'
    },
    turnDone: {
      label: '回覆就緒',
      description: 'Hermes 在背景時完成了一輪對話。'
    },
    turnError: {
      label: '本輪失敗',
      description: '背景回合錯誤。'
    },
    backgroundDone: {
      label: '背景工作完成',
      description: '背景終端機指令已完成。'
    },
    inbox: {
      label: '排程工作結果',
      description: '排程工作已完成，結果已送達收件匣。'
    },
    credits: {
      label: '額度提醒',
      description: '額度存取被暫停或恢復。'
    },
    plugin: {
      label: '外掛通知',
      description: 'Hermes 在背景時，桌面外掛傳送了通知。'
    }
  },
  browserPermission: {
    title: '瀏覽器通知',
    allow: '允許',
    states: {
      default: '分頁在背景時由此瀏覽器顯示提醒。在你允許之前，只有分頁標題會閃爍。',
      granted: '已允許。此分頁在背景時會顯示提醒，分頁標題也會閃爍。',
      denied: '已在此瀏覽器的網站設定中被封鎖。分頁標題仍會閃爍。',
      insecure: '需要 HTTPS，例如 Tailscale serve。使用一般 HTTP 時只有分頁標題會閃爍。',
      unsupported: '此瀏覽器無法顯示通知。分頁標題仍會閃爍。'
    }
  },
  phonePresence: {
    title: '此電腦（手機通知）',
    description: '此視窗告訴 Hermes 你是否在這裡。如何處理由手機通知外掛決定。',
    unsupported: '在此後端上，手機通知不受你的活動影響。',
    disconnected: '未連線。',
    watchingComputer: (time: string) => `當此視窗中開啟對話時，Hermes 會得知你上次使用這台電腦的時間。上次輸入在 ${time} 前。`,
    watchingWindow: (time: string) => `當此視窗中開啟對話時，Hermes 會得知你上次使用此視窗的時間。上次輸入在 ${time} 前。`,
    watchingWindowNoInput: '當此視窗中開啟對話時，Hermes 會得知你上次使用此視窗的時間。尚未偵測到任何輸入。'
  },
  test: '傳送測試通知',
  testTitle: 'Hermes',
  testBody: '通知運作正常。',
  testSent: '測試已傳送。若沒有出現，請檢查系統通知權限與專注模式／勿擾模式。',
  testUnsupported: '此系統不支援原生通知。',
  muteSoundsTitle: '靜音介面提示音',
  muteSoundsDesc: '關閉自動完成、喚醒詞和思考提示音、觸感回饋以及系統通知聲音。聲音預覽和語音回覆仍會播放。',
  completionSoundTitle: '完成提示音',
  completionSoundDesc: '代理回合結束時播放。可在此選擇預設並預覽。',
  completionSoundPreview: '預覽',
  completionSoundVolumeTitle: '完成提示音音量',
  completionSoundVolumeDesc: '調整代理回合結束時提示音的播放音量。',
  completionSoundWhenTitle: '何時播放完成提示音',
  completionSoundWhenDesc: '選擇在你使用 Hermes 時，回合結束是否也播放提示音。預覽一律會播放。',
  completionSoundWhenAlways: '一律播放',
  completionSoundWhenBackground: '僅當 Hermes 在背景時'
}
