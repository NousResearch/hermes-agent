import type { MeetCopy } from './types_meet'

export const zhMeet = {
  menuItem: '会议笔记…',
  title: '会议笔记',
  description: '为同一房间内的对话记录无机器人笔记。开始之前不会录制、安装或发送任何内容，笔记也不会自动发送。',
  modesHeading: '记笔记的方式',
  modes: {
    typedNotes: '手动输入笔记',
    localMic: '麦克风录音，仅保存在本设备内存中',
    localCall: '在线通话音频',
    cloudTranscription: '云端转写',
    joiningBot: '会议机器人'
  },
  destination: {
    thisDevice: '保留在本设备上',
    externalService: '发送到外部服务',
    meetingParticipants: '以可见参与者身份加入会议'
  },
  permission: {
    microphone: '麦克风',
    systemAudio: '系统音频',
    meetingAdmission: '会议准入',
    externalAccount: '外部账户'
  },
  permissionsNone: '无需权限',
  providerLabel: (name: string) => `使用 ${name}`,
  reason: {
    noLocalRecorder: '已关闭：Hermes 暂无设备端会议录音',
    noCallCapturePlugin: '已关闭：没有已安装的插件可采集通话音频',
    callCaptureInPlugin: (name: string) => `请从 ${name} 开始`,
    cloudOffByDefault: '已关闭：不会从这里启动云端转写',
    botOffByDefault: '已关闭：不会从这里让机器人加入会议'
  },
  settingHeading: '大家在哪里？',
  settingInRoom: '所有人都在这个房间里',
  settingRemote: '有人远程加入',
  settingUnsure: '不确定',
  consentLabel: '在场所有人都同意记录笔记',
  recordingConsentLabel: '在场所有人均已同意录音和记笔记',
  refusal: {
    notInRoom: '这里只能开始面对面的笔记。远程或不明确的情况不会开始任何内容。',
    noConsent: '开始前请确认所有人都已同意。',
    modeUnavailable: '此记笔记方式不可用。',
    ownerChanged: '确认后配置文件已更改，请重新确认。',
    providerChanged: '确认后转写服务商已更改，请重新确认。',
    audioNotReady: '录音前请先完成音频检查。'
  },
  testMic: '测试麦克风',
  micWorksRecordingOff: (reason: string) => `麦克风工作正常。录音仍保持关闭 — ${reason}`,
  start: '开始笔记',
  notesHeading: '笔记',
  notesPlaceholder: '在此输入笔记，内容保留在本设备上。',
  notesUnsent: '不会发送到任何地方。准备好后可复制。',
  copyNotes: '复制笔记',
  discardNotes: '丢弃笔记',
  ownerLocked: (owner: string) => `这些笔记属于配置文件 ${owner}。切换回去即可查看。`,
  routeMismatch: (agent: string) =>
    `此对话属于配置文件 ${agent}，而不是此窗口的活动配置文件。会议笔记在此处保持关闭：请从活动配置文件的对话中打开，或先切换到 ${agent}。`,
  startRecording: '开始录音和笔记',
  recording: {
    heading: '麦克风录音',
    destination: '去向：仅本设备内存。不转写、不上传、不发送给任何模型。',
    state: {
      starting: '正在开始…',
      recording: '正在录音',
      paused: '已暂停',
      stopped: '已停止',
      failed: '失败'
    },
    pause: '暂停',
    resume: '继续',
    stop: '停止',
    discard: '丢弃录音',
    playback: '播放录音',
    receipt: (duration: string, size: string) => `已录制 ${duration} 麦克风音频（${size}），保存在本设备内存中。未转写。待上传：0。`,
    stopCause: {
      user: '由你停止。',
      hidden: '因窗口被隐藏而停止。',
      sleep: '因电脑休眠或锁定而停止。',
      ownerChanged: '因智能体或网关变更而停止。',
      disconnected: '因网关断开而停止。',
      deviceEnded: '因麦克风断开而停止。',
      limit: '已达到内存大小或时长上限而停止。',
      silence: '因长时间静音而停止。',
      failed: '录音失败，未保留任何内容。'
    },
    dismissWarning: '关闭会议笔记将丢弃此录音，不会保存任何内容。',
    discardedNotice: '关闭会议笔记时已丢弃录音，未保存或发送任何内容。',
    ownerLocked: (profile: string) => `要查看这段录音，请切换回原连接上的 ${profile} 配置文件。`,
    quiet: {
      toggle: '麦克风持续安静时先提醒我，然后停止录音',
      stopAfterLabel: '停止时间',
      minutes: minutes => `${minutes} 分钟`,
      explain: '除非你开启，否则保持关闭。Hermes 只检查本次录音中传到这个麦克风的声音大小，无法判断是否有其他人在说话。停止前 1 分钟会提醒你，暂停时安静计时也会暂停。',
      active: minutes => `安静停止已开启：此麦克风安静 ${minutes - 1} 分钟后提醒，${minutes} 分钟后停止。`,
      warning: stopIn => `此麦克风已安静一段时间。除非你继续录音，录音将在 ${stopIn} 后停止。`,
      keepRecording: '继续录音',
      unavailable: '本次录音的安静停止已关闭：无法测量麦克风音量。',
      stopped: minutes => `按你开始前的选择，此麦克风安静 ${minutes} 分钟后已停止。`
    }
  },
  reminder: {
    optIn: '通话开始时提醒我',
    optInDetail: '当此代理的会议或日历插件报告通话开始时，提示打开会议笔记。不会录音，也不会加入通话。',
    titled: (title: string) => `${title} 即将开始`,
    untitled: '通话即将开始',
    detail: (source: string) => `由 ${source} 报告。打开会议笔记？`,
    openNotes: '打开笔记',
    decline: '暂不',
    unsupported: '此网关无法发送通话提醒。请更新该网关上的 Hermes 后再使用。',
    failed: '无法开启通话提醒。网关重新连接后 Hermes 会重试。'
  }
} satisfies MeetCopy
