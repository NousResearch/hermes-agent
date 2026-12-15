import type { MeetCopy } from './types_meet'

export const zhMeet = {
  menuItem: '会议笔记…',
  title: '会议笔记',
  description: '为同一房间内的对话记录无机器人笔记。开始之前不会录制、安装或发送任何内容，笔记也不会自动发送。',
  modesHeading: '记笔记的方式',
  modes: {
    typedNotes: '手动输入笔记',
    localMic: '麦克风，在本设备上转写',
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
    localTranscriptionUnverified: '已关闭：无法确认转写保留在本设备上',
    noLocalRecorder: '已关闭：Hermes 暂无设备端会议录音',
    transcriptionOnGateway: '已关闭：转写在 Hermes 网关上运行，而不是本设备',
    transcriptionHosted: '已关闭：转写使用托管服务商',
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
  ownerLocked: (owner: string) => `这些笔记属于配置文件 ${owner}。切换回去即可查看。`
} satisfies MeetCopy
