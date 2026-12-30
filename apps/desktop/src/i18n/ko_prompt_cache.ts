import type { PromptCacheCopy } from './types_prompt_cache'

export const koPromptCache: PromptCacheCopy = {
  live: '캐시 유효',
  cold: '캐시 만료',
  liveTitle: until =>
    `프롬프트 캐시가 ${until}까지 유효합니다 — 다음 메시지가 이를 재사용하므로 비용이 줄고 더 빨리 시작됩니다`,
  coldTitle: '프롬프트 캐시가 만료되었습니다 — 다음 메시지는 전체 프롬프트를 정가로 다시 처리합니다',
  toggle: '프롬프트 캐시',
  unknown: '캐시',
  unknownTitle: '이 경로는 프롬프트 캐시 유지 시간을 알려주지 않습니다 — 열면 마지막 캐시 미스를 볼 수 있습니다',
  missHeading: '마지막 캐시 미스',
  missNone: '이 대화에는 아직 캐시 미스가 없습니다.',
  missReplyUnreported: '최근 응답에서 캐시 읽기를 보고하지 않았습니다.',
  missUnreported: '이 공급자는 캐시 읽기를 보고하지 않아 미스를 확인할 수 없습니다.',
  missCounts: (expected, surprises) => `예상된 재구축: ${expected} · 예상 밖 미스: ${surprises}`,
  missLastTokens: (read, written) => `읽기 ${read} · 쓰기 ${written} 토큰(공급자 보고)`,
  missWriteUnknown: '보고 없음',
  missWritten: tokens => `예상 밖 미스로 ${tokens} 토큰을 다시 씀(공급자 보고)`,
  missRecached: tokens => `약 ${tokens} 토큰을 캐시에서 읽지 못함(Hermes 추정)`,
  scopeMain: '범위: 이 대화. 연결 유지 요청은 세지 않습니다.',
  scopeChild: '범위: 이 서브에이전트. 연결 유지 요청은 세지 않습니다.',
  missChildren: (expected, surprises) => `서브에이전트: 예상 ${expected} · 예상 밖 ${surprises}`,
  missCause: {
    compaction: '대화 압축',
    route_change: '모델 또는 경로 전환',
    new_session: '새 대화',
    tools_changed: '도구 목록 변경',
    system_changed: '시스템 프롬프트 변경',
    history_changed: '이전 메시지 변경',
    effort_changed: '추론 강도 변경',
    thinking_changed: '사고 모드 변경',
    expired: '캐시 만료',
    upstream_changed: '다른 업스트림이 처리함',
    scope_changed: '캐시 범위 변경',
    unexplained: 'Hermes 쪽에서는 변경 없음'
  },
  missConfidence: {
    expected: '예상됨',
    likely: '유력',
    possible: '가능',
    unknown: '원인 불명'
  }
}
