# Korean Desktop and Webapp glossary

Use concise labels and polite, complete sentences for instructions and errors. Tell users where to recover when the source provides a next step.

| English | Korean | Usage |
| --- | --- | --- |
| Approval, approve | 승인 | The user decides whether the requested action may proceed. |
| Allow, deny | 허용, 거부 | Actions in a permission prompt. Use **한 번 허용** for a one-time grant. |
| Allow this session | 이 세션에서 허용 | A grant limited to the current session. Use **이 채팅에서 허용** when the UI explicitly refers to a chat. |
| Read only, read and write | 읽기 전용, 읽기 및 쓰기 | Name both levels clearly in file-access prompts. |
| Sign in, reconnect, disconnect | 로그인, 다시 연결, 연결 해제 | Distinguish signing in from restoring transport and from unlinking an account. |
| First-run setup, resume setup | 에이전트 설정, 설정 이어서 하기 | Use for the initial setup guide and its resume action. |
| Agent, chat, session | 에이전트, 채팅, 세션 | Use **채팅** for a visible conversation and **세션** for a technical or sign-in session. |
| Routine, scheduled job | 루틴, 예약 작업 | Use the destination name established by the active interface. |
| Machine, gateway | 머신, 게이트웨이 | A machine is a host. A gateway routes the agent connection. Use **기기** only for the user's own device (**이 기기**). |
| Queued, running, needs input, failed | 대기 중, 실행 중, 확인 필요, 실패 | Distinguish execution state from a request for user input. |

Keep product and protocol names, model IDs, commands, paths, and interpolation tokens intact. For example, keep **Hermes Agent**, **Nous Portal**, **MCP**, **OAuth**, and `hermes webapp` as written. When a placeholder may contain any name, avoid exposing particle pairs such as `을(를)` in the UI.
