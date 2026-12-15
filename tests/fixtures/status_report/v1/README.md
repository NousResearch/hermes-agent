# Gateway status report, contract v1

What a gateway sends when its launch environment carries `GATEWAY_STATUS_REPORT_URL`
(`gateway/status_report/`). The tests in `tests/gateway/status_report/` check the real request
against these files, so a receiver can copy this folder as its test vectors.

## Request

`POST <the URL without its credential>` with `Content-Type: application/json`,
`Authorization: Bearer <credential>` and `User-Agent: hermes-gateway-status-report/1`. The
credential is the value of the `t` query parameter of the stamped URL; it is moved into the header
and never sent in the URL. Every report opens its own connection, and a redirect is not followed.

| Field | Type | Meaning |
| --- | --- | --- |
| `v` | `1` | Contract version. |
| `kind` | `"beat"` or `"goodbye"` | `beat` at the report interval (120 s unless the receiver says otherwise, 10% jitter), and once more when the gateway begins to stop (below); `goodbye` once when the gateway suspends its own machine, started just before it asks for the suspend and not waited for. |
| `seq` | integer | Starts at 1 and grows with every report of this process. It can skip numbers: a report that was built and then not sent keeps its number. A quick retry re-sends the same body with the same `seq`. Ignore a report whose `seq` is not above the last one stored for the same `boot_id`. |
| `boot_id` | 32 hex characters | Random per gateway process start. |
| `status.gateway_running` | boolean | `true`: the gateway process itself sends the report. `false` only in the last beat of a gateway that is stopping (below). |
| `status.gateway_state` | string or null | Lifecycle state (`starting`, `running`, `draining`, ...). |
| `status.gateway_exit_reason` | string or null | A bounded code, never free text. |
| `status.gateway_platforms` | object | Platform key to `{"state", "error_code"}`; `error_code` only when one is set. Keys are the ones the public `/api/status` shows: `<platform>`, or `<profile>:<platform>` for a platform served for another profile. |
| `status.nous_session_valid` | `"valid"`, `"terminal"` or `"unknown"` | Optional. |
| `status.version` | string, at most 64 characters | Optional. The release version the public `/api/status` shows. |
| `status.memory` | object | Optional. Always these five keys: `pressure` (`"ok"`, `"elevated"`, `"critical"` or `"unknown"`), `system_total_mb` and `system_available_mb` (whole megabytes or null), `last_boot_suspected_oom` (boolean), `boot_id` (string of at most 64 characters or null: when this gateway life started; compare it, never parse it, and it is not the report's `boot_id`). |
| `status.disk` | object | Optional. One key: `pressure`, the same four levels, for the volume that holds the Hermes home. |

`beat.json` carries every field, `beat-minimal.json` the smallest body, `goodbye.json` a goodbye,
`beat-stopping.json` the last beat of a gateway that is stopping. Nothing else is sent.

`version`, `memory` and `disk` were added after the first v1 senders shipped, so a receiver must
accept a report without them, and a sender leaves out any of the three it could not read. They are
what the dashboard's public `/api/status` body carries under the same names, with `memory` and
`disk` cut to the keys above.

A gateway that begins to stop, for a restart or for good, tries one last beat:
`status.gateway_running` is `false` and `status.gateway_state` is `draining`, whatever the gateway
is still finishing. It is one attempt with a three-second limit and no retry, so it is not sure to
arrive. It is skipped while a `wait` or a `backoff` is running and while a goodbye's silence lasts
(the machine is then going to sleep, which the goodbye has said), and no goodbye follows it. A
gateway that ends without stopping (`SIGKILL`, a crash, a machine that loses power) sends none, and
neither does one that is not the sender, so a stop can still show only as silence. After a restart
the new process, with a new `boot_id`, reports as soon as it is the sender, so the two can arrive
seconds apart, and the last beat of the old process can arrive after it.

## Response

`responses.json` lists each case and what the sender does next (`then`):

| `then` | Sender behaviour |
| --- | --- |
| `next_interval` | The next report goes out at the report interval in force (`interval_s` until a stored reply sets another). |
| `told_interval` | A stored reply set the report interval: the next report, and every later one, goes out after `wait_s` seconds until another stored reply says otherwise. |
| `wait` | The next report goes out after `wait_s` seconds (`Retry-After`, at most `retry_after_max_s`). |
| `backoff` | The credential was rejected: wait `rejected_backoff_s[n]` after the n-th rejection in a row; a stored report resets it. |
| `quick_retry` | One retry after `quick_retry_s`, then the normal interval. A network error or timeout behaves the same. |

The reply body is never read. A stored reply (`2xx`) may carry `Report-Interval: <seconds>`, a positive
whole number: from then on the sender reports at that interval, kept within `interval_min_s` and
`interval_max_s`, with the same jitter. A stored reply without a valid one sets the interval back to
`interval_s`; the header on any other reply is ignored. The interval is held in memory only: every
process starts at `interval_s`, and its first report goes out at once.

A goodbye is sent once, with a short timeout and no retry, and is skipped while a `wait` or a
`backoff` is running. No beat follows it for up to `goodbye_quiet_s` seconds. A sender whose
suspend was not accepted, or that sees its wall clock jump as it does when its machine resumes,
ends that silence with a beat; the beat waits for the goodbye's reply, for at most the goodbye's
timeout. A beat after a goodbye means the gateway is still, or again, running. A `wait` or
`backoff` asked for in the goodbye's reply holds the next beat as it would after a beat.
