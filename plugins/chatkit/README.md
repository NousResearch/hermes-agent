# Hermes ChatKit

ChatKit is an optional plugin that serves the [ChatKit](https://developers.openai.com/api/docs/guides/custom-chatkit) server protocol for Hermes Agent. A ChatKit client calls the adapter over HTTP, and the adapter runs each conversation as a Hermes session through the Webapp's native gateway WebSocket. Hermes stores messages, submission receipts and active turns. The adapter keeps no state of its own.

## Install

Use Hermes 0.23.3 or later and install `uv`. The first launch creates a Python 3.11 environment in the selected profile's cache and installs the runtime dependencies pinned in `uv.lock`. Enable the plugin in the Hermes profile that should get the command:

```sh
hermes -p my-profile plugins enable chatkit
```

Omit `-p my-profile` when you use the default profile. User-installed copies use Hermes's default `plugins.isolation: in_process` for their CLI command. [Hermes plugin chat clients](https://hermes-agent.nousresearch.com/docs/user-guide/features/plugins#a-plugin-with-its-own-chat-client)

## Serve ChatKit

Enable the [Hermes Webapp](https://github.com/NousResearch/hermes-agent/blob/aeb5a071069dbd85d85f2c8d44337f16df29d475/website/docs/reference/cli-commands.md#hermes-webapp) on the gateway, then start the adapter against it:

```sh
hermes chatkit --upstream https://hermes.example.com --port 8765
```

`--upstream` is the Webapp base URL: HTTPS, or HTTP over loopback. The adapter serves `POST /chatkit` on `127.0.0.1` at `--port` (default 8765). It uses the same one-use socket ticket endpoint as the Webapp, so the Webapp's ingress must also forward WebSocket upgrades on `/api/ws`. The adapter verifies both HTTPS and WSS certificates. Use the system trust store or the standard `SSL_CERT_FILE` setting if the Webapp uses a private CA.

Every request must carry a Hermes Webapp credential in `Authorization: Bearer`, the same credential the Webapp accepts. Requests without one are refused with 401. A bearer credential grants the Webapp's operator access. For separate tenants, run each tenant's Hermes instance under a separate OS user or in a separate container. [Hermes isolation guidance](https://hermes-agent.nousresearch.com/docs/user-guide/features/web-dashboard#managing-multiple-profiles)

To put the adapter behind your frontend's HTTPS origin:

1. Set `CHATKIT_PUBLIC_ORIGIN` to the frontend HTTPS origin.
2. Have the frontend's server authenticate its own users and forward the Hermes credential to `POST /chatkit`. Keep the credential on the server.
3. Preserve the frontend's `Host`, set `X-Forwarded-Proto` from the proxy's TLS connection, and disable SSE response buffering. In a private network, `CHATKIT_BIND_HOST=0.0.0.0` opts into binding the network interface. Set `FORWARDED_ALLOW_IPS` to the trusted proxy address or subnet and publish only the proxy.

## ChatKit client contract

- Messages are text, optionally with images. Upload each image with ChatKit's direct upload (`uploadStrategy: {type: "direct", uploadUrl: "<adapter>/chatkit/attachments"}`): a multipart `POST /chatkit/attachments` with a `file` field and the same `Authorization: Bearer` credential. PNG, JPEG, GIF and WebP up to 25 MB are accepted (by their bytes, not the declared type); other files are refused. The adapter stores the image through the Webapp's `/api/chat/image-upload` and returns a ChatKit file attachment whose ID names Hermes's staged copy, so an upload still works after an adapter restart. A message carries up to ten images, which Hermes admits with the turn and keeps with its receipt. Reopened history shows what the user typed, without the image notes Hermes adds for the model, and lists the images.
- Send a unique `X-Submission-ID` with `threads.create` and `threads.add_user_message`. Retry an unacknowledged send with the same key and payload: Hermes's own creation and prompt receipts make the retry return the original thread and turn, including its answer if the turn already finished. A different payload under a used key is refused.
- Read persisted history with `threads.get_by_id` or `items.list`. Use `threads.custom_action` with action type `hermes.resume` and the last `turn_id` from the `hermes.turn` client effect to follow that turn again, even if it finished while the client was away. If the client is showing an approval card, also pass its `approval_id` so the adapter can remove it after a decision or Stop. Hermes's event replay is bounded. If the initial deltas have expired, the adapter waits for the persisted final answer.
- Answers stream as Hermes writes them, including on a resend that picks up a running turn.
- Retry (`threads.retry_after_item` on a user message) needs its own `X-Submission-ID`. Hermes rewinds the conversation to that message and answers it again, so its transcript keeps the message once with the new answer. A resend of the same retry follows that answer; a new key retries again. A retry while Hermes is still answering in the thread is refused.
- Reopening a thread while Hermes is still answering shows the answer so far and a card to **Show live answer** (`hermes.resume` from that card) or **Stop**. A queued message shows too. When a long answer has outgrown Hermes's bounded replay, the part still available is shown after "…", and the saved answer replaces it when the turn ends.
- Hermes queues overlapping sends in a conversation. While a turn is running or queued, its stream shows a Stop card whose button stops exactly that turn (`hermes.stop` with its `turn_id`), including a queued one. A stale Stop cannot interrupt a later turn. Closing a stream only detaches the viewer.
- When Hermes holds a tool for approval, the stream shows an approval card. Its buttons send `hermes.approve` with a choice of `once` or `deny`; Hermes checks the current prompt and execution generation. A resend of the same submission shows a waiting approval again.
- `threads.delete` archives the Hermes session, so its transcript stays available on the gateway.

## Verify

From the source checkout:

```sh
uv --no-config sync --project plugins/chatkit --locked
env -u __HERMES_ACTIVATED HERMES_PYTHON="$PWD/plugins/chatkit/.venv/bin/python" scripts/run_tests.sh plugins/chatkit/tests/
```
