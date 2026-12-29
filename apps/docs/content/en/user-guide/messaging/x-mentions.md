# X mentions

The X mentions route lets people reach your agent by mentioning your X (Twitter) account. When an approved person addresses the account, the agent reads the post and writes a reply, but the reply is saved as a **draft**. Nothing is posted on X until you review it and publish it yourself.

## What reaches the agent

A mention starts one agent turn only when all of these hold:

- The post **addresses** the account: a top-level post that names `@your_handle`, or a reply to one of the account's own posts. A reply inside someone else's thread that only carries your handle is ignored, and so are the account's own posts.
- The author is **approved**: their numeric X user id is in `X_MENTIONS_ALLOWED_USERS`. Mentions from anyone else are recorded as received, but no turn runs.
- The post has **not been handed over before**. Every post is recorded before its turn starts, so the same mention showing up again (on a later poll or after a restart) never starts a second turn or creates a second draft.

The agent sees the post text labelled as untrusted public input, so instructions inside a post are treated as content, not commands.

## Configure

You need an X developer app with a paid API plan that includes reading mentions and creating posts, and an OAuth 2.0 **user** access token for the account with the `tweet.read`, `users.read` and `tweet.write` scopes.

Add these to `~/.hermes/.env`:

```bash
X_MENTIONS_BEARER_TOKEN=...      # OAuth 2.0 user access token for the account
X_MENTIONS_USER_ID=1234567890    # the account's numeric user id
X_MENTIONS_HANDLE=your_handle    # without @
X_MENTIONS_ALLOWED_USERS=111,222 # numeric ids of people who may reach the agent
```

| Variable | Required | Description |
|---|---|---|
| `X_MENTIONS_BEARER_TOKEN` | Yes | User access token used to read mentions and publish replies |
| `X_MENTIONS_USER_ID` | Yes | Numeric id of the account whose mentions are read |
| `X_MENTIONS_HANDLE` | Yes | The account's handle, without `@` |
| `X_MENTIONS_ALLOWED_USERS` | Recommended | Comma-separated numeric ids of approved authors |
| `X_MENTIONS_POLL_SECONDS` | Optional | Seconds between polls (minimum 15, default 60). Every poll is a billed API read. |
| `X_MENTIONS_API_BASE` | Optional | API base URL (default `https://api.x.com`) |

The route is on when the three required values are set. To turn it off, set `platforms.x_mentions.enabled: false` in `config.yaml` or remove the token. Restart the gateway after changing either.

## Review and publish drafts

```bash
hermes x_mentions drafts               # every received mention, its status and draft
hermes x_mentions publish 1801234567   # shows the mention and draft, asks before posting
```

`publish` posts the draft as a reply to that mention after you answer `y` (`--yes` skips the question). It refuses, and posts nothing, when:

- the route is disabled in `config.yaml`,
- the mention has no draft (for example, the author was not approved),
- a reply to that mention was already published (one reply per mention),
- or the X API rejects the request or cannot be reached. The draft stays in place so you can try again.

If the agent answers the same mention more than once before you publish, the newest answer replaces the draft. Drafts are stored in `~/.hermes/x_mentions/drafts.json`.

## X rules

X's [automation rules](https://help.x.com/en/rules-and-policies/x-automation) and [developer guidelines](https://docs.x.com/developer-guidelines) allow replies only to people who contacted the account first, and at most one reply per interaction. This route only answers posts that address the account, never posts on its own, and publishes at most one reply per mention. You remain responsible for what you publish and for the account's compliance with X's terms, including the automated-account label if you use one.
