# Daily Brief (Gmail + Calendar)

Produce an action-oriented start-of-day or next-day brief from Gmail and Google Calendar. Load this reference when the user asks for a morning brief, "what's on my calendar and what email needs attention," meeting preparation, or tomorrow's deadlines and conflicts. The main SKILL.md owns the commands; this reference owns the brief-composition procedure.

Credit: workflow contributed by Ben Barclay (benbarclay).

## Procedure

### 1. Resolve day and identity

Confirm Google account, timezone, and target local day. Use an explicit half-open window `[day_start, next_day_start)` in the account's timezone rather than vague "today" filters — the account timezone and the machine timezone are frequently different. Done when the exact UTC and local window are stated.

### 2. Fetch calendar events

Retrieve all calendars in scope, including accepted and tentative meetings, all-day events, travel/holds, location/video links, organizers, and attendee status. Detect overlaps and unrealistic travel gaps between consecutive events. Done when pagination is complete and declined/cancelled events are excluded intentionally.

### 3. Fetch relevant Gmail threads

Search a bounded recent window plus messages connected to meeting participants, subjects, projects, and explicit deadlines (see `gmail-search-syntax.md` for operators). Read full relevant threads. Do not dump every unread newsletter into the brief. Done when each included email changes preparation, priority, or follow-up.

### 4. Link mail to meetings

Match by thread references, participant addresses, company/domain, event title, and project context. Treat fuzzy matches as suggestions, not facts — one shared keyword is not an association. Extract promised documents, unanswered questions, pre-read links, and decisions needed. Done when each meeting has either preparation items or an explicit "no preparation found."

### 4b. Relationship context (optional)

Only when the user has said which other sources may explain who a sender is (their CRM's command-line export, Drive), add why an urgent sender matters now. Write those lookups to a sources file, one read-only command each, with `{sender}` where the sender's address goes, and run the helper on the message. The helper runs each command itself, so a lookup that has lost access shows up as lost:

```bash
$GAPI gmail get MESSAGE_ID > msg.json
python ${HERMES_HOME:-$HOME/.hermes}/skills/productivity/google-workspace/scripts/relationship_context.py \
  --message msg.json --sources sources.json
```

```json
{"sources": [
  {"name": "crm", "argv": ["python", "/path/to/the/users/crm_lookup.py", "--email", "{sender}"]},
  {"name": "drive", "argv": ["python", "/path/to/google_api.py", "drive", "search", "{sender}", "--max", "5"], "keyed_by": "sender"}
]}
```

Each command prints a JSON list of records (`account`, `emails`, `domains`, `kind`: deal / commitment / interaction, `title`, `status`, `date`, `url`); Drive search output is read as documents. The helper links a record only when the record itself lists the sender's exact address. A company domain (shared or not), a display name and a company named in the message never link; accounts on the sender's domain are named under "Not linked" instead. A source marked `"keyed_by": "sender"` is a search for the address, so its hits are listed apart as unverified mentions, never as context. The helper prints the new message, then the linked prior commitment, open deal and last interaction (only a recorded interaction counts, never a document edit or a commitment's date), each with its source, date and link, then one line per source. A lookup that fails or has lost access contributes nothing, not even in its error line, and is named (`NO ACCESS (signed out or revoked) - context removed`). Quote that section as it is, under the email item, and say "email only" when nothing linked. Done when every context line in the brief names a source and a date.

### 5. Build the brief

Use this order:

1. Schedule at a glance
2. Conflicts and tight transitions
3. Meetings requiring preparation
4. Urgent mail and deadlines
5. Follow-ups owed by the user
6. Waiting on others
7. Data coverage or connector failures

Rank by consequence and time, not message count. Done when each included item has a clear preparation, deadline, conflict, or follow-up reason.

### 6. Offer bounded actions

Draft replies, create calendar holds, or add tasks only after presenting them — a brief request is not authorization to mutate. Apply approved actions with the main skill's commands, then read them back. Done when every approved mutation has a Google object ID/link and correct time/recipient.

## Pitfalls

- Mixing account timezone with the machine timezone.
- Hiding all-day commitments below timed meetings.
- Treating tentative meetings as confirmed.
- Associating an email to a meeting from one shared keyword alone.
- Creating calendar events while the user only requested a brief.
- Joining a sender to a client because of a company name or domain; only the relationship helper's exact-address links count.
- Mixing relationship context into the summary of the new message, or keeping context from a source that just failed.

## Verification

- [ ] The day window and calendars covered are stated, or gaps are named.
- [ ] Every prep item, deadline, and conflict traces to a specific event or thread.
- [ ] No mutation happened without presentation and approval; approved writes were read back.
