# OneDrive separation while retaining cloud copies

## 1. Establish scope and baseline

Separate stopping known-folder backup, unlinking the client, and deleting cloud
files; none implies the others. For local-first separation with cloud
retention, leave source copies intact and do not choose a UI option that
removes them from OneDrive.

Read native Manage backup state and `HKCU\Software\Microsoft\Windows\
CurrentVersion\Explorer\User Shell Folders` using the actual value names:
`Desktop`, `Personal` (Documents), and `My Pictures`. Query values rather than
constructing registry names from display labels.

Consult current Microsoft folder-backup guidance first:
https://support.microsoft.com/en-us/office/back-up-your-folders-with-onedrive-d61a7930-a6fb-4b95-b28a-6552e77c3057

## 2. Preserve each folder before changing its backup setting

1. Inventory relative paths, sizes, modification times, availability
   attributes, empty directories, scan errors, and links.
2. Copy only the approved scope outside the sync root; read required
   cloud-only files while the client remains available. Never overwrite
   differing local files.
3. Use a durable per-file journal and verify SHA-256 of source and destination.
   On resume, validate existing outputs rather than treating existence as
   success.
4. Re-enumerate live membership against the journal and check source drift
   before each folder's cutover.

## 3. Stop backup through the native UI

For a client exposing these labels, the verified per-folder sequence is:

`Settings → Sync and backup → Manage backup → folder toggle → Stop backup and
choose where to keep files → Only in OneDrive → Continue`.

Use **Only in OneDrive** only after making independent verified local copies:
it retains the existing cloud copy. **Only on my PC** removes files from
OneDrive and is incompatible with keeping cloud copies — re-read the live
wording; client releases differ.

Do not explore a stop-backup dialog before preservation is ready. Treat
Cancel/Dismiss/close as unverified until reading back state. A generated "Where
are my files" shortcut is navigation, not evidence that local files were
preserved. Handle each folder independently.

## 4. Verify local independence and navigation

Inspect local `.lnk` TargetPath, Arguments, WorkingDirectory, and IconLocation
via `WScript.Shell.CreateShortcut`. Change only verified old-prefix references,
then reopen and read back. For text launchers, patch the exact local project
path after reading the file; separate historical export scripts from active
launchers.

Verify that new Desktop/Documents/Pictures writes resolve outside the sync
root. Report client backup state, shell routing, preserved files, intentional
changes, and untested dependencies separately.

## 5. Perform cleanup as a separate phase

Use verified local copies for archive/duplicate analysis instead of reading
cloud placeholders again. Group candidate duplicates by size and full hash;
compare every decompressed archive member with its retained counterpart.
Present the bounded deletion batch with exact paths, retained counterparts,
counts/sizes, and whether deletion affects PC, cloud, or both. Do not empty
recycle bins without separate irreversible-deletion approval.

## Low-level repair boundaries

Stopping the process or disabling startup does not stop known-folder backup,
migrate files, or reclaim cloud quota. A registry-only repair needs a diagnosed
failure, rollback, and separate read-back of native configuration. Never
suppress registry errors or print success based solely on issuing writes. In
particular, writing values named `Documents` and `Pictures` is not a substitute
for the actual `Personal` and `My Pictures` values.
