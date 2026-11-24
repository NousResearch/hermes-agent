#!/usr/bin/env bash
# Force WhatsApp to re-deliver the owner's FULL address book to the bridge.
#
# Why this is needed: Baileys stores an app-state version per collection and
# afterwards only ever receives *deltas*. Contacts live in the
# `critical_unblock_low` collection, and on reconnect (accountSyncCounter > 0)
# Baileys skips the initial sync entirely — so a contact the owner saved before
# the bridge started listening is never re-delivered, and the "friend" tier
# silently stays empty.
#
# Deleting the version file makes the next resync request a snapshot instead of
# a delta, replaying the whole address book. The `app-state-sync-key-*.json`
# files are the sync decryption keys and MUST NOT be deleted.
#
# Usage: scripts/whatsapp-force-contact-sync.sh
set -euo pipefail

HERMES_HOME="${HERMES_HOME:-$HOME/.hermes}"
SESSION_DIR="${WHATSAPP_SESSION_DIR:-$HERMES_HOME/whatsapp/session}"
VERSION_FILE="$SESSION_DIR/app-state-sync-version-critical_unblock_low.json"

if [[ ! -d "$SESSION_DIR" ]]; then
  echo "error: session dir not found: $SESSION_DIR" >&2
  exit 1
fi

echo "Stopping gateway..."
systemctl --user stop hermes-gateway 2>/dev/null || true
sleep 2

if [[ -f "$VERSION_FILE" ]]; then
  echo "Resetting contact collection version: $(basename "$VERSION_FILE")"
  rm -f "$VERSION_FILE"
else
  echo "Contact collection version already absent (nothing to reset)."
fi

# Clear the learned book so the test measures ONLY what this resync delivers.
# (A polluted book would silently look like success.)
BOOK_CLEAR="${WHATSAPP_CLEAR_CONTACT_BOOK:-1}"
if [[ "$BOOK_CLEAR" == "1" ]]; then
  echo "Clearing learned contact book (set WHATSAPP_CLEAR_CONTACT_BOOK=0 to keep)."
  rm -f "$HERMES_HOME/whatsapp/saved_contacts.json"
fi

echo "Starting gateway (bridge will request a full snapshot on connect)..."
systemctl --user start hermes-gateway

echo "Waiting for sync..."
sleep 45

BOOK="$HERMES_HOME/whatsapp/saved_contacts.json"
if [[ -f "$BOOK" ]]; then
  python3 - "$BOOK" <<'PY'
import json, sys
saved = json.load(open(sys.argv[1])).get("saved") or []
print(f"Contact book now holds {len(saved)} identifier(s).")
if saved:
    print("sample:", saved[:12])
PY
else
  echo "Contact book still empty — the server may not have returned a snapshot."
  echo "Check: journalctl --user -u hermes-gateway | grep -i contact"
fi
