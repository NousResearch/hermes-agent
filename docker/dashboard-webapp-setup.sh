#!/command/with-contenv sh
# shellcheck shell=sh
# HERMES_DASHBOARD=1: point the gateway's Webapp at the dashboard's address
# (HERMES_DASHBOARD_HOST/PORT) instead of starting `hermes dashboard`.
#
# Called by /etc/cont-init.d/02-reconcile-profiles before it starts any
# gateway, so the gateway's first start already reads the address. The
# settings go into the managed overlay /etc/hermes/config.yaml on the
# container's own filesystem; the data volume's config.yaml is not written.
# See docker/dashboard_webapp.py for the checks and what happens when the
# move cannot be made (the slot then starts `hermes dashboard` as before).
#
# The outcome is recorded in $DECISION for docker/s6-rc.d/dashboard/run.

OVERLAY=/etc/hermes/config.yaml
DECISION=/run/hermes-dashboard/serve
PY=/opt/hermes/.venv/bin/python
HELPER=/opt/hermes/docker/dashboard_webapp.py

# An agent run by Hermes Cloud keeps `hermes dashboard`: the Cloud Portal
# stamps every agent it runs with HERMES_HOSTING=nous_cloud and talks to
# that process. Nothing below runs for it: no decision is recorded or
# removed, the gateway marker in the home and /etc/hermes (where the Portal
# may keep its own managed configuration) are not touched, and the slot's
# run script, finding no decision, starts `hermes dashboard` as before.
hosting=$(printf '%s' "${HERMES_HOSTING:-}" | tr '[:upper:]' '[:lower:]' | sed 's/^[[:space:]]*//; s/[[:space:]]*$//')
if [ "$hosting" = nous_cloud ]; then
    case "${HERMES_DASHBOARD:-}" in
        1|true|TRUE|True|yes|YES|Yes)
            echo "[dashboard] HERMES_HOSTING=nous_cloud: this agent is run by Hermes Cloud, so \`hermes dashboard\` starts as before." >&2
            ;;
    esac
    exit 0
fi

rm -f "$DECISION"
as_hermes() { if [ "$(id -u)" = 0 ]; then s6-setuidgid hermes "$@"; else "$@"; fi; }

# A gateway the slot started on an earlier boot carries no operator intent:
# keep the boot reconciler from starting it on that account alone.
as_hermes "$PY" -I "$HELPER" forget "${HERMES_HOME:-/opt/data}" || true

# An overlay from an earlier start of this container goes first, so the
# plan judges the user's own settings (and an unset HERMES_DASHBOARD leaves
# none behind). Root-only steps run with -I: no imports from the home or cwd.
"$PY" -I "$HELPER" remove "$OVERLAY" 2>/dev/null || true

case "${HERMES_DASHBOARD:-}" in
    1|true|TRUE|True|yes|YES|Yes) ;;
    *) exit 0 ;;
esac

plan=$(cd /opt/hermes && export HOME=/opt/data && as_hermes "$PY" "$HELPER" plan "$OVERLAY")
if ! printf '%s' "$plan" | "$PY" -I "$HELPER" apply "$OVERLAY" "$DECISION"; then
    # Without a recorded outcome the slot starts `hermes dashboard`: the
    # gateway must not find an overlay that gives it the same address.
    "$PY" -I "$HELPER" remove "$OVERLAY" 2>/dev/null || true
    rm -f "$DECISION"
    echo "[dashboard] HERMES_DASHBOARD=1: the outcome could not be recorded in $DECISION; starting \`hermes dashboard\` as before." >&2
fi
exit 0
