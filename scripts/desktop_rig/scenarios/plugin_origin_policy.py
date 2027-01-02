"""Capabilities > Plugins > Install from Git with a plugin origin policy in force.

Pastes ``ORIGIN_POLICY_REPO`` (a Git URL) into the real repository field, reviews it, clicks Install
and records what the dialog ends on. Point it at a source outside the leg's ``plugins.allowed_sources``
(set in the leg home's config.yaml, or pinned through a managed dir) to show the refusal:

    ORIGIN_POLICY_REPO=file:///.../elsewhere/team-notes \\
      just desktop-rig shoot scripts/desktop_rig/scenarios/plugin_origin_policy.py \\
        --expect "head.outcome=refused"
"""

import json
import os
import time

REPO = os.environ["ORIGIN_POLICY_REPO"]
FIELD = "#plugin-repository-form input"
DIALOG = "[...document.querySelectorAll('[role=dialog]')].find(e => e.getBoundingClientRect().width > 0)"
INSTALL_READY = f"""(() => {{ const d = {DIALOG}; if (!d) return false;
  const b = [...d.querySelectorAll('button')].find(e => e.innerText.trim() === 'Install');
  return !!b && !b.disabled }})()"""
OUTCOME = f"""(() => {{ const d = {DIALOG};
  const text = d ? d.innerText : '';
  if (text.includes('not an approved plugin source')) return 'refused';
  if (!d) return 'closed';
  if ([...d.querySelectorAll('button')].some(e => e.innerText.trim() === 'Installing…')) return '';
  return /error|failed|could not/i.test(text) ? 'error' : '' }})()"""


def run(leg):
    # A previous attempt on this rig can leave the dialog open.
    leg.eval("import('/src/store/plugin-install-request.ts').then(m => m.closePluginInstallRequest())")
    leg.goto("/capabilities?tab=plugins")
    leg.dismiss_first_run()
    leg.click("Install from Git", timeout=60)
    leg.wait_for(f"!!document.querySelector({json.dumps(FIELD)})", 20, "repository field")
    leg.eval(f"document.querySelector({json.dumps(FIELD)}).focus()")
    leg.cdp("Input.insertText", text=REPO)
    leg.click("Review repository")
    leg.wait_for(INSTALL_READY, 120, "the reviewed repository's Install button")
    leg.record("reviewed", leg.eval(f"{DIALOG}.innerText"))
    leg.shot("reviewed")
    leg.click("Install")
    outcome = leg.wait_for(OUTCOME, 180, "the install outcome")
    time.sleep(1.5)
    leg.record("outcome", outcome)
    leg.record("dialog", leg.eval(f"(() => {{ const d = {DIALOG}; return d ? d.innerText : null }})()"))
    leg.shot("outcome")
    if outcome == "closed":  # installed: find it on the Plugins page the way a user would, by searching
        search = "input[placeholder='Search plugins']"
        leg.wait_for(f"!!document.querySelector({json.dumps(search)})", 20, "plugin search")
        leg.eval(f"document.querySelector({json.dumps(search)}).focus()")
        leg.cdp("Input.insertText", text="team-notes")
        time.sleep(2.5)
        listed = leg.eval(f"!({DIALOG}) && document.body.innerText.includes('team-notes')")
        leg.record("plugins_page_lists_it", "yes" if listed else "no")
        leg.shot("installed")
