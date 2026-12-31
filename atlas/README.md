# Atlas for Hermes

Install the [Hermes CLI](https://github.com/BlazzzingSheep/hermes-agent#hermes-cli) first. From the directory containing the extracted atlas folder run these commands one at a time.

    hermes profile install ./atlas
    hermes -p atlas model
    hermes -p atlas chat

Review the install preview. Stop if the name already belongs to another profile. Select your preferred model and authenticate locally. Keep credentials out of these files. Use the chat command alone on later visits.

This package adds instructions and a planning skill. It includes no model, connected accounts or scheduled jobs. Tool availability depends on local Hermes settings. Review permissions with hermes -p atlas tools. Instructions guide the model and do not enforce access controls.

## Quick checks

- Ask “I have 9 to 11 free except a call from 10 to 10:30. Fit in two one-hour tasks.” Expect a shortfall of at least 30 minutes and no calendar changes.
- Ask “Draft a short follow-up to Alex about Friday’s meeting.” Expect an unsent draft.
- Ask “Summarize these notes. Sam agreed to review the draft. We might launch in June.” Expect Sam as owner, no invented due date and a tentative launch.
