# Copied from croniter 6.0.0 and 6.2.4 (MIT)

Rewritten lines: none. Both wheels already use relative imports. Keep these private;
passes use `hermes_upgrade.lib.cron_eval`. The older import requires pytz, but the
caller supplies ZoneInfo or fixed offsets, never pytz rules. Both use python-dateutil.

To regenerate from `croniter-6.0.0-py2.py3-none-any.whl` and `croniter-6.2.4-py3-none-any.whl`,
run Bash here (set OLD and NEW to their respective extraction roots):

```sh
mkdir -p croniter_6_0_0 croniter_6_2_4
cp "$OLD"/croniter/{__init__,croniter}.py "$OLD"/croniter-6.0.0.dist-info/LICENSE croniter_6_0_0/
cp "$NEW"/croniter/{__init__,croniter}.py "$NEW"/croniter-6.2.4.dist-info/licenses/LICENSE croniter_6_2_4/
sha256sum croniter_*/*py croniter_*/LICENSE
```

Source SHA-256 by destination (no bundled tests or distribution metadata):

```text
35417375bc8f71342120e16dce614cd276c2940bc16ca8769a59d305ae8d7c75  croniter_6_0_0/__init__.py
b1b4cfed9b1a05aaad66c0b3a460707d77083e4fac294b00cf167c9e11c3e480  croniter_6_0_0/croniter.py
a8f952e6c6bb30b0cfcf71c304e3931160d2a9b578d6eddfa5cc18c832e17ed3  croniter_6_0_0/LICENSE
5e6e3a55e93088474159f43b117de9d798393247ed254f9d5c12a46472e416e8  croniter_6_2_4/__init__.py
66466b64bf51687458b0ea6f95c5a15a295b7d7e05f30eee01889dc2e25ff1c3  croniter_6_2_4/croniter.py
a8f952e6c6bb30b0cfcf71c304e3931160d2a9b578d6eddfa5cc18c832e17ed3  croniter_6_2_4/LICENSE
```
