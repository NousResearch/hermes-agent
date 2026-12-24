"""The one switch for routine offers (``cron/routine_offer.py``)."""


def routine_offer_enabled() -> bool:
    """Only the ``on`` half of the feature test offers: new machines that share metrics. Everyone else waits
    for its result, so an unproven card and its extra model question reach nobody who cannot be compared."""
    from hermes_cli.experiments import experiment_group  # health: allow PLC0415 -- read only at a turn's end
    return experiment_group("routine_offer") == "on"
