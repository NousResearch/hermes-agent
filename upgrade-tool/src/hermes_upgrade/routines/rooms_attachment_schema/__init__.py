from hermes_upgrade.passes.api import Variant

from . import since_0_22_1 as schema

VARIANTS = (
    Variant(
        schema.ROUTINE, schema.SINCE,
        {"columns": schema.pending_columns, "first-add-fill": schema.pending_fill,
         "indexes": schema.pending_indexes},
        phases={"columns": schema.columns, "first-add-fill": schema.first_add_fill,
                "indexes": schema.indexes},
        publishes=True,
    ),
)
