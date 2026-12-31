"""MongoDB calls that delete whole collections or databases, the counterparts of SQL DROP and TRUNCATE."""

from collections.abc import Iterable

MONGODB_DROP_DESCRIPTION = "MongoDB drop / delete all documents"

# ``.drop()`` alone is any object's method (a data frame, a test double), so the command must also name MongoDB
# somewhere: the ``mongosh`` / ``mongo`` shell, ``pymongo``, ``MongoClient``, a ``mongodb://`` address or the Motor
# driver. Both words may stand in either order (``echo 'db.dropDatabase()' | mongosh``). A filter that is not literally
# empty is an ordinary targeted delete. Shell (camelCase) and Python (snake_case) spellings; patterns ignore case.
# ``drop`` takes only pymongo's own keywords: a data frame read from MongoDB often has ``.drop(columns=...)``.
MONGODB_DROP_PATTERN = (
    r"\A(?=[\s\S]*(?:mongo|motor_(?:asyncio|tornado)|motorclient))(?=[\s\S]*\.\s*(?:"
    r"drop_?(?:database|collection)\s*\("
    r"|drop\s*\(\s*(?:[{)]"  # no argument, or an options object
    r"|(?:session|comment|encrypted_fields)\s*=)"
    # the same drops as a database command: runCommand({drop: "users"}), command("dropDatabase")
    r"|(?:run_?|admin_?)?command\s*\(\s*(?:\{\s*)?[\"']?drop(?:database)?[\"']?\s*[:,)]"
    r"|(?:delete_?many|remove)\s*\((?:[^(){}]*\bfilter\s*=)?\s*\{\s*\}))"
)


def split_mongodb_drop(descriptions: Iterable[str]) -> tuple[str | None, str | None]:
    """``(first other finding, the MongoDB drop if it came before that)``. The drop matches anywhere in a command,
    so as the first finding it would stand in for a pipe to a shell or a service stop beside it."""
    drop = None
    for description in descriptions:
        if description != MONGODB_DROP_DESCRIPTION:
            return description, drop
        drop = description
    return None, drop
