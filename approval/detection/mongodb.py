"""MongoDB calls that delete whole collections or databases, the counterparts of SQL DROP and TRUNCATE."""

MONGODB_DROP_DESCRIPTION = "MongoDB drop / delete all documents"

# ``.drop()`` alone is any object's method (a data frame, a test double), so the command must also name MongoDB
# somewhere: the ``mongosh`` / ``mongo`` shell, ``pymongo``, ``MongoClient`` or a ``mongodb://`` address. Both words
# may stand in either order (``echo 'db.dropDatabase()' | mongosh``). A filter that is not literally empty is an
# ordinary targeted delete. Shell (camelCase) and Python (snake_case) spellings; patterns ignore case.
# ``drop`` takes only pymongo's own keywords: a data frame read from MongoDB often has ``.drop(columns=...)``.
MONGODB_DROP_PATTERN = (
    r"\A(?=[\s\S]*mongo)(?=[\s\S]*\.\s*(?:"
    r"drop_?(?:database|collection)\s*\("
    r"|drop\s*\(\s*(?:[{)]"  # no argument, or an options object
    r"|(?:session|comment|encrypted_fields)\s*=)"
    r"|(?:delete_?many|remove)\s*\((?:[^(){}]*\bfilter\s*=)?\s*\{\s*\}))"
)
