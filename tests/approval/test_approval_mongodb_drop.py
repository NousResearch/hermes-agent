"""MongoDB drops ask like SQL DROP does, and a prompt for an inline script names the drop. Regression for #66032."""

import re
import time

import pytest

from approval.detection.mongodb import MONGODB_DROP_DESCRIPTION, MONGODB_DROP_PATTERN
from approval.gate import check_all_command_guards, detect_dangerous_command


@pytest.mark.parametrize("command", [
    "mongosh shop --eval 'db.dropDatabase()'",
    "mongosh shop --eval 'db.users.drop()'",
    "mongosh shop --eval 'db.users.drop({ writeConcern: { w: 1 } })'",
    "mongosh shop --eval 'db.users.deleteMany( { } )'",
    "mongosh shop --eval 'db.users.deleteMany({}, {w: 1})'",
    "mongo shop --eval 'db.users.remove({})'",
    "echo 'db.dropDatabase()' | mongosh shop",
    "mongosh shop <<'EOF'\ndb.users.drop()\nEOF",
    "python3 -c \"from pymongo import MongoClient; c = MongoClient()['a']['b']; "
    "print(c.estimated_document_count()); c.drop()\"",
    "python3 -c \"import pymongo; pymongo.MongoClient().drop_database('shop')\"",
    "python3 -c \"import pymongo; pymongo.MongoClient().shop.drop_collection('users')\"",
    "python3 <<'EOF'\nfrom pymongo import MongoClient\nMongoClient().shop.users.delete_many({})\nEOF",
    "python3 -c \"from pymongo import MongoClient; MongoClient().shop.users.drop(session=None)\"",
    "python3 -c \"from pymongo import MongoClient; MongoClient().shop.users.drop( comment = 'old')\"",
    "python3 -c \"from pymongo import MongoClient; MongoClient().shop.users.drop(encrypted_fields=None)\"",
    "python3 -c \"from pymongo import MongoClient; MongoClient().shop.users.delete_many(filter={})\"",
    "python3 -c \"from pymongo import MongoClient; MongoClient().shop.users.delete_many(session=None, filter = { })\"",
])
def test_the_prompt_names_the_mongodb_drop(command):
    assert detect_dangerous_command(command) == (True, MONGODB_DROP_DESCRIPTION, MONGODB_DROP_DESCRIPTION)


@pytest.mark.parametrize("command", [
    "mongosh shop --eval 'db.users.countDocuments()'",
    "mongosh shop --eval 'db.users.deleteMany({status: \"old\"})'",
    "mongosh shop --eval 'db.users.dropIndex(\"a_1\")'",
    "mongodump --db shop",
    "cat frame.drop() notes.txt",
    "grep -rn 'df.drop()' src",
])
def test_reads_targeted_deletes_and_other_drop_methods_stay_quiet(command):
    assert detect_dangerous_command(command) == (False, None, None)


@pytest.mark.parametrize("call", [
    "pd.DataFrame(MongoClient().shop.users.find()).drop(columns=['_id'])",
    "pd.DataFrame(MongoClient().shop.users.find()).drop('_id', axis=1)",
    "MongoClient().shop.users.delete_many(filter={'status': 'old'})",
    "MongoClient().shop.users.delete_many({'status': 'old'}, comment='filter')",
])
def test_pymongo_code_without_a_full_delete_keeps_the_script_prompt(call):
    dangerous, _, description = detect_dangerous_command(f'python3 -c "from pymongo import MongoClient; {call}"')
    assert dangerous and description == "script execution via -e/-c flag"


def test_a_single_query_run_refuses_the_drop(monkeypatch):
    monkeypatch.setenv("HERMES_SINGLE_QUERY_SESSION", "1")
    verdict = check_all_command_guards("mongosh shop --eval 'db.dropDatabase()'", "local")
    assert verdict["approved"] is False and MONGODB_DROP_DESCRIPTION in verdict["message"]


def test_repeated_words_are_scanned_in_linear_time():
    start = time.process_time()
    for text in ("mongo .drop( x " * 20000, "." * 100000 + "mongo", "mongo.drop(" + " " * 100000 + "x",
                 "mongo.delete_many(" + " " * 100000 + "x", "mongo.delete_many(" + "filter = " * 20000,
                 "mongo" + ".delete_many(filter" * 20000):
        assert re.search(MONGODB_DROP_PATTERN, text, re.IGNORECASE) is None
    assert time.process_time() - start < 5
