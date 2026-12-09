"""A dashboard login may act on the ``<provider>:<user>`` rows Desktop stamps for it, on a SQLite backend store.

Desktop stamps its rows as ``<provider>:<user>`` (tui_gateway/session_transports.py), while a
forwarded dashboard actor carries ``authenticated_subject``'s ``auth:v1:[provider, "", user]``
form (gateway/session_identity.py). ``authority._binding_history.authorize_history`` compared the
two byte for byte, so the right logged-in user got ``permission_denied`` on rows it owned (#138950
review). The label (``session_rules.legacy_local.login_label``) maps only for an issuer-less login:
the label drops the issuer, so an issuer-bearing subject must not claim one, and never to anything
that itself reads as a subject.
"""

import pytest

from persistence.authority.runtime import HistoryActor
from persistence.authority.vocabulary import OwnerRule
from persistence.sqlite.authority._binding_history import authorize_history, same_history_owner
from persistence.sqlite.conversation._store.sessions import create_session
from session_rules.legacy_local import login_label

LOGIN = 'auth:v1:["basic","","e2e"]'
OWNER = "uid:501"
NOUS_LABEL = "nous:nas_user:12345678-1234-5678-1234-567812345678"
RULE = OwnerRule(
    host_subject=OWNER,
    login_providers=frozenset({"basic", "nous", "self-hosted", "session-token", "server-internal"}),
    messaging_labels=frozenset({"telegram", "discord", "teams"}),
)


def _actor(subject, profile_id):
    """The history actor the bindings repository builds for a caller holding ``session:create``."""
    return HistoryActor(str(profile_id), subject, login_label(subject), True)


def _auth(db, subject, row_id):
    with db._read_ctx() as conn:
        return authorize_history(conn, _actor(subject, db.db_path.parent), row_id)


@pytest.fixture
def db(backend, scope_a):
    return backend.open(scope_a).holder()


def test_the_login_label_maps_for_an_issuer_less_login():
    assert login_label(LOGIN) == "basic:e2e"


def test_a_desktop_labelled_row_takes_its_login(db):
    create_session(db, "desktop-row", source="desktop", user_id="basic:e2e")
    assert _auth(db, LOGIN, "desktop-row") is True


def test_a_foreign_account_still_refused(db):
    create_session(db, "mallory-row", source="desktop", user_id="basic:mallory")
    with pytest.raises(Exception) as raised:
        _auth(db, LOGIN, "mallory-row")
    assert getattr(raised.value, "reason", None) == "permission_denied"


def test_the_exact_subject_still_matches(db):
    create_session(db, "subject-row", source="desktop", user_id=LOGIN)
    assert _auth(db, LOGIN, "subject-row") is True


@pytest.mark.parametrize("subject", [
    'auth:v1:["basic","https://idp.example","e2e"]',  # issuer-bearing: the label drops the issuer
    'auth:v1:["basic","",""]',                        # empty user
    'auth:v1:["basic","","  "]',                      # blank user
    'auth:v1:["ba:sic","","e2e"]',                    # a ':' in the provider would forge a third form
    'auth:v1:["","","e2e"]',                          # empty provider
    'auth:v1:["auth","","v1:[\\"x\\"]"]',             # label would read as a subject itself
    'auth:v1:"basic"',                                # non-list payload
    'uid:501',                                        # not a login subject at all
])
def test_labels_that_must_not_map(subject):
    assert login_label(subject) is None


def test_an_issuer_bearing_login_cannot_touch_the_labelled_row(db):
    create_session(db, "desktop-row", source="desktop", user_id="basic:e2e")
    with pytest.raises(Exception) as raised:
        _auth(db, 'auth:v1:["basic","https://idp.example","e2e"]', "desktop-row")
    assert getattr(raised.value, "reason", None) == "permission_denied"


def test_an_unowned_row_still_admits_any_local_actor(db):
    create_session(db, "unowned-row", source="desktop")
    assert _auth(db, LOGIN, "unowned-row") is True


def test_one_parser_reads_the_login_subject_for_every_caller():
    """``authenticated_subject``'s format is parsed in one place: the control socket's
    forwarded-subject gate and the login label both use its checked result."""
    from gateway.control_socket import _structured_login_subject
    from gateway.session_identity import authenticated_subject, parse_authenticated_subject

    subject = authenticated_subject({'provider': 'basic', 'issuer': '', 'user_id': 'e2e'})
    assert parse_authenticated_subject(subject) == ('basic', '', 'e2e')
    for bad in ('uid:501', 'auth:v1:"basic"', 'auth:v1:[1,2,3]', 'auth:v1:["a","b"]', 'auth:v1:[', None, 7):
        assert parse_authenticated_subject(bad) is None
        assert login_label(bad) is None
        if isinstance(bad, str):
            assert _structured_login_subject(bad) is False
    assert _structured_login_subject(subject) is True


def test_a_forwarded_bob_cannot_mutate_a_row_bound_to_alice(db):
    """F1 guard: a dashboard login ``bob`` (forwarded ``auth:v1:["basic","",bob]``) is refused on
    a Desktop row stamped ``basic:alice``, cannot claim it, and alice still owns it afterwards."""
    alice, bob = 'auth:v1:["basic","","alice"]', 'auth:v1:["basic","","bob"]'
    create_session(db, "alice-row", source="desktop", user_id="basic:alice")
    with db._read_ctx() as conn:
        with pytest.raises(Exception) as raised:
            authorize_history(conn, _actor(bob, db.db_path.parent), "alice-row", claim=True)
        assert getattr(raised.value, "reason", None) == "permission_denied"
        assert authorize_history(conn, _actor(alice, db.db_path.parent), "alice-row") is True


@pytest.mark.parametrize("source", ["ios", "mobile"])
def test_client_app_nous_label_authorizes_history_and_rejects_routed(db, source):
    """Regression for #159269: unrouted client-app rows (ios, mobile) stamped with a Nous account
    label pass authorize_history and same_history_owner under an OwnerRule; routed rows stay rejected."""
    create_session(db, f"{source}-nous", source=source, user_id=NOUS_LABEL)
    create_session(db, f"{source}-routed-key", source=source, user_id=NOUS_LABEL, session_key=f"agent:main:{source}:dm:1")
    create_session(db, f"{source}-routed-chat", source=source, user_id=NOUS_LABEL, chat_id="device-1")
    create_session(db, f"{source}-foreign", source=source, user_id="telegram:42")
    create_session(db, "desktop-anchor", source="desktop")

    with db._read_ctx() as conn:
        actor = _actor(OWNER, db.db_path.parent)
        assert authorize_history(conn, actor, f"{source}-nous", owner=RULE) is True
        assert authorize_history(conn, actor, f"{source}-nous", owner=None) is False
        assert authorize_history(conn, actor, f"{source}-routed-key", owner=RULE) is False
        assert authorize_history(conn, actor, f"{source}-routed-chat", owner=RULE) is False
        assert same_history_owner(conn, "desktop-anchor", f"{source}-nous", owner=RULE) is True
        with pytest.raises(Exception) as raised:
            authorize_history(conn, actor, f"{source}-foreign", owner=RULE)
        assert getattr(raised.value, "reason", None) == "permission_denied"


def test_cli_nous_label_stays_refused_in_authorize_history(db):
    create_session(db, "cli-nous", source="cli", user_id=NOUS_LABEL)
    with db._read_ctx() as conn:
        with pytest.raises(Exception) as raised:
            authorize_history(conn, _actor(OWNER, db.db_path.parent), "cli-nous", owner=RULE)
        assert getattr(raised.value, "reason", None) == "permission_denied"
