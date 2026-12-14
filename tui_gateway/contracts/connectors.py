"""Contracts for connector catalog, authorization, and tool-list reads."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from .base import Result, WireEnum
from .common import ConnectorOwner, ProfileParams
from .connectors_operation import ConnectionOperationStatus
from .registry import method

ConnectorSlug = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")]
# The name of one hosted account of a connector (the gateway's account alias format).
ConnectorAlias = Annotated[str, Field(pattern=r"^[a-z0-9][a-z0-9-]{0,31}$")]


class ConnectorErrorReason(WireEnum):
    invalid_params = "INVALID_PARAMS"
    not_owner = "NOT_OWNER"
    unsupported_runtime = "UNSUPPORTED_RUNTIME"
    connector_request_failed = "CONNECTOR_REQUEST_FAILED"
    invalid_connector_response = "INVALID_CONNECTOR_RESPONSE"
    unknown_target = "UNKNOWN_TARGET"
    link_still_valid = "LINK_STILL_VALID"
    reissue_refused = "REISSUE_REFUSED"
    unknown_operation = "UNKNOWN_OPERATION"
    invalid_answer = "INVALID_ANSWER"
    needs_nous_auth = "NEEDS_NOUS_AUTH"
    connector_not_found = "CONNECTOR_NOT_FOUND"
    tools_unavailable = "TOOLS_UNAVAILABLE"
    connectors_unavailable = "CONNECTORS_UNAVAILABLE"
    catalog_unavailable = "CATALOG_UNAVAILABLE"
    accounts_unavailable = "ACCOUNTS_UNAVAILABLE"
    connection_not_found = "CONNECTION_NOT_FOUND"
    policy_unavailable = "POLICY_UNAVAILABLE"
    policy_conflict = "POLICY_CONFLICT"
    forbidden_scope = "FORBIDDEN_SCOPE"
    org_required = "ORG_REQUIRED"
    org_access_denied = "ORG_ACCESS_DENIED"
    invalid_policy = "INVALID_POLICY"
    alias_taken = "ALIAS_TAKEN"


class ConnectorsListParams(ProfileParams):
    owner: ConnectorOwner


class ConnectorRow(Result):
    connector: str
    enabled: bool
    connected: bool
    connection_status: Literal["pending", "active", "failed", "expired", "revoked", "inactive"] | None
    status_reason: str | None
    gateway_disabled_tools: list[str]


class ConnectorsListResult(Result):
    available: bool
    connectors: list[ConnectorRow]


method(
    "connectors.list",
    params=ConnectorsListParams,
    result=ConnectorsListResult,
    doc="Connector catalog + connection state for one session or profile account owner.",
)


class ConnectorsConnectParams(ProfileParams):
    owner: ConnectorOwner
    connectors: list[ConnectorSlug] = Field(min_length=1)
    reconnect: bool = False
    # Connects (or, with ``reconnect``, repairs) the account of that name; one connector per call.
    alias: ConnectorAlias | None = None
    # With ``reconnect``: repairs this existing account, the only way to address an unnamed one.
    connection_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def _one_connector_per_alias(self):
        if self.alias is not None and len(self.connectors) != 1:
            raise ValueError("alias names one account, so it takes exactly one connector")
        if self.connection_id is not None and (not self.reconnect or len(self.connectors) != 1 or self.alias):
            raise ValueError("connection_id repairs one account: it needs reconnect, one connector and no alias")
        return self


class ConnectorsConnectResult(ConnectionOperationStatus):
    """``methods_connectors._reissue`` / ``managed._off_desktop_result``: the operation the connect opened; ``status``/``note`` ride along from the tool result."""

    status: Literal["initiated", "settled"] | None = None
    note: str | None = None


method(
    "connectors.connect",
    params=ConnectorsConnectParams,
    result=ConnectorsConnectResult,
    doc="Start or re-initiate authorization for named connectors on a session or account operation.",
)


class ConnectorToolsParams(ProfileParams):
    slug: str
    refresh: bool = False


class ConnectorToolFacet(WireEnum):
    read = "read"
    write = "write"
    destructive = "destructive"
    unclassified = "unclassified"


class ConnectorToolRow(Result):
    model_config = Result.model_config | {"from_attributes": True}

    slug: str
    name: str
    description: str
    facet: ConnectorToolFacet
    hints: list[str]
    categories: list[str]
    no_auth: bool
    deprecated: bool


class ConnectorToolsSource(WireEnum):
    cache = "cache"
    network = "network"
    revalidated = "revalidated"


class ConnectorToolsResult(Result):
    model_config = Result.model_config | {"from_attributes": True}

    connector: str
    toolkit_version: str
    etag: str
    fetched_at: float
    source: ConnectorToolsSource
    stale: bool
    tools: list[ConnectorToolRow]


method(
    "connectors.tools",
    params=ConnectorToolsParams,
    result=ConnectorToolsResult,
    doc="The scoped profile's cached or current tool list for one connector.",
)


class ConnectorCatalogRow(Result):
    model_config = Result.model_config | {"from_attributes": True}

    slug: str
    name: str
    description: str
    category: str
    logo_url: str | None = None


class ConnectorsCatalogResult(Result):
    model_config = Result.model_config | {"from_attributes": True}

    connectors: list[ConnectorCatalogRow]


method(
    "connectors.catalog",
    params=ProfileParams,
    result=ConnectorsCatalogResult,
    doc="The hosted connector catalog available to the scoped member.",
)


class ConnectorAccountStatus(WireEnum):
    pending = "pending"
    active = "active"
    failed = "failed"
    expired = "expired"
    revoked = "revoked"
    inactive = "inactive"


class ConnectorAccountsParams(ProfileParams):
    connector: ConnectorSlug | None = None


class ConnectorAccountRow(Result):
    connection_id: str
    connector: str
    status: ConnectorAccountStatus
    status_reason: str | None = None
    label: str
    alias: str | None = None
    active: bool
    # Retired by a reconnect that replaced it; kept, never selectable.
    disabled: bool = False
    created_at: str
    updated_at: str


class ConnectorAccountsResult(Result):
    accounts: list[ConnectorAccountRow]


method(
    "connectors.accounts",
    params=ConnectorAccountsParams,
    result=ConnectorAccountsResult,
    doc="The scoped member's hosted connector accounts, optionally filtered by connector slug.",
)


class ConnectorAccountsRemoveParams(ProfileParams):
    connection_id: str = Field(min_length=1)


class ConnectorAccountsRemoveResult(Result):
    connection_id: str
    connector: str
    status: Literal["removed"]


method(
    "connectors.accounts.remove",
    params=ConnectorAccountsRemoveParams,
    result=ConnectorAccountsRemoveResult,
    doc="Remove one hosted connector account owned by the scoped member.",
)


class ConnectorAccountsRenameParams(ProfileParams):
    connection_id: str = Field(min_length=1)
    alias: ConnectorAlias


method(
    "connectors.accounts.rename",
    params=ConnectorAccountsRenameParams,
    result=ConnectorAccountRow,
    doc="Name or rename one hosted connector account owned by the scoped member.",
)


class ConnectorPolicyLayerKind(WireEnum):
    org = "org"
    role = "role"
    member = "member"


class ConnectorPolicyTags(Result):
    enable: list[str] | None = None
    disable: list[str] | None = None


class ConnectorPolicyUnrestrictedBody(Result):
    mode: Literal["unrestricted"]


class ConnectorPolicyDenyAllBody(Result):
    mode: Literal["deny-all"]


class ConnectorPolicyAllowBody(Result):
    mode: Literal["allow"]
    connectors: list[str]
    tools: dict[str, list[str]]
    tags: ConnectorPolicyTags | None = None


class ConnectorPolicyDenyBody(Result):
    mode: Literal["deny"]
    disabled_connectors: list[str]
    tools: dict[str, list[str]]
    tags: ConnectorPolicyTags | None = None


ConnectorPolicyBody = (
    ConnectorPolicyUnrestrictedBody
    | ConnectorPolicyDenyAllBody
    | ConnectorPolicyAllowBody
    | ConnectorPolicyDenyBody
)


class ConnectorPolicyEffectiveBase(Result):
    version: Literal[1]
    revision: str
    issued_at_ms: int


class ConnectorPolicyEffectiveUnrestricted(ConnectorPolicyEffectiveBase):
    mode: Literal["unrestricted"]


class ConnectorPolicyEffectiveDenyAll(ConnectorPolicyEffectiveBase):
    mode: Literal["deny-all"]


class ConnectorPolicyEffectiveAllow(ConnectorPolicyEffectiveBase):
    mode: Literal["allow"]
    connectors: list[str]
    tools: dict[str, list[str]]
    tags: ConnectorPolicyTags | None = None


class ConnectorPolicyEffectiveDeny(ConnectorPolicyEffectiveBase):
    mode: Literal["deny"]
    disabled_connectors: list[str]
    tools: dict[str, list[str]]
    tags: ConnectorPolicyTags | None = None


ConnectorPolicyEffective = (
    ConnectorPolicyEffectiveUnrestricted
    | ConnectorPolicyEffectiveDenyAll
    | ConnectorPolicyEffectiveAllow
    | ConnectorPolicyEffectiveDeny
)


class ConnectorPolicyLayer(Result):
    kind: ConnectorPolicyLayerKind
    revision: str
    body: ConnectorPolicyBody = Field(discriminator="mode")


class ConnectorPolicyGetResult(Result):
    layers: list[ConnectorPolicyLayer]
    effective: ConnectorPolicyEffective = Field(discriminator="mode")


method(
    "connectors.policy.get",
    params=ProfileParams,
    result=ConnectorPolicyGetResult,
    doc="Policy layers for the scoped member, from organization to member scope.",
)


class ToolsChange(Result):
    type: Literal["tools"]
    connector: str
    disabled_tools: list[str] = Field(max_length=2000)


class ConnectorChange(Result):
    type: Literal["connector"]
    connector: str
    enabled: bool


ConnectorPolicyChange = ToolsChange | ConnectorChange
ConnectorPolicyRevision = Annotated[str, Field(pattern=r"^[0-7][0-9A-HJKMNP-TV-Z]{25}$")]


class ConnectorPolicySetParams(ProfileParams):
    change: ConnectorPolicyChange = Field(discriminator="type")
    expected_revision: ConnectorPolicyRevision


class ConnectorPolicySetResult(Result):
    revision: str
    effective: ConnectorPolicyEffective = Field(discriminator="mode")


method(
    "connectors.policy.set",
    params=ConnectorPolicySetParams,
    result=ConnectorPolicySetResult,
    doc="Apply one scoped member connector or tool-list policy change.",
)


class ConnectorCheckStatus(WireEnum):
    ok = "ok"
    not_signed_in = "not_signed_in"
    refused = "refused"
    failed = "failed"
    wrong_account = "wrong_account"
    # A named account was read, but the gateway did not say which account answered.
    unconfirmed = "unconfirmed"
    # The read returned no item.
    empty = "empty"
    # The read returned an item, but not the one asked for.
    wrong_item = "wrong_item"
    # An unnamed account while another account of the app is signed in: nothing was read, because the
    # gateway could not say which one answered.
    ambiguous_account = "ambiguous_account"


class ConnectorCheckRecord(Result):
    # The account's stable id: a replacement account never inherits another one's result.
    connection_id: str
    # Its alias when the check ran, or None for an app's only, unnamed account.
    account: str | None = None
    last_checked_at: float
    last_status: ConnectorCheckStatus
    last_success_at: float | None = None
    # When the last success stops counting as proof that the account can read.
    expires_at: float | None = None


class ConnectorItemTool(Result):
    # A tool that reads exactly one item, and the id argument it reads it by.
    tool: str
    argument: str


class ConnectorChecksParams(ProfileParams):
    slug: ConnectorSlug


class ConnectorChecksResult(Result):
    # The tools Hermes will run an access check with; empty means this app cannot be checked.
    item_tools: list[ConnectorItemTool]
    records: list[ConnectorCheckRecord]


method(
    "connectors.checks",
    params=ConnectorChecksParams,
    result=ConnectorChecksResult,
    doc="The scoped profile's last access check per account of one connector, and the tools a check may use.",
)


class ConnectorCheckParams(ProfileParams):
    slug: ConnectorSlug
    tool: str = Field(min_length=1, max_length=128)
    # The one account to read as; never inferred, never swapped for another.
    connection_id: str = Field(min_length=1, max_length=128)
    # The id of the one item the user chose to read (for example a message id).
    item: str = Field(min_length=1, max_length=512)
    # The user agreed to this one read; the check never runs without it.
    consent: Literal[True]


class ConnectorCheckResult(Result):
    status: ConnectorCheckStatus
    message: str
    # The alias the read addressed, or None for an unnamed only account.
    account: str | None = None
    # The account the gateway says answered the read, when it said.
    answered_by: str | None = None
    record: ConnectorCheckRecord


method(
    "connectors.check",
    params=ConnectorCheckParams,
    result=ConnectorCheckResult,
    doc="Run one consented read of one item as one account and report only whether it worked.",
)


class ConnectorDraftParams(ConnectorCheckParams):
    pass


class ConnectorDraftResult(Result):
    # The read the draft was built from, recorded like any check.
    check: ConnectorCheckResult
    # The unsent reply, returned once and never stored; None when the read was not ok.
    draft: str | None = None
    # The read was ok but no draft could be written.
    draft_failed: bool = False


method(
    "connectors.draft",
    params=ConnectorDraftParams,
    result=ConnectorDraftResult,
    doc="Read one item as one account (consented) and return an unsent reply draft; nothing is sent or stored.",
)
