"""Wire models for the gateway connector routes.

Tolerate added gateway fields; callers receive plain dictionaries. Correlate results by position, never wire ``index``.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationInfo, ValidatorFunctionWrapHandler, field_validator

CONNECTORS_PATH = "v1/connectors"
CONNECTOR_SEARCH_PATH = f"{CONNECTORS_PATH}/search"
CONNECTOR_SCHEMAS_PATH = f"{CONNECTORS_PATH}/schemas"
CONNECTOR_EXECUTE_PATH = f"{CONNECTORS_PATH}/execute"
CONNECTOR_CONNECTIONS_PATH = f"{CONNECTORS_PATH}/connections"
CONNECTOR_ACCOUNTS_PATH = f"{CONNECTORS_PATH}/accounts"
CONNECTOR_EVENTS_PATH = f"{CONNECTORS_PATH}/events"
# The longest the events long-poll holds a request open (CONNECTOR_EVENTS_MAX_WAIT_SECONDS).
CONNECTOR_EVENTS_MAX_WAIT_SECONDS = 25
CONNECTOR_FILE_UPLOAD_PATH = f"{CONNECTORS_PATH}/files/upload"
CONNECTOR_FILE_STAGE_PATH = f"{CONNECTORS_PATH}/files/stage"
CONNECTOR_FILE_MAX_BYTES = 100 * 1024 * 1024
TREE_MAX_BYTES = 1024 ** 3
TREE_MAX_FILES = 5000

# The gateway's six-state account status (contract `CONNECTOR_CONNECTION_STATUSES`; the vendor's
# INITIALIZING and INITIATED both arrive as `pending`). Present only once the session binds an
# account; a value outside this set is a contract break and fails validation.
ConnectionStatus = Literal["pending", "active", "failed", "expired", "revoked", "inactive"]
# Where the vendor's done page sends the browser after consent; the dev desktop registers hermes-dev://.
ConnectorReturnTarget = Literal["hermes-desktop", "hermes-desktop-dev", "portal"]
# Who asked for a connect, so the gateway can attribute each minted link. The gateway sets
# ``execute_link`` and ``portal`` itself; an older gateway ignores the field.
ConnectorInitiator = Literal["agent_tool", "desktop_page", "card_retry"]

# `product`: the request or the user's setup is the cause. `backend`: the gateway or the vendor failed.
ErrorFamily = Literal["product", "backend"]

# Single-call execute failures: code -> (family, HTTP status). The legacy array envelope carries only
# TOOL_NOT_ALLOWED, CONNECTION_REQUIRED, TOOL_NOT_FOUND and PROVIDER_ERROR, always under a 200.
EXECUTE_ERROR_CODES: dict[str, tuple[ErrorFamily, int]] = {
    "TOOL_NOT_ALLOWED": ("product", 403),
    "CONNECTION_REQUIRED": ("product", 409),
    "CONNECTION_EXPIRED": ("product", 409),
    "ALIAS_REQUIRED": ("product", 422),
    "ALIAS_UNKNOWN": ("product", 422),
    "INVALID_ARGUMENTS": ("product", 422),
    "TOOL_NOT_FOUND": ("product", 404),
    "PROVIDER_ERROR": ("backend", 502),
    "PROVIDER_RATE_LIMITED": ("backend", 429),
    "PROVIDER_TIMEOUT": ("backend", 504),
    "POLICY_UNAVAILABLE": ("backend", 503),
    "GATEWAY_ERROR": ("backend", 500),
}


# Failures the agent reports itself while staging a file input, before the call reaches execute.
FILE_ERROR_FAMILIES: dict[str, ErrorFamily] = {
    "FILE_NOT_ALLOWED": "product",
    "FILE_NOT_FOUND": "product",
    "FILE_TOO_LARGE": "product",
    "FILE_UPLOAD_FAILED": "backend",
    "FILE_EMPTY": "product",
    "FILE_CHANGED": "product",
    "FILE_TYPE_NOT_ALLOWED": "product",
    "TREE_TOO_LARGE": "product",
    "FILE_SECRET_DETECTED": "product",
    "FILE_CHECKSUM_MISMATCH": "backend",
    "PULL_TARGET_NOT_EMPTY": "product",
    "PULL_TARGET_NOT_ALLOWED": "product",
    "DOWNLOAD_FAILED": "backend",
}


def execute_error_family(code: str, family: Optional[str] = None) -> Optional[str]:
    """The gateway's family when it sent one, else the table's; ``None`` for an unknown code."""
    if family in ("product", "backend"):
        return family
    known = EXECUTE_ERROR_CODES.get(code)
    return known[0] if known else FILE_ERROR_FAMILIES.get(code)


# Failures that say the gateway never learned what the upstream did with the call: the provider did
# not answer in time, the gateway itself failed, or it says outside the contract that it does not know.
OUTCOME_MISSING_CODES = frozenset({"PROVIDER_TIMEOUT", "GATEWAY_ERROR", "OUTCOME_UNKNOWN"})
# Backend failures that still settle the call: the provider answered with its own failure or rate
# limit, or the gateway's policy check, which comes before the call runs, could not be made.
SETTLED_BACKEND_CODES = frozenset({"PROVIDER_ERROR", "PROVIDER_RATE_LIMITED", "POLICY_UNAVAILABLE"})


def failure_settles_call(code: str, family: Optional[str], status: Optional[int]) -> bool:
    """Whether an execute failure read whole says how the call ended, so its guidance can stand.

    *status* is the HTTP status of a single-call or route failure, ``None`` for a per-call entry of a
    2xx array envelope. A complete answer is not enough by itself: a 504 (or any 3xx/5xx) without a
    failure the contract defines as settled says only that the gateway, or a proxy in front of it,
    got no answer from upstream. A 4xx refuses the request itself, so the call never ran."""
    if code in OUTCOME_MISSING_CODES:
        return False
    if status is not None and 400 <= status < 500:
        return True
    family = execute_error_family(code, family)
    if family == "product" or code in SETTLED_BACKEND_CODES:
        return True
    return status is None and family is None


class _Wire(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class ConnectorSearchQuery(_Wire):
    use_case: str = Field(alias="useCase")
    known_fields: Optional[str] = Field(default=None, alias="knownFields")


class ConnectorSearchRequest(_Wire):
    queries: list[ConnectorSearchQuery]


class ConnectorToolSchema(_Wire):
    connector: str
    tool: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict, alias="inputSchema")
    file_downloadable: bool | None = Field(default=None, alias="fileDownloadable")


class SearchToolSchema(ConnectorToolSchema):
    source: Literal["native", "composio"] = "composio"
    search_hint: str | None = Field(default=None, alias="searchHint")
    display_name: str | None = Field(default=None, alias="displayName")
    skill: str | None = None
    toolkit_complete: bool = Field(default=False, alias="toolkitComplete")


class ConnectorSearchResult(_Wire):
    index: int
    use_case: str = Field(default="", alias="useCase")
    tools: list[str] = Field(default_factory=list)
    related_tools: list[str] = Field(default_factory=list, alias="relatedTools")
    connectors: list[str] = Field(default_factory=list)
    guidance: Optional[str] = None
    plan_steps: Optional[list[str]] = Field(default=None, alias="planSteps")
    pitfalls: Optional[list[str]] = None
    error: Optional[str] = None


class ConnectorConnectionStatus(_Wire):
    connector: str
    connected: bool | None = None
    description: str = ""
    display_name: str | None = Field(default=None, alias="displayName")


class SearchSourceStatus(_Wire):
    status: str
    code: str | None = None


class ConnectorSearchResponse(_Wire):
    results: list[ConnectorSearchResult] = Field(default_factory=list)
    schemas: dict[str, SearchToolSchema] = Field(default_factory=dict)
    sources: dict[str, SearchSourceStatus] = Field(default_factory=dict)
    known_connectors: list[str | ConnectorConnectionStatus] = Field(default_factory=list, alias="knownConnectors")
    connections: list[ConnectorConnectionStatus] = Field(default_factory=list)
    next_steps: list[str] = Field(default_factory=list, alias="nextSteps")


class ConnectorSchemasRequest(_Wire):
    tools: list[str]


class ConnectorSchemasResponse(_Wire):
    schemas: dict[str, ConnectorToolSchema] = Field(default_factory=dict)
    not_found: list[str] = Field(default_factory=list, alias="notFound")
    suggestions: dict[str, list[str]] = Field(default_factory=dict)


class ConnectorFileUploadRequest(_Wire):
    toolkit: str
    tool: str
    filename: str
    mimetype: str
    size: int


class ConnectorFileDescriptor(_Wire):
    """The value a ``file_uploadable`` tool input takes on the wire."""

    name: str
    mimetype: str
    s3key: str


class ConnectorFileUploadResponse(_Wire):
    upload_url: str = Field(alias="uploadUrl")
    headers: dict[str, str] = Field(default_factory=dict)
    descriptor: ConnectorFileDescriptor
    expires_at: str = Field(alias="expiresAt")


class _FileWire(_Wire):
    model_config = ConfigDict(frozen=True)


Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
FileMode = Literal["file", "directory"]


class StageEntry(_FileWire):
    path: str
    size: int = Field(ge=0, le=CONNECTOR_FILE_MAX_BYTES, strict=True)
    sha256: Sha256
    mimetype: str = Field(min_length=1, max_length=255)


class ConnectorFileStageRequest(_FileWire):
    toolkit: str
    tool: str
    input: str = Field(pattern="^/")
    mode: FileMode
    files: list[StageEntry] = Field(min_length=1, max_length=TREE_MAX_FILES)
    total_bytes: int = Field(alias="totalBytes", ge=0, le=TREE_MAX_BYTES)


class StageUpload(_FileWire):
    path: str
    sha256: Sha256
    upload_url: str = Field(alias="uploadUrl", repr=False)
    headers: dict[str, str] = Field(repr=False)


class StagedTree(_FileWire):
    kind: Literal["staged_tree"]
    stage_id: str = Field(alias="stageId")
    manifest_sha256: Sha256 = Field(alias="manifestSha256")


class ConnectorFileStageResponse(_FileWire):
    stage_id: str = Field(alias="stageId")
    expires_at: str = Field(alias="expiresAt")
    uploads: list[StageUpload] = Field(max_length=TREE_MAX_FILES)
    present: list[Sha256] = Field(max_length=TREE_MAX_FILES)
    descriptor: ConnectorFileDescriptor | list[ConnectorFileDescriptor] | StagedTree
    manifest_sha256: Sha256 = Field(alias="manifestSha256")


class DeliveredFile(_FileWire):
    name: str = Field(min_length=1)
    path: str | None = None
    mimetype: str
    size: int | None = Field(default=None, ge=0, strict=True)
    sha256: Sha256 | None = None
    url: str = Field(repr=False)
    expires_at: str | None = Field(default=None, alias="expiresAt")


class ConnectorToolError(_Wire):
    code: str  # Any string: a gateway newer than this client may add codes, and an unknown code still renders.
    message: str
    connector: Optional[str] = None
    connect_url: Optional[str] = Field(default=None, alias="connectUrl")
    # The account the link was minted for; absent when the link mint failed. Absent means nothing to watch.
    connection_id: Optional[str] = Field(default=None, alias="connectionId")
    hint: Optional[str] = None
    family: Optional[str] = None


class AccountChoiceDetails(_Wire):
    kind: Literal["account_choice"]
    accounts: list[Annotated[str, Field(min_length=1)]] = Field(min_length=1)

    def fits(self, code: str) -> bool:
        return code in ("ALIAS_REQUIRED", "ALIAS_UNKNOWN")


class ArtifactDetails(_Wire):
    """``pre_commit`` drives the gateway's own retry and is dropped."""

    kind: Literal["artifact"]
    head_version: Optional[int] = Field(default=None, ge=1)
    limit: Optional[str] = None
    retryable: Optional[bool] = None
    agent_fixable: Optional[bool] = None

    def fits(self, code: str) -> bool:
        return (self.head_version is None or code == "STALE_BASE") and (self.limit is None or code == "QUOTA_EXCEEDED")


ConnectorFailureDetails = Annotated[AccountChoiceDetails | ArtifactDetails, Field(discriminator="kind")]
_FAILURE_DETAILS_KINDS = frozenset({"account_choice", "artifact"})


class ConnectorExecuteFailure(ConnectorToolError):
    """The body of a non-2xx single-call execute answer."""

    details: Optional[ConnectorFailureDetails] = None
    request_id: Optional[str] = Field(default=None, alias="requestId")

    @field_validator("details", mode="wrap")
    @classmethod
    def _details_for_code(cls, value: Any, handler: ValidatorFunctionWrapHandler,
                          info: ValidationInfo) -> Optional[ConnectorFailureDetails]:
        if isinstance(value, Mapping) and isinstance(value.get("kind"), str) and value["kind"] not in _FAILURE_DETAILS_KINDS:
            return None
        details = handler(value)
        # ``code`` is declared on the parent class, so it is validated before ``details``.
        return details if details is None or details.fits(info.data.get("code", "")) else None


class ConnectorExecuteCall(_Wire):
    connector: str
    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    # One of the caller's own account ids: the gateway runs the call on exactly that account (matched
    # against its owned-account index, sent to the vendor by id, a retry re-resolving the same id), never
    # another; a retired or unknown id is refused without a vendor call. Omitted: chosen by name.
    account: Optional[str] = None


class ConnectorExecuteRequest(_Wire):
    tools: list[ConnectorExecuteCall]
    # Ride any CONNECTION_REQUIRED link the call mints back to the surface that asked.
    return_to: Optional[ConnectorReturnTarget] = Field(default=None, alias="returnTo")
    op: Optional[str] = Field(default=None, min_length=1, max_length=128)


class ConnectorExecuteSingleRequest(_Wire):
    call: ConnectorExecuteCall
    return_to: Optional[ConnectorReturnTarget] = Field(default=None, alias="returnTo")
    op: Optional[str] = Field(default=None, min_length=1, max_length=128)


# What a model receiving this result must guarantee; absent when the connector asks nothing.
DataUseRequirement = Literal["no_training", "zero_retention"]


class ConnectorDataUse(_Wire):
    requires: list[DataUseRequirement]


class ConnectorExecuteSingleResult(_Wire):
    connector: str = ""
    tool: str = ""
    data: Any = None
    # The alias of the account the call ran under; null when that account has no alias.
    account: Optional[str] = None
    data_use: Optional[ConnectorDataUse] = Field(default=None, alias="dataUse")
    # The gateway's per-tool verdict that this result carries text a stranger can write (an email body).
    untrusted: StrictBool = False
    files: list[DeliveredFile] | None = Field(default=None, max_length=TREE_MAX_FILES)


class ConnectorExecuteSingleResponse(_Wire):
    result: ConnectorExecuteSingleResult


class ConnectorExecuteResult(ConnectorExecuteSingleResult):
    index: int = 0
    error: Optional[ConnectorToolError] = None


class ConnectorExecuteResponse(_Wire):
    results: list[ConnectorExecuteResult] = Field(default_factory=list)
    success_count: int = Field(default=0, alias="successCount")
    error_count: int = Field(default=0, alias="errorCount")
    total_count: int = Field(default=0, alias="totalCount")


class ConnectorConnectionsRequest(_Wire):
    connectors: list[str]
    reinitiate: bool = False
    alias: Optional[str] = None
    # The existing account a reinitiate repairs; sent instead of ``alias`` when known.
    connection_id: Optional[str] = Field(default=None, alias="connectionId")
    return_to: Optional[ConnectorReturnTarget] = Field(default=None, alias="returnTo")
    # The caller's operation id, echoed on the hermes://connections/done link.
    op: Optional[str] = Field(default=None, min_length=1, max_length=128)
    initiator: Optional[ConnectorInitiator] = None


class ConnectorConnectionResult(_Wire):
    connector: str
    status: Literal["active", "initiated", "failed"]
    connect_url: Optional[str] = Field(default=None, alias="connectUrl")
    # The vendor account the mint created or observed. Optional by vendor semantics (a no-auth toolkit
    # answers active with none); a target without one has nothing to watch.
    connection_id: Optional[str] = Field(default=None, alias="connectionId")
    alias: Optional[str] = None
    instruction: Optional[str] = None
    # Vendor error_message on ``failed``; the list route never carries it.
    status_reason: Optional[str] = Field(default=None, alias="statusReason")
    reinitiated: bool = False


class ConnectorListItem(_Wire):
    connector: str
    enabled: bool = True
    connected: bool = False
    connection_status: Optional[ConnectionStatus] = Field(default=None, alias="connectionStatus")
    status_reason: Optional[str] = Field(default=None, alias="statusReason")
    gateway_disabled_tools: list[str] = Field(default_factory=list, alias="disabledTools")


class ConnectorListResponse(_Wire):
    items: list[ConnectorListItem]
    next_cursor: Optional[str] = Field(default=None, alias="nextCursor")


class ConnectorAccount(_Wire):
    connection_id: str = Field(alias="connectionId")
    connector: str
    status: ConnectionStatus
    status_reason: Optional[str] = Field(default=None, alias="statusReason")
    label: str = Field(min_length=1)
    alias: Optional[str] = None
    # The newest active account for this connector: the one the vendor executes with.
    active: bool
    # Retired by a reconnect that replaced it; kept, never selectable.
    disabled: bool = False
    created_at: str = Field(alias="createdAt")
    updated_at: str = Field(alias="updatedAt")


class ConnectorAccountsResponse(_Wire):
    accounts: list[ConnectorAccount]


class RemovedConnectorAccount(_Wire):
    connection_id: str = Field(alias="connectionId")
    connector: str
    status: Literal["removed"]


class ConnectorConnectionsSummary(_Wire):
    total: int = 0
    active: int = 0
    initiated: int = 0
    failed: int = 0


class ConnectorConnectionsResponse(_Wire):
    results: list[ConnectorConnectionResult] = Field(default_factory=list)
    summary: ConnectorConnectionsSummary = Field(
        default_factory=ConnectorConnectionsSummary
    )


# ---- watched-account events (hermes-portal #2566, packages/contracts/src/connectors/events.ts) ----

class ConnectorWatchTrigger(_Wire):
    slug: str
    type: Literal["webhook", "poll"]
    fallback_reason: Optional[str] = Field(default=None, alias="fallbackReason")
    polling_interval_minutes: Optional[float] = Field(default=None, alias="pollingIntervalMinutes")


class ConnectorWatchResponse(_Wire):
    connection_id: str = Field(alias="connectionId")
    connector: str
    watched: bool
    triggers: list[ConnectorWatchTrigger]


class ConnectorEvent(_Wire):
    cursor: str
    connection_id: str = Field(alias="connectionId")
    connector: str
    trigger_slug: str = Field(alias="triggerSlug")
    occurred_at: Optional[str] = Field(default=None, alias="occurredAt")
    received_at: str = Field(alias="receivedAt")
    # The trigger's own payload; None when it was over the gateway's size cap.
    data: Optional[dict[str, Any]] = None


class ConnectorEventsResponse(_Wire):
    events: list[ConnectorEvent]
    cursor: str
