"""Expected credential selection failures shared by usage fetchers."""


class UsageCredentialUnavailable(RuntimeError):
    """Only fixed text is safe to show in usage diagnostics and logs."""

    def __init__(self, *, model_cooldown: bool = False) -> None:
        if model_cooldown:
            super().__init__("cannot select an account during a model-specific cooldown. Retry after the cooldown ends")
        else:
            super().__init__("every configured credential is cooling down or disabled")
