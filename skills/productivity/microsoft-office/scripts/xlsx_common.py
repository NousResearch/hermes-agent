"""Cell conversions shared by the Excel writers."""

from datetime import datetime


def excel_datetime(text: str) -> datetime | str:
    """Keep the original ISO text when an Excel datetime would lose its offset."""
    value = datetime.fromisoformat(text)
    return text if value.tzinfo is not None else value
