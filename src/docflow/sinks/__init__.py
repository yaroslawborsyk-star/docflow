from ..config import Settings
from .base import Sink


def build_sinks(settings: Settings) -> list[Sink]:
    """Excel always works; the cloud sinks switch on when their credentials are set."""
    from .excel import ExcelSink

    sinks: list[Sink] = [ExcelSink(settings.var / "documents.xlsx")]
    if settings.google_sheet_id:
        from .gsheets import GoogleSheetsSink

        sinks.append(GoogleSheetsSink(settings.google_sheet_id, settings.google_credentials))
    if settings.telegram_token and settings.telegram_chat_id:
        from .telegram import TelegramNotifier

        sinks.append(TelegramNotifier(settings.telegram_token.get_secret_value(), settings.telegram_chat_id))
    return sinks
