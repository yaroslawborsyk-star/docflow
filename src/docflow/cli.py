from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Annotated, get_args

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.table import Table

from .config import Settings, get_settings
from .errors import ConfigError, ReviewError
from .logs import setup_logging
from .pipeline import Pipeline
from .schema import FIELD_LABELS, UNDECIDED, DocType, Document, IssueCode, Record, Status
from .sinks.base import STATUS_LABELS
from .text import amount, printable
from .validate import validate

app = typer.Typer(no_args_is_help=True, help="Обробка рахунків і накладних", pretty_exceptions_enable=False)
review = typer.Typer(no_args_is_help=True, help="Черга ручної перевірки")
app.add_typer(review, name="review")


class _SafeConsole(Console):
    def render_str(self, text: str, **options):  # every string goes through here, table cells too
        return super().render_str(printable(text), **options)


# Everything printed may contain text from documents, so markup is off for all of it.
out = _SafeConsole(markup=False, emoji=False, highlight=False)

COUNT_LABELS = {
    "accepted": "прийнято",
    "review": "на перевірку",
    "failed": "тимчасовий збій, буде повтор",
    "skipped": "вже оброблено раніше",
    "settling": "ще копіюється, буде під час наступного запуску",
    "delivered": "доставлено",
    "delivery_failed": "не доставлено",
    "delivery_postponed": "доставку відкладено",
}
DELIVERY_LABELS = {"pending": "у черзі", "sent": "доставлено", "dead": "не доставлено"}


def _settings() -> Settings:
    try:
        return get_settings()
    except ValidationError as e:
        # Names only: a value may be a secret.
        names = ", ".join(str(err["loc"][0]) for err in e.errors())
        raise _fail(f"Неправильне значення в налаштуваннях: {names}") from None


def _pipeline() -> Pipeline:
    settings = _settings()
    setup_logging(settings.var)
    return Pipeline(settings)


def _fail(message: str) -> typer.Exit:
    out.print(message, style="red", soft_wrap=True)
    return typer.Exit(1)


def _counts(counts: dict[str, int]) -> str:
    return " · ".join(f"{label}: {counts[key]}" for key, label in COUNT_LABELS.items() if counts.get(key))


def _stopped(error: ConfigError) -> typer.Exit:
    """What had been done before the error, then the error itself."""
    if error.counts is not None:
        done = any(error.counts.get(state) for state in Status)
        text = " · ".join(filter(None, ["" if done else "нових документів не оброблено", _counts(error.counts)]))
        out.print(f"До зупинки: {text}")
    return _fail(str(error))


@app.command()
def run() -> None:
    """Обробити все нове у вхідній теці."""
    _run(_pipeline())


def _run(pipeline: Pipeline) -> None:
    try:
        counts = pipeline.run()
    except ConfigError as e:
        raise _stopped(e) from None
    out.print(_counts(counts) or "Нових документів немає")


@app.command()
def watch(interval: Annotated[int, typer.Option(min=1, help="Секунд між запусками")] = 60) -> None:
    """Запускати обробку за розкладом: через сервер Prefect, якщо задано PREFECT_API_URL, інакше самостійно."""
    _settings()
    from .flow import serve

    try:
        serve(interval)
    except ConfigError as e:
        raise _stopped(e) from None


@app.command()
def demo(source: Path = Path("data/samples")) -> None:
    """Скопіювати приклади у вхідну теку й обробити."""
    if not source.is_dir():
        raise _fail(f"Немає теки {source}")
    inbox = _settings().inbox
    inbox.mkdir(parents=True, exist_ok=True)
    for file in sorted(source.iterdir()):
        if file.is_file():
            shutil.copy2(file, inbox / file.name)
    pipeline = _pipeline()
    pipeline.settle_seconds = 0  # the copying is over
    _run(pipeline)


@app.command()
def status() -> None:
    """Скільки документів у якому стані та що не доставлено."""
    store = _pipeline().store
    for state in Status:
        out.print(f"{STATUS_LABELS[state]:<13} {len(store.records(state))}")
    for sink, state, n in store.outbox_counts():
        out.print(f"{sink}: {DELIVERY_LABELS[state]} {n}")


@app.command()
def redeliver(
    all_: Annotated[bool, typer.Option("--all", help="Вивантажити заново всі документи, а не лише помилки")] = False,
    sink: Annotated[list[str] | None, typer.Option(help="Куди саме (разом із --all), можна кілька разів")] = None,
) -> None:
    """Повторити доставки, які завершилися помилкою, або вивантажити все заново.

    Без --sink команда --all заповнює лише таблиці: історія в Telegram не дублюється.
    """
    pipeline = _pipeline()
    if sink and not all_:
        raise _fail("--sink працює лише разом із --all")
    names = [s.name for s in pipeline.sinks]
    if unknown := set(sink or []) - set(names):
        raise _fail(f"Не підключено: {', '.join(sorted(unknown))}. Доступні: {', '.join(names)}")
    tables = [s.name for s in pipeline.sinks if not getattr(s, "notifies", False)]
    queued, counts = pipeline.redeliver((sink or tables) if all_ else None)
    out.print(f"Документів для вивантаження: {queued}" if all_ else f"Повернуто в чергу: {queued}")
    if counts:
        out.print(_counts(counts))


@app.command()
def evaluate(
    extractor: Annotated[str | None, typer.Option(help="baseline, claude або ollama")] = None,
    split: Annotated[str, typer.Option(help="dev, test або all; для --data data/holdout: holdout")] = "test",
    errors: Annotated[bool, typer.Option(help="Показати кожну помилку")] = False,
    save: Annotated[
        Path | None,
        typer.Option(
            help="Тека для відповідей: пишуться після кожного документа, повторний запуск бере готові. "
            "У режимі claude обов'язкова"
        ),
    ] = None,
    answers: Annotated[
        Path | None, typer.Option(help="Перерахувати відповіді з теки --save, не звертаючись до моделі")
    ] = None,
    doc: Annotated[list[str] | None, typer.Option(help="Лише цей документ, можна кілька разів")] = None,
    max_cost: Annotated[
        float | None,
        typer.Option(
            min=0,
            help="Ліміт витрат у доларах, разом з уже збереженими відповідями. Перед кожним документом береться "
            "найгірший випадок (близько $0.7 на документ), тому менший ліміт не дозволить жодного запиту",
        )
    ] = None,
    data: Annotated[Path, typer.Option(help="Тека набору: samples/ і ground_truth.json")] = Path("data"),
) -> None:
    """Порівняти витягнуті дані з еталоном і записати звіт у reports/, а для частини набору у var/reports/."""
    from .evaluate import SavedAnswers, run_evaluation

    settings = _settings()
    if answers and (save or extractor or max_cost is not None):
        raise _fail("--answers не звертається до моделі, тому не поєднується з --save, --extractor і --max-cost")
    if answers and not answers.is_dir():
        raise _fail(f"Немає теки {answers}")
    if extractor:
        known = get_args(Settings.model_fields["extractor"].annotation)
        if extractor not in known:
            raise _fail(f"Невідомий режим витягування: {extractor}. Доступні: {', '.join(known)}")
        settings = settings.model_validate({**settings.model_dump(by_alias=True), "DOCFLOW_EXTRACTOR": extractor})
    if max_cost is not None and settings.extractor != "claude":
        raise _fail("--max-cost має сенс лише в режимі claude: інші безкоштовні")
    setup_logging(settings.var)
    folder = answers or save
    try:
        text = run_evaluation(
            settings, split, errors, data, SavedAnswers(folder) if folder else None, bool(answers), doc, max_cost
        )
        out.print(text, soft_wrap=True)
    except ConfigError as e:
        if e.counts is not None:
            out.print(f"До зупинки оброблено документів: {sum(e.counts.get(state, 0) for state in Status)}")
        raise _fail(str(e)) from None


def _find(pipeline: Pipeline, doc_id: str) -> tuple[Record, Path]:
    found = pipeline.store.get(doc_id)
    if not found:
        raise _fail(f"Документ {doc_id} не знайдено або знайдено кілька")
    return found


def _in_review(pipeline: Pipeline, doc_id: str) -> tuple[Record, Path]:
    record, path = _find(pipeline, doc_id)
    if record.status not in UNDECIDED:
        raise _fail(f"Документ не чекає на перевірку: {STATUS_LABELS[record.status]}")
    return record, path


def _extraction_failed(record: Record) -> bool:
    return any(i.code is IssueCode.EXTRACTION_FAILED for i in record.issues)


def _corrected(document: Document | None, pairs: list[str]) -> Document:
    """The document with the fields a human typed in; starts empty if nothing was extracted."""
    if document:
        data = document.model_dump(mode="json")
    else:
        data = {**dict.fromkeys(Document.model_fields), "items": []}
    for pair in pairs:
        field, sep, value = pair.partition("=")
        if not sep or field not in data:
            raise _fail(f"Невідоме поле: {pair}. Доступні: {', '.join(data)}")
        try:
            data[field] = json.loads(value) if field == "items" else (value or None)
        except json.JSONDecodeError as e:
            raise _fail(f"Поле items має бути списком у форматі JSON, помилка в символі {e.pos + 1}") from None
    if data["doc_type"] is None:
        raise _fail(f"Вкажіть тип документа: --set doc_type=… ({', '.join(DocType)})")
    try:
        return Document.model_validate(data)
    except ValidationError as e:
        raise _fail("\n".join(_explain(err) for err in e.errors())) from None


def _explain(error: dict) -> str:
    field, *rest = error["loc"]
    where = f"«{FIELD_LABELS[field]}» ({'.'.join(map(str, error['loc']))})"
    if error["type"] == "missing":
        return f"{where}: значення не вказано"
    if error["type"] == "extra_forbidden":
        return f"{where}: такого поля немає"
    return f"{where}: неправильне значення {error['input']}"


def _warn_undelivered(pipeline: Pipeline, record: Record) -> None:
    for sink, state, error in pipeline.store.undelivered(record.doc_id):
        if state == "dead":
            text = f"не доставлено ({error}). Після виправлення: docflow redeliver"
        else:
            text = "сервіс тимчасово недоступний, повтор під час наступного запуску"
        out.print(f"Рішення збережено, але {sink}: {text}", style="yellow")


@review.command("list")
def review_list() -> None:
    """Показати документи, які чекають на людину."""
    table = Table("ID", "Файл", "Постачальник", "Разом", "Зауваження")
    store = _pipeline().store
    for r in [*store.records(Status.REVIEW), *store.records(Status.FAILED)]:
        d = r.document
        notes = [i.message for i in r.issues]
        if r.status is Status.FAILED:
            _, path = store.get(r.doc_id)
            if path.is_file():
                notes.append("Чекає на повторну обробку (docflow run)")
            else:
                notes.append("Файлу немає у вхідній теці: поверніть його або відхиліть документ")
        table.add_row(
            r.doc_id[:12],
            r.filename,
            (d and d.supplier_name) or "",
            amount(d.total) if d and d.total is not None else "",
            "\n".join(notes),
        )
    out.print(table)


@review.command("show")
def review_show(doc_id: str) -> None:
    """Показати документ повністю: шлях до файлу, дані та зауваження."""
    record, path = _find(_pipeline(), doc_id)
    out.print(str(path), markup=False)
    out.print_json(printable(record.model_dump_json()))


@review.command("approve")
def review_approve(
    doc_id: str,
    set_: Annotated[list[str] | None, typer.Option("--set", help="поле=значення, можна кілька разів")] = None,
    force: Annotated[bool, typer.Option(help="Прийняти, навіть якщо перевірки не проходять")] = False,
) -> None:
    """Виправити поля, якщо треба, і прийняти документ."""
    pipeline = _pipeline()
    record, path = _in_review(pipeline, doc_id)
    if record.document is None and not set_:
        raise _fail(
            "Дані не витягнуто. Введіть їх вручну: --set doc_type=invoice --set number=… "
            f"або повторіть обробку: docflow review retry {doc_id}"
        )
    document = _corrected(record.document, set_ or [])
    issues = validate(document)
    if issues and not force:
        raise _fail("Перевірки не проходять:\n" + "\n".join(i.message for i in issues) + "\nПрийняти все одно: --force")
    try:
        saved = pipeline.resolve(
            record.model_copy(update={"document": document, "issues": issues}), path, Status.ACCEPTED, force
        )
    except ReviewError as e:
        raise _fail(str(e)) from None
    out.print("Прийнято")
    kept = [i.message for i in saved.issues]
    for title, messages in (
        ("Знято зауваження", [i.message for i in record.issues if i.message not in kept]),
        ("Прийнято попри зауваження", kept),
    ):
        for message in messages:
            out.print(f"{title}: {message}")
    _warn_undelivered(pipeline, saved)


@review.command("reject")
def review_reject(doc_id: str) -> None:
    """Відхилити документ."""
    pipeline = _pipeline()
    record, path = _in_review(pipeline, doc_id)
    try:
        saved = pipeline.resolve(record, path, Status.REJECTED)
    except ReviewError as e:
        raise _fail(str(e)) from None
    out.print("Відхилено")
    _warn_undelivered(pipeline, saved)


@review.command("reopen")
def review_reopen(doc_id: str) -> None:
    """Повернути прийнятий або відхилений документ на перевірку, щоб виправити рішення."""
    pipeline = _pipeline()
    record, path = _find(pipeline, doc_id)
    if record.status in UNDECIDED:
        raise _fail(f"Документ і так чекає на рішення: {STATUS_LABELS[record.status]}")
    try:
        saved = pipeline.resolve(record, path, Status.REVIEW)
    except ReviewError as e:
        raise _fail(str(e)) from None
    out.print(f"Повернуто на перевірку. Виправити: docflow review approve {doc_id} --set поле=значення", soft_wrap=True)
    _warn_undelivered(pipeline, saved)


@review.command("retry")
def review_retry(
    doc_id: Annotated[str | None, typer.Argument()] = None,
    failed: Annotated[bool, typer.Option("--failed", help="Усі документи, з яких не вдалося витягнути дані")] = False,
) -> None:
    """Повернути на повторну обробку документи, з яких не вдалося витягнути дані."""
    if bool(doc_id) == failed:
        raise _fail("Вкажіть або ID документа, або --failed")
    pipeline = _pipeline()
    if doc_id:
        record, _ = _in_review(pipeline, doc_id)
        if not _extraction_failed(record):
            raise _fail("Дані вже витягнуто. Виправити поля: docflow review approve ID --set поле=значення")
        records = [record]
    else:
        records = [r for r in pipeline.store.records(Status.REVIEW) if _extraction_failed(r)]
    missing = pipeline.retry(r.doc_id for r in records)
    if queued := len(records) - len(missing):
        out.print(f"Буде оброблено під час наступного запуску (docflow run): {queued}")
    elif not records:
        out.print("Таких документів немає")
    if missing:
        names = ", ".join(r.filename for r in records if r.doc_id in missing)
        raise _fail(f"Файлу немає у вхідній теці або його змінено: {names}. Покладіть оригінал назад і повторіть")


if __name__ == "__main__":
    app()
