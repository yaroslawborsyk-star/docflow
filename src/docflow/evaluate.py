"""Field-level accuracy against ground truth, plus the numbers a business cares about."""

from __future__ import annotations

import hashlib
import json
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path
from typing import Any

from .config import Settings
from .errors import ConfigError, PermanentError
from .extractors import Extraction, Extractor, build_extractor
from .pipeline import Pipeline
from .reader import LoadedFile
from .schema import Document, LineItem, Record, Status

HEADER = [f for f in Document.model_fields if f != "items"]
ITEM = list(LineItem.model_fields)
UNKNOWN_COST_USD = 1.0  # above the usual worst case of two full-length replies, about $0.7
_QUOTES = re.compile(r"[«»“”„\"'’ʼ`]")


# Cyrillic and Latin letters that look the same on paper: no reader could tell them apart.
_LOOKALIKES = str.maketrans("abcehikmoptxy×", "авсенікмортхух")


def normalise(value: Any) -> Any:
    """Ignore case, quote style, spacing and look-alike alphabets; the rest must match exactly."""
    if isinstance(value, str):
        text = re.sub(r"[–—−]", "-", _QUOTES.sub("", value)).casefold().translate(_LOOKALIKES)
        return re.sub(r"\s+", "", text).rstrip(".")
    return Decimal(value).normalize() if isinstance(value, Decimal) else value


def compare(expected: Document, got: Document | None) -> list[tuple[str, bool, Any, Any]]:
    """(field, correct, expected, got) for each field present on either side.

    Fields that are absent in both are not counted: they would inflate the score.
    Lines are matched by position, so a lost row costs every field after it.
    """
    result = []

    def add(name: str, e: Any, g: Any) -> None:
        if e is not None or g is not None:
            result.append((name, normalise(e) == normalise(g), e, g))

    for name in HEADER:
        add(name, getattr(expected, name), getattr(got, name) if got else None)
    got_items = got.items if got else []
    for i in range(max(len(expected.items), len(got_items))):
        e = expected.items[i] if i < len(expected.items) else None
        g = got_items[i] if i < len(got_items) else None
        for name in ITEM:
            add(f"items.{name}", getattr(e, name, None), getattr(g, name, None))
    return result


def _sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as e:
        raise ConfigError(f"Не вдалося прочитати {path}") from e


def _ratio(ok: int, n: int) -> str:
    return f"{ok / n:.1%} ({ok}/{n})" if n else "немає даних"


class SavedAnswers:
    """A folder with one <sample name>.json per document.

    `docflow evaluate --save` writes whole records there. Answers read by other means may be
    a bare Document: their time and cost are unknown, not zero.
    """

    def __init__(self, folder: Path, name: str = "") -> None:
        self.folder = folder
        self.records: dict[str, Record] = {}
        self.unusable: dict[str, str] = {}
        for path in sorted(folder.glob("*.json")):
            try:
                data = json.loads(path.read_bytes())
                if "doc_id" in data:
                    record = Record.model_validate(data)
                else:
                    record = Record(
                        doc_id="", filename=path.name, status=Status.REVIEW, document=Document.model_validate(data)
                    )
                self.records[path.stem] = record
            except (OSError, TypeError, ValueError) as e:
                self.unusable[path.stem] = type(e).__name__
        names = {r.extractor for r in self.records.values() if r.doc_id}
        if len(names) > 1:
            raise ConfigError(f"У теці {folder} відповіді різних режимів: {', '.join(sorted(names))}")
        self.bare = not names
        self.name = name or (names.pop() if names else folder.resolve().name)

    def check(self, samples: dict[str, str]) -> None:
        """Refuse to mix up two datasets that use the same file names. `samples`: file name -> sha256."""
        for file, sha in samples.items():
            record = self.records.get(Path(file).stem)
            if record and record.doc_id not in ("", sha):
                raise ConfigError(f"У теці {self.folder} відповідь {Path(file).stem}.json стосується іншого файлу")

    def write(self, record: Record) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        stem = Path(record.filename).stem
        target, draft = self.folder / f"{stem}.json", self.folder / f"{stem}.tmp"
        draft.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
        draft.replace(target)  # never a half-written answer
        self.records[stem] = record


class CostCapReached(ConfigError):
    """The next document could exceed the cap."""


class _Evaluation(Pipeline):
    """The real pipeline; saved answers replace the model, new ones are saved one by one.

    Works with one worker only: the cap must know what the previous document cost.
    """

    settle_seconds = 0  # nobody is copying files into a dataset
    stop_at_first_outage = True  # a failed attempt must not be scored as a wrong answer

    def __init__(self, settings: Settings, live: Extractor | None, saved: SavedAnswers | None, max_cost: float | None):
        super().__init__(settings, extractor=self, sinks=[])
        self.live, self.saved, self.max_cost = live, saved, max_cost
        self.name = live.name if live else saved.name
        # Only the rules work on OCR text alone, so only for them its quality is an issue.
        self.reads_images = live.reads_images if live else self.name != "baseline"
        self.paid = self.name.startswith("claude:")
        # Everything already spent on this folder counts, so repeating a command cannot double the bill.
        self.costs = {k: r.cost_usd for k, r in saved.records.items()} if saved else {}
        self.reused = 0

    def process_file(self, path: Path, doc_id: str) -> Record:
        old = self.saved.records.get(path.stem) if self.saved else None
        if self.live is None or (old and old.document):
            record = super().process_file(path, doc_id)
            if old and old.doc_id:
                record.seconds, record.cost_usd = old.seconds, old.cost_usd
            else:
                record.cost_usd = None
            self.reused += 1
            return record
        record = super().process_file(path, doc_id)
        if old:  # a failed attempt was not free
            known = None not in (old.cost_usd, record.cost_usd)
            record.cost_usd = old.cost_usd + record.cost_usd if known else None
        self.costs[path.stem] = record.cost_usd
        if self.saved:
            self.saved.write(record)
        return record

    def extract(self, file: LoadedFile) -> Extraction:
        old = self.saved.records.get(file.path.stem) if self.saved else None
        if old and old.document:
            return Extraction(old.document, old.cost_usd)
        if self.live:
            self._check_cap(file)
            return self.live.extract(file)
        raise PermanentError(old.issues[0].message if old and old.issues else "немає придатної відповіді")

    def _check_cap(self, file: LoadedFile) -> None:
        if self.max_cost is None or not self.paid:
            return
        spent = sum(UNKNOWN_COST_USD if c is None else c for c in self.costs.values())
        worst = self.live.worst_case_usd(file)
        if spent + worst > self.max_cost:
            raise CostCapReached(
                f"Зупинено на ліміті ${self.max_cost:g}: враховано ${spent:.4f}, "
                f"наступний документ може коштувати до ${worst:.4f}"
            )


def _select(root: Path, split: str, documents: list[str]) -> tuple[list[dict], set[str]]:
    """Chosen truth entries and the layouts known from dev."""
    try:
        truth = json.loads((root / "ground_truth.json").read_text(encoding="utf-8"))["documents"]
    except OSError as e:
        raise ConfigError(f"Не вдалося прочитати {root / 'ground_truth.json'}") from e
    dev_layouts = {t["layout"] for t in truth if t["split"] == "dev"}
    splits = sorted({t["split"] for t in truth})
    truth = [t for t in truth if split in ("all", t["split"])]
    if not truth:
        raise ConfigError(f"У наборі «{split}» немає документів. Доступні набори: {', '.join([*splits, 'all'])}")
    if documents:
        names = {name for t in truth for name in (t["file"], Path(t["file"]).stem)}
        if unknown := [d for d in documents if d not in names]:
            raise ConfigError(f"У наборі «{split}» немає: {', '.join(unknown)}")
        truth = [t for t in truth if t["file"] in documents or Path(t["file"]).stem in documents]
    if len({Path(t["file"]).stem for t in truth}) < len(truth):
        raise ConfigError("У наборі є файли, що відрізняються лише розширенням")
    return truth, dev_layouts


def _dataset_label(root: Path) -> str:
    """Empty for data/, so other datasets never overwrite its reports."""
    root = root.resolve()
    if root == Path("data").resolve():
        return ""
    return f"{root.parent.name}_{root.name}" if root.name == "data" else root.name


def run_evaluation(
    settings: Settings,
    split: str,
    show_errors: bool = False,
    root: Path = Path("data"),
    saved: SavedAnswers | None = None,
    offline: bool = False,
    documents: list[str] | None = None,
    max_cost: float | None = None,
    note: str = "",
) -> str:
    """Answers already in `saved` are reused, new ones are added to it. `offline` never calls a model."""
    if settings.extractor == "claude" and not offline and not saved:
        raise ConfigError(
            "У режимі claude вкажіть теку для відповідей: --save ТЕКА. Вони платні й без неї пропадуть, "
            "якщо запуск зупиниться"
        )
    truth, dev_layouts = _select(root, split, documents or [])
    samples = {t["file"]: _sha256(root / "samples" / t["file"]) for t in truth}
    live = None if offline else build_extractor(settings)
    partial = bool(documents)
    if saved:
        saved.check(samples)
        if live and (saved.unusable or saved.records and (saved.bare or saved.name != live.name)):
            raise ConfigError(f"У теці {saved.folder} є інші файли або відповіді іншого режиму. Вкажіть нову теку")
        if offline and not saved.bare:
            # A record exists for every document that was tried, failures included: the rest was never asked.
            tried = {r.doc_id for r in saved.records.values()}
            partial |= not tried.issuperset(samples.values())
            truth = [t for t in truth if samples[t["file"]] in tried]
            if not truth:
                raise ConfigError(f"У теці {saved.folder} немає відповідей для набору «{split}»")

    with tempfile.TemporaryDirectory() as tmp:
        inbox = Path(tmp) / "inbox"
        inbox.mkdir()
        for t in truth:
            (inbox / t["file"]).symlink_to((root / "samples" / t["file"]).resolve())
        # The real pipeline with throwaway state, so duplicates and routing are measured too.
        # One worker: otherwise time per document would include waiting for the OCR lock.
        throwaway = settings.model_copy(update={"inbox": inbox, "var": Path(tmp), "workers": 1})
        pipeline = _Evaluation(throwaway, live, saved, max_cost)
        stopped = ""
        try:
            pipeline.run()
        except CostCapReached as e:
            stopped = str(e)
        records = {r.filename: r for r in pipeline.store.records()}
        name = pipeline.name
        pipeline.store.close()
    read = {r.doc_id for r in records.values()}
    skipped = sum(samples[t["file"]] in read and t["file"] not in records for t in truth)
    if stopped:
        partial = True
        left = [t["file"] for t in truth if samples[t["file"]] not in read]
        truth = [t for t in truth if samples[t["file"]] in read]
        stopped += f". Не прочитано {len(left)}: {', '.join(left)}"
        if not truth:
            raise ConfigError(stopped)

    by_field: dict[str, list[bool]] = defaultdict(list)
    by_quality: dict[str, list[bool]] = defaultdict(list)
    by_layout: dict[str, list[bool]] = defaultdict(list)
    layout_documents: Counter[str] = Counter()
    errors: list[str] = []
    clean = clean_accepted = defects = defects_caught = defects_exact = accepted = silent = perfect = scored = 0
    for t in truth:
        if t["expected_status"] == "duplicate_file":
            continue
        record = records[t["file"]]
        rows = compare(Document.model_validate(t["expected"]), record.document)
        scored += 1
        layout = "known" if t["layout"] in dev_layouts else "new"
        layout_documents[layout] += 1
        wrong = [r for r in rows if not r[1]]
        perfect += not wrong
        for field, ok, e, g in rows:
            by_field[field].append(ok)
            by_quality[t["quality"]].append(ok)
            by_layout[layout].append(ok)
            if not ok:
                errors.append(f"{t['file']} [{t['quality']}] {field}: очікувалось {e!s}, отримано {g!s}")
        is_accepted = record.status is Status.ACCEPTED
        accepted += is_accepted
        silent += is_accepted and bool(wrong)
        if t["expected_status"] == "review":
            defects += 1
            found = {i.code.value for i in record.issues}
            in_review = record.status is Status.REVIEW
            defects_caught += in_review and set(t["expected_issues"]) <= found
            defects_exact += in_review and set(t["expected_issues"]) == found
        else:
            clean += 1
            clean_accepted += is_accepted

    every = [ok for oks in by_field.values() for ok in oks]
    costs = [r.cost_usd for r in records.values()]
    # Bare answers carry neither time nor cost.
    timed = not (offline and saved.bare)
    seconds = sorted(r.seconds for r in records.values())
    summary = {
        "extractor": name,
        "split": split,
        "documents": len(truth),
        "field_accuracy": [sum(every), len(every)],
        "perfect_documents": [perfect, scored],
        "defects_caught": [defects_caught, defects],
        "defects_caught_exact": [defects_exact, defects_caught],
        "clean_auto_accepted": [clean_accepted, clean],
        "accepted_with_errors": [silent, accepted],
        "file_duplicates_skipped": skipped,
        "median_seconds": statistics.median(seconds) if timed else None,
        "max_seconds": seconds[-1] if timed else None,
        "cost_usd": None if None in costs else round(sum(costs), 4),
        "by_field": {k: [sum(v), len(v)] for k, v in by_field.items()},
        "by_quality": {k: [sum(v), len(v)] for k, v in by_quality.items()},
        "by_layout": {
            k: {"documents": layout_documents[k], "field_accuracy": [sum(by_layout[k]), len(by_layout[k])]}
            for k in ("known", "new")
        },
    }
    took = f"{statistics.median(seconds):.1f} с / {seconds[-1]:.1f} с" if timed else "не вимірювалось"
    if not timed:
        cost = "не вимірювалось"
    elif not name.startswith("claude:"):
        cost = "не використовується"
    else:
        known = [c for c in costs if c is not None]
        cost = f"${round(sum(known), 4)}"
        if len(known) < len(costs):
            cost = f"невідома для {len(costs) - len(known)} з {len(costs)} документів, решта {cost}"
    label = _dataset_label(root)
    if partial:
        note = f"{note} Неповний набір: {len(truth)} док.".strip()
    if pipeline.reused and timed:
        note = f"{note} Збережених відповідей використано повторно: {pipeline.reused}.".strip()
    lines = [
        f"# Оцінка: {name}, набір {f'{label}, ' if label else ''}{split}",
        "",
        *([stopped, ""] if stopped else []),
        *([note, ""] if note else []),
        "Дані синтетичні.",
        "",
        "| Метрика | Значення |",
        "|---|---|",
        f"| Точність за полями | {_ratio(*summary['field_accuracy'])} |",
        f"| Документи без жодної помилки | {_ratio(perfect, scored)} |",
        f"| Документи з дефектом: спіймані з правильною причиною* | {_ratio(defects_caught, defects)} |",
        f"| З них лише з потрібними зауваженнями, без зайвих | {_ratio(defects_exact, defects_caught)} |",
        f"| Чисті документи, прийняті без людини | {_ratio(clean_accepted, clean)} |",
        f"| Прийняті з непоміченою помилкою (менше = краще) | {_ratio(silent, accepted)} |",
        f"| Копій файлів пропущено | {skipped} |",
        f"| Час на документ, медіана / максимум | {took} |",
        f"| Вартість API | {cost} |",
        "",
        "\\* Документ зараховано, якщо серед зауважень є всі потрібні, навіть коли поруч були й інші.",
        "",
        "| Макети | Документів | Точність |",
        "|---|---|---|",
        *(
            f"| {title} | {layout_documents[k]} | {_ratio(sum(by_layout[k]), len(by_layout[k]))} |"
            for k, title in (("known", "знайомі макети"), ("new", "нові макети"))
        ),
        "",
        "Знайомий макет трапляється в наборі dev, на якому налаштовували правила. Нового там немає.",
        "",
        "| Якість | Точність |",
        "|---|---|",
        *(f"| {k} | {_ratio(sum(v), len(v))} |" for k, v in sorted(by_quality.items())),
        "",
        "| Поле | Точність |",
        "|---|---|",
        *(f"| {k} | {_ratio(sum(v), len(v))} |" for k, v in by_field.items()),
    ]
    # A part of a dataset must not replace the full report.
    reports = settings.var / "reports" if partial else Path("reports")
    reports.mkdir(parents=True, exist_ok=True)
    parts = ["eval", name, label, split, "partial" if partial else ""]
    stem = re.sub(r"[^\w.-]", "_", "_".join(filter(None, parts)))
    (reports / f"{stem}.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (reports / f"{stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines += ["", f"Звіт: {reports / stem}.md"]
    if offline:
        usable = {k for k, r in saved.records.items() if r.document}
        missing = [t["file"] for t in truth if t["file"] in records and Path(t["file"]).stem not in usable]
        lines += [f"Без придатної відповіді: {len(missing)}", *missing]
    return "\n".join(lines + (["", "Помилки:", *errors] if show_errors else []))
