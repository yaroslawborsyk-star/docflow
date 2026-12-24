"""Score answers that were read by other means, e.g. by agents, and saved as doc_NNN.json (the Document schema).

Reading is replaced by the saved answer; checks, duplicates and routing are the real pipeline.
For answers saved by `docflow evaluate --save` use `docflow evaluate --answers`.
Run from the project folder:

    uv run python scripts/evaluate_answers.py ANSWERS_DIR claude-code test
"""

from __future__ import annotations

import argparse
from pathlib import Path

from docflow.config import Settings
from docflow.errors import ConfigError
from docflow.evaluate import SavedAnswers, run_evaluation

NOTES = {
    "claude-code": "Читання через Claude Code, не через API: сторінки прочитали агенти Claude Code "
    "за тією самою інструкцією і схемою, без доступу до еталона."
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Оцінити збережені відповіді")
    parser.add_argument("answers", type=Path, help="тека з doc_NNN.json")
    parser.add_argument("name", help="назва режиму, напр. claude-code")
    parser.add_argument("split", choices=["dev", "test", "all"])
    args = parser.parse_args(argv)
    if not args.answers.is_dir():
        parser.error(f"немає теки {args.answers}")
    note = NOTES.get(args.name, "Відповіді збережено заздалегідь, тут виміряно лише їхню точність.")
    try:
        answers = SavedAnswers(args.answers, args.name)
        print(run_evaluation(Settings(_env_file=None), args.split, True, saved=answers, offline=True, note=note))
    except ConfigError as e:
        parser.error(str(e))


if __name__ == "__main__":
    main()
