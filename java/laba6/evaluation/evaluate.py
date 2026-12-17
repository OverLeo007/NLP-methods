"""Оценить полноту фактов в топ-5 и MRR@5 готового гибридного поискового индекса."""

import argparse
import json
import subprocess
import sys
from pathlib import Path


def evidence_id(reference: str, pages: dict[str, str]) -> str:
    """Подставить адрес страницы перед якорем или вернуть исходный ID."""
    alias, marker, anchor = reference.partition("#")
    if marker and alias in pages:
        return f"{pages[alias]}#{anchor}"
    return reference


def search(jar: Path, model: Path, algorithm: str, query: str) -> list[str]:
    """Получить ранжированные ID из штатной команды search."""
    command = [
        "java",
        "-Dfile.encoding=UTF-8",
        "-Dstdout.encoding=UTF-8",
        "-Dstderr.encoding=UTF-8",
        "--enable-native-access=ALL-UNNAMED",
        "--sun-misc-unsafe-memory-access=allow",
        "-jar",
        str(jar),
        "search",
        "--hybrid",
        "--model",
        str(model),
        "--algorithm",
        algorithm,
        "--top",
        "5",
        "--query",
        query,
    ]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", check=True)
    return [hit["id"] for hit in json.loads(result.stdout)["hits"]]


def score(top5: list[str], facts: list[dict], pages: dict[str, str]) -> dict:
    """Для каждого факта учесть самый ранний из всех подтверждающих фрагментов."""
    if not facts:
        raise ValueError("У вопроса нет обязательных фактов")
    if len(top5) > 5 or len(set(top5)) != len(top5):
        raise ValueError("Ожидалась выдача из пяти или менее уникальных фрагментов")

    ranks = {identifier: rank for rank, identifier in enumerate(top5, start=1)}
    fact_ranks = []
    for fact in facts:
        sources = fact["sources"]
        if not isinstance(sources, list) or not sources:
            raise ValueError(f"Отсутствуют источники факта: {fact['fact']}")
        ids = [evidence_id(source, pages) for source in sources]
        fact_ranks.append(
            min((ranks[identifier] for identifier in ids if identifier in ranks), default=None)
        )
    found = [rank for rank in fact_ranks if rank is not None]
    return {
        "top5": top5,
        "fact_ranks": fact_ranks,
        "complete": len(found) == len(facts),
        "rr_at_5": 1 / min(found) if found else 0.0,
    }


def main() -> None:
    """Прочитать выбранную группу и вывести проверяемые измерения в JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, required=True, help="JSON с вопросами и фактами")
    parser.add_argument("--split", required=True, help="Значение поля split для оценки")
    parser.add_argument("--model", type=Path, required=True, help="Каталог обученной модели")
    parser.add_argument("--algorithm", choices=("word2vec", "lstm"), required=True)
    parser.add_argument("--output", type=Path, help="Сохранить копию вывода в UTF-8")
    args = parser.parse_args()

    libs = Path(__file__).resolve().parents[2] / "semantic-analyzer" / "build" / "libs"
    jars = list(libs.glob("semantic-analyzer-*.jar"))
    if len(jars) != 1:
        parser.error("Соберите semantic-analyzer. В build/libs должен быть один JAR модуля")
    evaluation = json.loads(args.questions.read_text(encoding="utf-8-sig"))
    questions = [
        question for question in evaluation["questions"] if question["split"] == args.split
    ]
    if not questions:
        parser.error(f"Нет вопросов в группе {args.split}")
    if len({question["id"] for question in questions}) != len(questions):
        parser.error(f"Повторяются ID вопросов в группе {args.split}")

    results = []
    for question in questions:
        print(f"{args.algorithm} / {args.split} / {question['id']}", file=sys.stderr, flush=True)
        top5 = search(jars[0], args.model, args.algorithm, question["query"])
        metrics = score(top5, question["facts"], evaluation.get("sources", {}))
        results.append({"id": question["id"], "query": question["query"], **metrics})

    full_count = sum(result["complete"] for result in results)
    report = {
        "algorithm": args.algorithm,
        "split": args.split,
        "question_count": len(results),
        "full_count": full_count,
        "coverage_at_5": full_count / len(results),
        "mrr_at_5": sum(result["rr_at_5"] for result in results) / len(results),
        "questions": results,
    }
    output = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(output + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    try:
        main()
    except subprocess.CalledProcessError as error:
        sys.exit(f"Команда search завершилась с кодом {error.returncode}.\n{error.stderr}")
    except (OSError, KeyError, ValueError) as error:
        sys.exit(str(error))
