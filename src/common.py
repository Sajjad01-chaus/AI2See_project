import json
import sys
from pathlib import Path
from typing import TypedDict


def log(event: str, **fields: object) -> None:
    print(json.dumps({"event": event, **fields}), file=sys.stderr, flush=True)


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


class Query(TypedDict):
    id: str | int
    text: str


def queries(path: Path) -> list[Query]:
    rows = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list):
        raise TypeError("Queries must be an array")
    checked: list[Query] = []
    for i, row in enumerate(rows):
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), (str, int))
            or isinstance(row["id"], bool)
            or not isinstance(row.get("text"), str)
            or not row["text"].strip()
        ):
            raise ValueError(f"Invalid query at position {i}: expected id and nonempty text")
        checked.append({"id": row["id"], "text": row["text"]})
    return checked
