import json
from pathlib import Path


SAMPLE_PATH = Path(__file__).resolve().parent.parent / "sample_incidents.json"


def test_sample_incidents_count_and_schema():
    data = json.loads(SAMPLE_PATH.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) == 20

    ids = set()
    for item in data:
        assert set(item.keys()) == {"id", "error", "root_cause", "fix"}
        for key in ("id", "error", "root_cause", "fix"):
            assert isinstance(item[key], str) and item[key].strip()
        assert item["id"] not in ids
        ids.add(item["id"])
