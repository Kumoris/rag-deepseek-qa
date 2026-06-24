import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from evals.run_eval import validate_dataset


def test_eval_dataset_schema_loads():
    value = json.loads((PROJECT_ROOT / "evals" / "eval_dataset.json").read_text(encoding="utf-8"))

    assert validate_dataset(value)
