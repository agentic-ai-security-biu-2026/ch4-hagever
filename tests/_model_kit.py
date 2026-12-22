"""The neural model files are optional. Without them the fallback parser compiles fewer wordings."""
from pathlib import Path

import pytest

HAS_MODEL = (Path(__file__).resolve().parents[1] / "checkpoints/core/core.int8.onnx").is_file()
needs_model = pytest.mark.skipif(not HAS_MODEL, reason="needs the optional model files (make download-models)")


def fallback_stays_safe(result):
    """Without the model, check that a law is refused or questioned, and that no data rule names only one receiver.

    Returns False when the model is there. The test then checks the exact rule.
    """
    if HAS_MODEL:
        return False
    assert result.rejected or (result.low_confidence and result.clarifications), result
    assert not any(rule.type == "data" and rule.target for rule in result.rules or []), result.rules
    return True
