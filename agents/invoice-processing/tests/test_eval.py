# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Tests for the deterministic layer of eval.py, on the shipped cases."""

import json
from pathlib import Path

import pytest
from eval.eval import PROJECT_ROOT, evaluate_case
from invoice_processing.shared_libraries.master_data_loader import load_master_data

_VENDOR = "Vendor Information"
_DETAILS = "Invoice Details"


def _case_file(folder: str, case_id: str) -> Path:
    return PROJECT_ROOT / folder / case_id / "Postprocessing_Data.json"


def _evaluate(gt_file: Path, agent_file: Path) -> dict:
    return evaluate_case("case", gt_file, agent_file, 0.02, master=load_master_data())


def _evaluate_field(
    tmp_path: Path, section: str, field: str, gt_value: str, agent_value: str
) -> dict:
    """Evaluate the case_002 ground truth against itself, except for one field."""
    source = _case_file("exemplary_data", "case_002").read_text(encoding="utf-8")
    files = {"gt": gt_value, "agent": agent_value}
    for name, value in files.items():
        data = json.loads(source)
        data[section][field] = value
        (tmp_path / name).write_text(json.dumps(data), encoding="utf-8")
    return _evaluate(tmp_path / "gt", tmp_path / "agent")


@pytest.mark.parametrize(
    ("case_id", "status", "mismatches"),
    [
        ("case_001", "FAIL", ["total_tax: 63.80 vs 95.70"]),
        ("case_002", "PASS", []),
        ("case_005", "FAIL", ["Decision: ACCEPT vs REJECT"]),
    ],
)
def test_shipped_cases_fail_only_on_real_differences(
    case_id: str, status: str, mismatches: list[str]
) -> None:
    """The agent writes the same tax ID as the ground truth, with spaces."""
    result = _evaluate(
        _case_file("exemplary_data", case_id), _case_file("data/agent_output", case_id)
    )
    assert result["vendor"]["all_match"] is True
    assert result["mismatches"] == mismatches
    assert result["status"] == status


@pytest.mark.parametrize(
    ("gt_value", "agent_value"),
    [
        ("51824753556", "51 824 753 556"),
        ("51 824 753 556", "51824753556"),
        ("GB123456789", "GB 123 4567 89"),
        ("GB123456789", "gb123456789"),  # letter case never counted
    ],
)
def test_same_tax_id_matches(tmp_path: Path, gt_value: str, agent_value: str) -> None:
    """Spaces inside the number do not make it another number."""
    result = _evaluate_field(tmp_path, _VENDOR, "Tax ID", gt_value, agent_value)
    assert result["status"] == "PASS"


@pytest.mark.parametrize(
    ("gt_value", "agent_value"),
    [
        ("51824753556", "64 560 747 633"),  # another vendor
        ("51824753556", "51 824 753 557"),  # digit changed
        ("51824753556", "51 824 753 565"),  # digits swapped
        ("51824753556", "51 824 753 55"),  # digit dropped
        ("51824753556", "51-824-753-556"),  # other separators
        ("51824753556", ""),
        ("", "51 824 753 556"),
        ("012345678", "12 345 678"),  # leading zero dropped
        ("GB123456789", "123 4567 89"),  # country prefix dropped
        ("GB123456789", "GR 123 4567 89"),  # country prefix changed
    ],
)
def test_different_tax_id_fails(
    tmp_path: Path, gt_value: str, agent_value: str
) -> None:
    """Only the spaces are forgiven."""
    result = _evaluate_field(tmp_path, _VENDOR, "Tax ID", gt_value, agent_value)
    assert result["vendor"]["Tax ID"]["match"] is False
    assert result["status"] == "FAIL"


@pytest.mark.parametrize(
    ("section", "field", "gt_value", "agent_value"),
    [
        (_VENDOR, "Vendor Name", "Precision Tech", "PrecisionTech"),
        (_DETAILS, "Vendor Invoice", "INV-00002", "INV - 00002"),
    ],
)
def test_spaces_still_count_in_other_fields(
    tmp_path: Path, section: str, field: str, gt_value: str, agent_value: str
) -> None:
    """Plain string fields are compared as before."""
    result = _evaluate_field(tmp_path, section, field, gt_value, agent_value)
    assert result["status"] == "FAIL"
