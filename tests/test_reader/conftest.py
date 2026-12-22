from __future__ import annotations

import difflib
import os
import pathlib

import pandas as pd
import pytest

SNAPSHOT_DIR = pathlib.Path("tests/testdata/snapshots")
UPDATE_ENV_VAR = "MSREPORT_UPDATE_SNAPSHOTS"
MAX_DIFF_LINES = 40


def _serialize_table(table: pd.DataFrame) -> tuple[str, str]:
    values = table.to_csv(sep="\t", index=True, index_label="<index>", na_rep="<NaN>", lineterminator="\n")
    dtype_lines = [f"<index>\t{table.index.dtype}", f"<index name>\t{table.index.name}"]
    dtype_lines.extend(f"{column}\t{dtype}" for column, dtype in zip(table.columns, table.dtypes, strict=True))
    dtypes = "\n".join(dtype_lines) + "\n"
    return values, dtypes


def _format_diff(filename: str, expected: str, actual: str) -> str:
    diff_lines = list(
        difflib.unified_diff(
            expected.splitlines(keepends=True),
            actual.splitlines(keepends=True),
            fromfile=f"expected/{filename}",
            tofile=f"actual/{filename}",
        )
    )
    shown = "".join(diff_lines[:MAX_DIFF_LINES])
    if len(diff_lines) > MAX_DIFF_LINES:
        shown += f"... ({len(diff_lines) - MAX_DIFF_LINES} more diff lines omitted)\n"
    return f"Mismatch in {filename}:\n{shown}"


@pytest.fixture
def assert_matches_snapshot():
    def _assert(table: pd.DataFrame, name: str, sort_by: list[str] | None = None) -> None:
        if sort_by is not None:
            assert list(table.index) == list(range(len(table)))
            table = table.sort_values(sort_by, kind="stable").reset_index(drop=True)

        values, dtypes = _serialize_table(table)
        values_path = SNAPSHOT_DIR / f"{name}.tsv"
        dtypes_path = SNAPSHOT_DIR / f"{name}.dtypes.tsv"

        if os.environ.get(UPDATE_ENV_VAR) == "1":
            SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
            values_path.write_text(values, encoding="utf-8", newline="\n")
            dtypes_path.write_text(dtypes, encoding="utf-8", newline="\n")
            pytest.skip("snapshot written")

        missing = [str(path) for path in (values_path, dtypes_path) if not path.exists()]
        if missing:
            pytest.fail(
                f"Missing snapshot file(s): {', '.join(missing)}. "
                f"Create them with {UPDATE_ENV_VAR}=1 and review the diff."
            )

        with values_path.open("r", encoding="utf-8", newline=None) as file:
            expected_values = file.read()
        with dtypes_path.open("r", encoding="utf-8", newline=None) as file:
            expected_dtypes = file.read()

        failures = []
        if expected_values != values:
            failures.append(_format_diff(values_path.name, expected_values, values))
        if expected_dtypes != dtypes:
            failures.append(_format_diff(dtypes_path.name, expected_dtypes, dtypes))

        if failures:
            hint = (
                f"If this change is intended, update the snapshots with {UPDATE_ENV_VAR}=1 "
                "and review the diff of the snapshot files."
            )
            pytest.fail("\n".join(failures) + "\n" + hint)

    return _assert
