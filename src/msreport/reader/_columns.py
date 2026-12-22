"""Checks of the columns that the readers need."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from msreport.errors import MissingColumnsError

_N_LISTED_COLUMNS = 5


def require_columns(
    columns: Iterable[str],
    required: Iterable[str | tuple[str, ...]],
    *,
    table: str,
    source: str,
) -> None:
    """Raises an error if a required column is missing.

    Args:
        columns: Column names of the imported table.
        required: Column names that must be present; case sensitive. A tuple contains
            alternative names, of which at least one must be present.
        table: What the import method reads, used in the error message.
        source: Name and location of the file, used in the error message.

    Raises:
        MissingColumnsError: If at least one required column is missing.
    """
    found = list(columns)
    alternatives = [(entry,) if isinstance(entry, str) else entry for entry in required]
    missing = [names for names in alternatives if not set(names).intersection(found)]
    if not missing:
        return

    count = "1 column" if len(found) == 1 else f"{len(found)} columns"
    first_columns = ", ".join(f"'{name}'" for name in found[:_N_LISTED_COLUMNS])
    raise MissingColumnsError(
        f"Cannot import the {table} from {source}.\n"
        f"Missing columns: {', '.join(map(_format_alternatives, missing))}.\n"
        f"The table has {count}, starting with: {first_columns}.\n"
        "Check that the file is the right table and that the matching reader class and "
        "import method are used. If a new software version has renamed these columns, "
        "please report it at https://github.com/hollenstein/msreport/issues."
    )


def _format_alternatives(names: Sequence[str]) -> str:
    text = f"'{names[0]}'"
    if len(names) > 1:
        text += f" (or {' or '.join(f"'{name}'" for name in names[1:])})"
    return text
