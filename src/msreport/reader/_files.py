"""File access of the readers.

This is the only module of the reader package that touches the file system. It knows
nothing about search engines, column names or renaming.

A 'location' is the folder that the user passed to a reader. A 'name' is the name of a
file relative to the location, with "/" as separator for files in subfolders.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
from collections.abc import Iterable, Iterator, Sequence

import pandas as pd

from msreport.errors import ReaderInputError

_MAX_LISTED_NAMES = 10


def list_names(location: str | os.PathLike[str]) -> tuple[list[str], list[str]]:
    """Returns the sorted names of the files and of the folders in the location."""
    with _open_root(location) as root:
        return _list_names(root)


def file_exists(location: str | os.PathLike[str], name: str) -> bool:
    """Returns True if 'name' is a file, and False if it is missing or a folder."""
    with _open_root(location) as root:
        return _file_path(root, name).is_file()


def find_file(
    location: str | os.PathLike[str],
    *,
    filename: str | None = None,
    filetag: str | None = None,
    extensions: Sequence[str] | None = None,
    description: str = "file",
) -> str:
    """Returns the name of the one file selected by its name or by a tag.

    Args:
        location: Folder that contains the file.
        filename: Name of the file. If specified, 'filetag' and 'extensions' are
            ignored.
        filetag: Selects the file whose name contains this tag; not case sensitive.
        extensions: If specified, only files with one of these extensions can be
            selected by the tag; not case sensitive.
        description: What the file contains, used in error messages.

    Raises:
        FileNotFoundError: If the location or a matching file does not exist.
        NotADirectoryError: If the location is not a folder.
        ReaderInputError: If several files match the tag, or if neither 'filename' nor
            'filetag' is specified.
    """
    with _open_root(location) as root:
        if filename is not None:
            if not _file_path(root, filename).is_file():
                raise _file_not_found_error(location, root, filename)
            return filename
        if filetag is None:
            raise ReaderInputError(
                f"No {description} can be selected: there is no default file tag for "
                "this table. Pass 'filename' or 'filetag'."
            )
        files, _ = _list_names(root)

    matches = [name for name in files if filetag.lower() in name.lower()]
    condition = f"no file name contains '{filetag}'"
    if extensions is not None:
        suffixes = tuple(f".{extension.lower()}" for extension in extensions)
        matches = [name for name in matches if name.lower().endswith(suffixes)]
        condition += f" and ends with one of: {', '.join(suffixes)}"

    if not matches:
        raise FileNotFoundError(
            f"No {description} was found in '{location}': {condition}. "
            f"{_describe_files(files)} Pass 'filename' to select a file."
        )
    if len(matches) > 1:
        raise ReaderInputError(
            f"Several files in '{location}' match '{filetag}': "
            f"{format_names(matches)}. Pass 'filename' to select one."
        )
    return matches[0]


def read_table(
    location: str | os.PathLike[str],
    name: str,
    *,
    sep: str | None = None,
    fill_missing_text: bool = True,
    **read_csv_kwargs,
) -> pd.DataFrame:
    """Reads a delimited text file.

    Args:
        location: Folder that contains the file.
        name: Name of the file.
        sep: Delimiter of the file. If None, tabs are used, except for ".csv" files
            (case-insensitive), which are read with a tab if the first line contains a
            tab and with a comma otherwise. Semicolon-separated files and files with a
            decimal comma are not supported.
        fill_missing_text: If True, missing values in text columns are replaced by
            empty strings.
        **read_csv_kwargs: Additional arguments for `pandas.read_csv`.

    Raises:
        FileNotFoundError: If the location or the file does not exist.
        NotADirectoryError: If the location is not a folder.
    """
    with _open_root(location) as root:
        path = _file_path(root, name)
        if not path.is_file():
            raise _file_not_found_error(location, root, name)
        delimiter = _detect_separator(path) if sep is None else sep
        df = pd.read_csv(path, sep=delimiter, low_memory=False, **read_csv_kwargs)

    if fill_missing_text:
        # pyrefly: ignore[no-matching-overload]
        str_cols = df.select_dtypes(include=["object"]).columns
        df.loc[:, str_cols] = df.loc[:, str_cols].fillna("")
    return df


def format_names(names: Sequence[str]) -> str:
    """Returns the quoted names for a message, shortened if there are many."""
    text = ", ".join(f"'{name}'" for name in names[:_MAX_LISTED_NAMES])
    if len(names) > _MAX_LISTED_NAMES:
        text += f", ... ({len(names)} in total)"
    return text


@contextlib.contextmanager
def _open_root(location: str | os.PathLike[str]) -> Iterator[pathlib.Path]:
    """Yields the folder that 'location' names; an empty string is the current folder.

    All functions of this module use it to get from a location to a path. A leading "~"
    is expanded to the home folder, as pandas does.
    """
    root = pathlib.Path(os.path.expanduser(location))
    if not root.exists():
        raise FileNotFoundError(f"The folder '{location}' does not exist.")
    if not root.is_dir():
        raise NotADirectoryError(f"'{location}' is not a folder.")
    yield root


def _file_path(root: pathlib.Path, name: str) -> pathlib.Path:
    """Returns the path of a file; "~" is expanded if the root is the current folder."""
    return pathlib.Path(os.path.expanduser(root / name))


def _detect_separator(path: pathlib.Path) -> str:
    if not path.name.lower().endswith(".csv"):
        return "\t"
    with path.open("rb") as file:
        first_line = file.readline()
    if not first_line or b"\t" in first_line:
        return "\t"
    return ","


def _list_names(root: pathlib.Path) -> tuple[list[str], list[str]]:
    files, folders = [], []
    for path in root.iterdir():
        (folders if path.is_dir() else files).append(path.name)
    return _sort_names(files), _sort_names(folders)


def _sort_names(names: Iterable[str]) -> list[str]:
    """Sorts names alphabetically, ignoring case, in the same order on every system."""
    return sorted(names, key=lambda name: (name.upper(), name))


def _file_not_found_error(
    location: str | os.PathLike[str], root: pathlib.Path, name: str
) -> FileNotFoundError:
    files, _ = _list_names(root)
    return FileNotFoundError(
        f"File '{name}' was not found in '{location}'. {_describe_files(files)}"
    )


def _describe_files(files: Sequence[str]) -> str:
    if not files:
        return "There are no files in this folder."
    return f"Files in this folder: {format_names(files)}."
