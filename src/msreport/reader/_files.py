"""File access of the readers.

This is the only module of the reader package that touches the file system. It knows
nothing about search engines, column names or renaming.

A 'location' is the folder that the user passed to a reader. A 'name' is the name of a
file relative to the location, with "/" as separator for files in subfolders.

A location can also be a zip file (`'my.zip'`) or a folder inside a zip file at any
depth (`'my.zip/project/fragpipe'`). Archives are read without extracting them and are
opened and closed on every call, so the file is not locked between calls. With a zip
location, file names are always relative to it (absolute paths and `'..'` are not
supported). Nested zip files, password-protected archives, unsupported compression
methods (such as Deflate64) and other archive formats are not supported.
"""

from __future__ import annotations

import contextlib
import os
import pathlib
import zipfile
from collections.abc import Iterable, Iterator, Sequence

import pandas as pd

from msreport.errors import ReaderInputError

type _Path = pathlib.Path | zipfile.Path

_MAX_LISTED_NAMES = 10


def check_location(location: str | os.PathLike[str]) -> None:
    """Checks that 'location' is an existing folder, zip file, or folder in a zip.

    Raises:
        FileNotFoundError: If the location or a folder inside a zip does not exist.
        NotADirectoryError: If the location is not a folder.
        ReaderInputError: If the zip file is invalid.
    """
    with _open_root(location):
        pass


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
        location: Folder, zip file, or folder inside a zip file that contains the file.
        filename: Name of the file. If specified, 'filetag' and 'extensions' are
            ignored.
        filetag: Selects the file whose name contains this tag; not case sensitive.
        extensions: If specified, only files with one of these extensions can be
            selected by the tag; not case sensitive.
        description: What the file contains, used in error messages.

    Raises:
        FileNotFoundError: If the location or a matching file does not exist.
        NotADirectoryError: If the location is not a folder.
        ReaderInputError: If several files match the tag, if neither 'filename' nor
            'filetag' is specified, or if the zip file is invalid.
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
        files, folders = _list_names(root)
        in_zip = isinstance(root, zipfile.Path)

    matches = [name for name in files if filetag.lower() in name.lower()]
    condition = f"no file name contains '{filetag}'"
    if extensions is not None:
        suffixes = tuple(f".{extension.lower()}" for extension in extensions)
        matches = [name for name in matches if name.lower().endswith(suffixes)]
        condition += f" and ends with one of: {', '.join(suffixes)}"

    if not matches:
        raise FileNotFoundError(
            f"No {description} was found in '{location}': {condition}. "
            f"{_describe_files(files, folders, location, in_zip=in_zip)} "
            "Pass 'filename' to select a file."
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
        location: Folder, zip file, or folder inside a zip file that contains the file.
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
        ReaderInputError: If the zip file is invalid.
    """
    with _open_root(location) as root:
        path = _file_path(root, name)
        if not path.is_file():
            raise _file_not_found_error(location, root, name)
        if isinstance(path, zipfile.Path):
            df = _read_zip_table(location, path, name, sep, read_csv_kwargs)
        else:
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


def zip_folder_hint(location: str | os.PathLike[str], folders: Sequence[str]) -> str:
    """Returns a hint on selecting a subfolder if 'location' is inside a zip file."""
    if not folders:
        return ""
    with _open_root(location) as root:
        if not isinstance(root, zipfile.Path):
            return ""
    return _format_zip_folder_hint(location, folders)


@contextlib.contextmanager
def _open_root(location: str | os.PathLike[str]) -> Iterator[_Path]:
    """Yields the folder or zip directory that 'location' names.

    An empty string is the current folder. A leading "~" is expanded to the home
    folder, as pandas does. If 'location' is not an existing folder, the path is
    walked upwards to the first existing entry; if that is a '.zip' file (any case),
    it is opened and the remaining parts select a folder inside it.
    """
    expanded = pathlib.Path(os.path.expanduser(location))
    if expanded.is_dir():
        yield expanded
        return

    parts: list[str] = []
    current = expanded
    while not current.exists():
        parent = current.parent
        if parent == current:
            raise FileNotFoundError(f"The folder '{location}' does not exist.")
        parts.append(current.name)
        current = parent
    inner_parts = list(reversed(parts))

    if not current.is_file() or not current.name.lower().endswith(".zip"):
        if not inner_parts:
            raise NotADirectoryError(f"'{location}' is not a folder.")
        raise FileNotFoundError(f"The folder '{location}' does not exist.")

    try:
        archive = zipfile.ZipFile(current)
    except zipfile.BadZipFile as error:
        raise ReaderInputError(f"'{current}' is not a valid zip file.") from error

    with archive:
        deepest = zipfile.Path(archive)
        for depth, part in enumerate(inner_parts):
            candidate = deepest.joinpath(part)
            if candidate.is_dir():
                deepest = candidate
            elif candidate.is_file() and depth == len(inner_parts) - 1:
                raise NotADirectoryError(f"'{location}' is not a folder.")
            else:
                missing = "/".join(inner_parts)
                raise FileNotFoundError(
                    f"The folder '{missing}' was not found in '{current}'. "
                    f"{_describe_zip_folders(deepest, depth, inner_parts)}"
                )
        yield deepest


def _file_path(root: _Path, name: str) -> _Path:
    """Returns the path of a file; "~" is expanded if the root is on disk."""
    if isinstance(root, zipfile.Path):
        parts = [
            part for part in name.replace("\\", "/").split("/") if part and part != "."
        ]
        if not parts:
            return root
        return root.joinpath(*parts)
    return pathlib.Path(os.path.expanduser(root / name))


def _read_zip_table(
    location: str | os.PathLike[str],
    path: zipfile.Path,
    name: str,
    sep: str | None,
    read_csv_kwargs: dict,
) -> pd.DataFrame:
    try:
        delimiter = _detect_separator(path) if sep is None else sep
        with path.open("rb") as file:
            return pd.read_csv(file, sep=delimiter, low_memory=False, **read_csv_kwargs)
    except (zipfile.BadZipFile, NotImplementedError, RuntimeError) as error:
        raise ReaderInputError(
            f"Could not read '{name}' from zip file '{location}': {error}. "
            "Extract the zip archive or create it again with standard zip "
            "compression."
        ) from error


def _detect_separator(path: _Path) -> str:
    if not path.name.lower().endswith(".csv"):
        return "\t"
    with path.open("rb") as file:
        first_line = file.readline()
    if not first_line or b"\t" in first_line:
        return "\t"
    return ","


def _list_names(root: _Path) -> tuple[list[str], list[str]]:
    files, folders = [], []
    for path in root.iterdir():
        (folders if path.is_dir() else files).append(path.name)
    return _sort_names(files), _sort_names(folders)


def _sort_names(names: Iterable[str]) -> list[str]:
    """Sorts names alphabetically, ignoring case, in the same order on every system."""
    return sorted(names, key=lambda name: (name.upper(), name))


def _file_not_found_error(
    location: str | os.PathLike[str], root: _Path, name: str
) -> FileNotFoundError:
    files, folders = _list_names(root)
    in_zip = isinstance(root, zipfile.Path)
    return FileNotFoundError(
        f"File '{name}' was not found in '{location}'. "
        f"{_describe_files(files, folders, location, in_zip=in_zip)}"
    )


def _describe_files(
    files: Sequence[str],
    folders: Sequence[str],
    location: str | os.PathLike[str],
    in_zip: bool,
) -> str:
    if not files:
        text = "There are no files in this folder."
    else:
        text = f"Files in this folder: {format_names(files)}."
    if in_zip and folders:
        text += _format_zip_folder_hint(location, folders)
    return text


def _format_zip_folder_hint(
    location: str | os.PathLike[str], folders: Sequence[str]
) -> str:
    example = f"{str(location).rstrip('/\\')}/{folders[0]}"
    return (
        f" Folders in this location: {format_names(folders)}. "
        f"To read from a folder inside the zip file, pass a path such as "
        f"'{example}'."
    )


def _describe_zip_folders(
    deepest: zipfile.Path, depth: int, inner_parts: Sequence[str]
) -> str:
    _, folders = _list_names(deepest)
    level = (
        f"folder '{'/'.join(inner_parts[:depth])}'"
        if depth > 0
        else "top level of the zip file"
    )
    if not folders:
        return f"There are no folders in the {level}."
    return f"Folders in the {level}: {format_names(folders)}."
