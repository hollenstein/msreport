"""Functionalities for import and access to protein sequence databases from FASTA files.

This module serves as an interface to the `profasta` library, offering a convenient way
to generate a `profasta.db.ProteinDatabase` from one or multiple FASTA files. It
supports custom FASTA header parsing through a configurable header parser.
"""

from __future__ import annotations

import os
from collections.abc import Iterable

from profasta.db import ProteinDatabase
from profasta.parser import AbstractHeaderParser


def import_protein_database(
    fasta_path: str | os.PathLike[str] | Iterable[str | os.PathLike[str]],
    header_parser: str
    | AbstractHeaderParser
    | type[AbstractHeaderParser] = "uniprot_like",
) -> ProteinDatabase:
    """Import a protein database from one or more FASTA files.

    If duplicate protein identifiers occur within a file or across files, the last
    entry is kept.

    Args:
        fasta_path: Path to a FASTA file, or an iterable of paths.
        header_parser: Registered parser name, or a parser class or instance with a
            `parse` method. Use `'uniprot'` to check that headers follow the standard
            UniProt format, or `'default'` for other headers. Defaults to
            `'uniprot_like'`.

    Returns:
        A protein database containing entries from the parsed FASTA files.

    Raises:
        ValueError: If a FASTA header cannot be parsed by `header_parser`, or if a file
            is not UTF-8 encoded, contains text before the first header other than `;`
            comments, or contains text but no FASTA entries.
        KeyError: If `header_parser` is a string that is not registered in the parser
            registry.
    """
    paths = [fasta_path] if isinstance(fasta_path, (str, os.PathLike)) else fasta_path
    return ProteinDatabase.from_fasta(
        *paths, header_parser=header_parser, overwrite=True
    )
