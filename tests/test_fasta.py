from __future__ import annotations

from pathlib import Path

import pytest
from profasta.parser import ParsedHeader

from msreport.fasta import import_protein_database

UNIPROT_NO_OS = ">sp|P12345|PROT_HUMAN Example protein GN=EXA\nACDEFG\n"
UNIPROT_VALID = ">sp|P67890|OTHER_HUMAN Other protein OS=Homo sapiens\nHIKLMN\n"
CUSTOM_FASTA = ">custom_1 some description\nPQRSTV\n"


class CustomHeaderParser:
    def parse(self, header: str) -> ParsedHeader:
        identifier = header.split()[0]
        return ParsedHeader(identifier=identifier, header=header, header_fields={})


class TestImportProteinDatabase:
    @pytest.mark.parametrize("as_str", [False, True])
    def test_single_path_accepts_str_and_path(self, tmp_path: Path, as_str: bool):
        fasta = tmp_path / "one.fasta"
        fasta.write_text(UNIPROT_VALID, encoding="utf-8")

        db = import_protein_database(str(fasta) if as_str else fasta)

        assert list(db) == ["P67890"]

    def test_multiple_paths_combines_entries(self, tmp_path: Path):
        first = tmp_path / "first.fasta"
        second = tmp_path / "second.fasta"
        first.write_text(UNIPROT_VALID, encoding="utf-8")
        duplicate = ">sp|P67890|OTHER_HUMAN Other protein OS=Homo sapiens\nZZZZZZ\n"
        second.write_text(UNIPROT_NO_OS + duplicate, encoding="utf-8")

        db = import_protein_database([str(first), second])

        assert set(db) == {"P67890", "P12345"}
        assert db["P67890"].sequence == "ZZZZZZ"

    def test_default_uniprot_like_accepts_entry_without_os_tag(self, tmp_path: Path):
        fasta = tmp_path / "no_os.fasta"
        fasta.write_text(UNIPROT_NO_OS, encoding="utf-8")

        db = import_protein_database(fasta)

        assert list(db) == ["P12345"]

    def test_strict_uniprot_rejects_entry_without_os_tag(self, tmp_path: Path):
        fasta = tmp_path / "no_os.fasta"
        fasta.write_text(UNIPROT_NO_OS, encoding="utf-8")

        with pytest.raises(ValueError, match="'uniprot'"):
            import_protein_database(fasta, header_parser="uniprot")

    def test_accepts_custom_parser_instance(self, tmp_path: Path):
        fasta = tmp_path / "custom.fasta"
        fasta.write_text(CUSTOM_FASTA, encoding="utf-8")

        db = import_protein_database(fasta, header_parser=CustomHeaderParser())

        assert list(db) == ["custom_1"]
