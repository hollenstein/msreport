from __future__ import annotations

import pathlib
import shutil

import pandas as pd
import pytest

import msreport.reader
from msreport.errors import MissingColumnsError, ReaderInputError
from msreport.reader._columns import require_columns

MQ = (msreport.reader.MaxQuantReader, "maxquant")
FP = (msreport.reader.FragPipeReader, "fragpipe")
SN = (msreport.reader.SpectronautReader, "spectronaut_synthetic")
PEPTIDE_REPORT = {"filename": "synthetic_peptide_pivot.tsv"}
ION_REPORT = {"filename": "synthetic_ion_evidence.tsv"}


def _edit_header(path: pathlib.Path, edit) -> None:
    table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    edit(table).to_csv(path, sep="\t", index=False)


@pytest.fixture
def make_reader(tmp_path):
    def _make(reader, pattern: str, edit, **init_kwargs):
        reader_cls, dataset = reader
        location = tmp_path / dataset
        shutil.copytree(pathlib.Path("tests/testdata") / dataset, location)
        if dataset == "fragpipe":
            annotation = "sample\tchannel\tplex\nA_1\t126\tP1\n"
            (location / "experiment_annotation.tsv").write_text(annotation, encoding="utf-8")
        paths = list(location.glob(pattern))
        assert paths
        for path in paths:
            _edit_header(path, edit)
        return reader_cls(str(location), **init_kwargs)

    return _make


class TestRequireColumns:
    def test_alternatives_are_satisfied_by_either_name(self):
        for name in ["A", "B"]:
            require_columns([name, "C"], [("A", "B"), "C"], table="table", source="'file'")

    def test_error_message_and_type(self):
        columns = [f"col{i}" for i in range(6)]
        with pytest.raises(MissingColumnsError) as error:
            require_columns(columns, ["X", "col1", ("A", "B")], table="protein table", source="'f.tsv' in 'folder'")
        message = str(error.value)
        for text in ["protein table from 'f.tsv' in 'folder'.\n", "'X', 'A' (or 'B').", "6 columns", "'col4'."]:
            assert text in message
        assert "'col1'" not in message.splitlines()[1]
        assert "'col5'" not in message
        for error_type in [KeyError, ValueError, ReaderInputError]:
            assert isinstance(error.value, error_type)


@pytest.mark.parametrize(
    "reader, method, kwargs, pattern, column",
    [
        (MQ, "import_proteins", {}, "proteinGroups.txt", "Majority protein IDs"),
        (MQ, "import_proteins", {}, "proteinGroups.txt", "Peptide counts (all)"),
        (MQ, "import_proteins", {}, "proteinGroups.txt", "Reverse"),
        (MQ, "import_proteins", {}, "proteinGroups.txt", "Only identified by site"),
        (MQ, "import_peptides", {}, "peptides.txt", "Leading razor protein"),
        (MQ, "import_peptides", {}, "peptides.txt", "Reverse"),
        (MQ, "import_ion_evidence", {}, "evidence.txt", "Leading razor protein"),
        (MQ, "import_ion_evidence", {}, "evidence.txt", "Reverse"),
        (MQ, "import_ion_evidence", {}, "evidence.txt", "Sequence"),
        (FP, "import_proteins", {}, "combined_protein.tsv", "Protein"),
        (FP, "import_proteins", {}, "combined_protein.tsv", "Indistinguishable Proteins"),
        (FP, "import_peptides", {}, "combined_peptide.tsv", "Mapped Proteins"),
        (FP, "import_ions", {}, "combined_ion.tsv", "Protein"),
        (FP, "import_ions", {}, "combined_ion.tsv", "Modified Sequence"),
        (FP, "import_ion_evidence", {}, "*/ion.tsv", "Charge"),
        (FP, "import_ion_evidence", {}, "*/ion.tsv", "Peptide Sequence"),
        (FP, "import_psm_evidence", {}, "*/psm.tsv", "Mapped Proteins"),
        (FP, "import_psm_evidence", {}, "*/psm.tsv", "Assigned Modifications"),
        (FP, "import_experiment_annotation", {}, "experiment_annotation.tsv", "plex"),
        (SN, "import_design", {}, "*ConditionSetup.tsv", "Run Label"),
        (SN, "import_proteins", {}, "*Report.tsv", "PG.ProteinAccessions"),
        (SN, "import_peptides", PEPTIDE_REPORT, "*peptide_pivot.tsv", "PG.ProteinAccessions"),
        (SN, "import_ion_evidence", ION_REPORT, "*ion_evidence.tsv", "PG.ProteinAccessions"),
        (SN, "import_ion_evidence", ION_REPORT, "*ion_evidence.tsv", "FG.Charge"),
    ],
)
def test_import_with_missing_column_names_file_and_column(make_reader, reader, method, kwargs, pattern, column):
    result_reader = make_reader(reader, pattern, lambda table: table.drop(columns=column))
    with pytest.raises(MissingColumnsError) as error:
        getattr(result_reader, method)(**kwargs)
    source_line, missing_line, *_ = str(error.value).splitlines()
    assert pattern.replace("*/", "<sample>/").lstrip("*") in source_line
    assert result_reader.data_directory in source_line
    assert f"'{column}'" in missing_line


@pytest.mark.parametrize(
    "reader, init_kwargs, method, kwargs, pattern, columns",
    [
        (
            MQ,
            {},
            "import_proteins",
            {"drop_decoy": False, "drop_idbysite": False},
            "proteinGroups.txt",
            ["Reverse", "Only identified by site"],
        ),
        (
            MQ,
            {},
            "import_ion_evidence",
            {"rewrite_modifications": False},
            "evidence.txt",
            ["Sequence", "Modified sequence", "Charge"],
        ),
        (
            FP,
            {"sil": True},
            "import_proteins",
            {"filename": "combined_protein.tsv"},
            "combined_protein.tsv",
            ["Indistinguishable Proteins"],
        ),
        (
            FP,
            {},
            "import_ions",
            {"rename_columns": False},
            "combined_ion.tsv",
            ["Peptide Sequence", "Modified Sequence", "Charge"],
        ),
        (
            FP,
            {},
            "import_ion_evidence",
            {},
            "SampleB_1/ion.tsv",
            ["Mapped Proteins"],
        ),
    ],
    ids=["mq_keep_decoys", "mq_no_rewrite", "fp_sil", "fp_no_rename", "fp_column_missing_in_one_sample"],
)
def test_import_without_unneeded_columns_works(make_reader, reader, init_kwargs, method, kwargs, pattern, columns):
    result_reader = make_reader(reader, pattern, lambda table: table.drop(columns=columns), **init_kwargs)
    assert not getattr(result_reader, method)(**kwargs).empty


@pytest.mark.parametrize(
    "reader, method, pattern, column, new_name",
    [
        (FP, "import_ions", "combined_ion.tsv", "Peptide Sequence", "Peptide"),
        (SN, "import_proteins", "*Report.tsv", "PG.ProteinAccessions", "[1] PG.ProteinAccessions"),
    ],
    ids=["alternative_source_column", "spectronaut_run_prefix"],
)
def test_import_accepts_other_column_name(make_reader, reader, method, pattern, column, new_name):
    result_reader = make_reader(reader, pattern, lambda table: table.rename(columns={column: new_name}))
    assert not getattr(result_reader, method)().empty
