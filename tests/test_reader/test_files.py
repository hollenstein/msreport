from __future__ import annotations

import pathlib
import zipfile

import pandas as pd
import pytest

import msreport.reader
from msreport.errors import ReaderInputError
from msreport.reader import _files

EXTENSIONS = ["xls", "tsv", "csv"]


def _zip_folder(source_dir: pathlib.Path, zip_path: pathlib.Path, prefix: str = "") -> pathlib.Path:
    with zipfile.ZipFile(zip_path, "w") as archive:
        for file_path in sorted(source_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(source_dir).as_posix()
                arcname = f"{prefix}/{rel}" if prefix else rel
                archive.write(file_path, arcname)
    return zip_path


@pytest.fixture
def make_files(tmp_path):
    def _make(*names: str):
        for name in names:
            (tmp_path / name).write_text("A\tB\n1\tx\n2\t\n", encoding="utf-8")
        return tmp_path

    return _make


def test_list_names_separates_files_and_folders_and_ignores_case_when_sorting(make_files):
    location = make_files("b.tsv", "C.tsv", "a.tsv")
    for folder in ["b_1", "A_2", "a_1"]:
        (location / folder).mkdir()
    assert _files.list_names(location) == (["a.tsv", "b.tsv", "C.tsv"], ["a_1", "A_2", "b_1"])


@pytest.mark.parametrize("name, expected", [("a.tsv", True), ("sub/b.tsv", True), ("sub", False), ("c.tsv", False)])
def test_file_exists_is_only_true_for_files(make_files, name, expected):
    location = make_files("a.tsv")
    (location / "sub").mkdir()
    make_files("sub/b.tsv")
    assert _files.file_exists(location, name) is expected


@pytest.mark.parametrize(
    "function",
    [
        _files.list_names,
        lambda location: _files.file_exists(location, "a.tsv"),
        lambda location: _files.find_file(location, filename="a.tsv"),
        lambda location: _files.read_table(location, "a.tsv"),
    ],
    ids=["list_names", "file_exists", "find_file", "read_table"],
)
def test_invalid_location_raises_error_that_names_it(make_files, function):
    location = make_files("a.tsv")
    with pytest.raises(FileNotFoundError, match="missing_folder"):
        function(location / "missing_folder")
    with pytest.raises(NotADirectoryError, match="a.tsv"):
        function(location / "a.tsv")


class TestFindFile:
    def test_tag_and_extension_are_not_case_sensitive(self, make_files):
        location = make_files("My_REPORT.TSV", "report.txt", "other.tsv")
        (location / "report_folder.tsv").mkdir()
        assert _files.find_file(location, filetag="Report", extensions=EXTENSIONS) == "My_REPORT.TSV"

    def test_filename_takes_precedence_over_tag_and_extensions(self, make_files):
        location = make_files("report.tsv", "table.txt")
        name = _files.find_file(location, filename="table.txt", filetag="report", extensions=EXTENSIONS)
        assert name == "table.txt"

    def test_missing_filename_raises_error(self, make_files):
        with pytest.raises(FileNotFoundError, match=r"'missing\.tsv'"):
            _files.find_file(make_files("report.tsv"), filename="missing.tsv", filetag="report")

    def test_no_match_names_folder_tag_and_files(self, make_files):
        location = make_files("other.tsv")
        with pytest.raises(FileNotFoundError) as error:
            _files.find_file(location, filetag="report", extensions=EXTENSIONS)
        for text in [str(location), "'report'", ".xls, .tsv, .csv", "'other.tsv'"]:
            assert text in str(error.value)

    def test_several_matches_lists_them(self, make_files):
        location = make_files("report_b.tsv", "report_a.tsv", "other.tsv")
        with pytest.raises(ReaderInputError, match=r"'report_a\.tsv', 'report_b\.tsv'\. "):
            _files.find_file(location, filetag="report", extensions=EXTENSIONS)


class TestReadTable:
    @pytest.mark.parametrize("fill, n_missing", [(True, 0), (False, 1)])
    def test_fill_missing_text(self, make_files, fill, n_missing):
        table = _files.read_table(str(make_files("a.tsv")), "a.tsv", fill_missing_text=fill)
        assert table["A"].tolist() == [1, 2]
        assert table["B"].isna().sum() == n_missing

    def test_missing_file_lists_at_most_ten_files(self, make_files):
        location = make_files(*[f"file_{i:02}.tsv" for i in range(12)])
        with pytest.raises(FileNotFoundError, match=r"'file_09\.tsv', \.\.\. \(12 in total\)"):
            _files.read_table(location, "a.tsv")

    def test_folder_with_the_name_is_not_a_file(self, tmp_path):
        (tmp_path / "a.tsv").mkdir()
        with pytest.raises(FileNotFoundError, match="no files in this folder"):
            _files.read_table(tmp_path, "a.tsv")

    @pytest.mark.parametrize(
        "name, content, sep",
        [
            ("a.tsv", "A\tB\n1\tx\n", None),
            ("a.csv", "A,B\n1,x\n", None),
            ("a.CSV", "A\tB\n1\tx\n", None),
            ("a.txt", "A;B\n1;x\n", ";"),
        ],
        ids=["tsv", "comma_csv", "tab_csv", "explicit_sep"],
    )
    def test_detects_separator(self, tmp_path, name, content, sep):
        (tmp_path / name).write_text(content, encoding="utf-8")
        table = _files.read_table(tmp_path, name, sep=sep)
        assert table.columns.tolist() == ["A", "B"]
        assert table.iloc[0].tolist() == [1, "x"]

    @pytest.mark.parametrize("location, name", [("~", "a.tsv"), ("", "~/a.tsv")])
    def test_home_folder_is_expanded(self, make_files, monkeypatch, location, name):
        home = make_files("a.tsv")
        monkeypatch.setenv("HOME", str(home))
        monkeypatch.setenv("USERPROFILE", str(home))
        assert len(_files.read_table(location, name)) == 2


class TestZipLocation:
    @pytest.mark.parametrize("prefix", ["", "results", "project/results"])
    def test_all_reader_imports_match_folder_in_zip(self, tmp_path, prefix):
        datasets = [
            (
                msreport.reader.MaxQuantReader,
                pathlib.Path("./tests/testdata/maxquant"),
                {"contaminant_tag": "CON__"},
                [
                    ("import_proteins", {}),
                    ("import_proteins", {"prefix_column_tags": False, "drop_protein_info": True}),
                    ("import_proteins", {"rename_columns": False}),
                    ("import_peptides", {}),
                    ("import_ion_evidence", {}),
                ],
            ),
            (
                msreport.reader.FragPipeReader,
                pathlib.Path("./tests/testdata/fragpipe"),
                {"contaminant_tag": "contam_"},
                [
                    ("import_design", {}),
                    ("import_proteins", {}),
                    ("import_proteins", {"prefix_column_tags": False, "drop_protein_info": True}),
                    ("import_proteins", {"rename_columns": False}),
                    ("import_peptides", {}),
                    ("import_ions", {}),
                    ("import_ions", {"prefix_column_tags": False}),
                    ("import_ion_evidence", {}),
                    ("import_psm_evidence", {}),
                    ("import_proteins", {"filename": "SampleA_1/protein.tsv"}),
                ],
            ),
            (
                msreport.reader.SpectronautReader,
                pathlib.Path("./tests/testdata/spectronaut_synthetic"),
                {},
                [
                    ("import_design", {}),
                    ("import_proteins", {}),
                    ("import_proteins", {"drop_protein_info": False, "prefix_column_tags": False}),
                    ("import_peptides", {"filetag": "peptide"}),
                    ("import_ion_evidence", {"filetag": "ion_evidence"}),
                ],
            ),
        ]
        for reader_cls, folder, init_kwargs, calls in datasets:
            zip_path = _zip_folder(folder, tmp_path / f"{folder.name}.zip", prefix=prefix)
            zip_location = f"{zip_path}/{prefix}" if prefix else zip_path
            folder_reader = reader_cls(str(folder), **init_kwargs)
            zip_reader = reader_cls(zip_location, **init_kwargs)
            for method_name, kwargs in calls:
                expected = getattr(folder_reader, method_name)(**kwargs)
                actual = getattr(zip_reader, method_name)(**kwargs)
                pd.testing.assert_frame_equal(actual, expected)

    def test_two_result_folders_in_one_zip(self, tmp_path):
        zip_path = tmp_path / "bundle.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("run1/a.tsv", "A\tB\n1\tx\n")
            archive.writestr("run2/a.tsv", "A\tB\n2\ty\n")
        assert _files.read_table(f"{zip_path}/run1", "a.tsv").iloc[0].tolist() == [1, "x"]
        assert _files.read_table(f"{zip_path}/run2", "a.tsv").iloc[0].tolist() == [2, "y"]

    def test_zip_without_explicit_folder_entries_and_pathlib_input(self, tmp_path):
        zip_path = tmp_path / "implicit.ZIP"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("sub/a.tsv", "A\tB\n1\tx\n")
            archive.writestr("sub/data.csv", "A,B\n2,y\n")
        assert _files.list_names(zip_path) == ([], ["sub"])
        assert _files.list_names(zip_path / "sub") == (["a.tsv", "data.csv"], [])
        assert _files.read_table(zip_path / "sub", "data.csv").iloc[0].tolist() == [2, "y"]

    def test_zip_is_closed_and_can_be_deleted_after_import(self, tmp_path):
        zip_path = _zip_folder(pathlib.Path("./tests/testdata/fragpipe"), tmp_path / "fp.zip")
        reader = msreport.reader.FragPipeReader(str(zip_path))
        table = reader.import_proteins()
        assert not table.empty
        zip_path.unlink()
        assert not zip_path.exists()

    def test_real_folder_named_dot_zip(self, tmp_path):
        folder = tmp_path / "old.zip"
        folder.mkdir()
        (folder / "a.tsv").write_text("A\tB\n1\tx\n", encoding="utf-8")
        assert _files.read_table(folder, "a.tsv").iloc[0].tolist() == [1, "x"]

    def test_missing_folder_inside_zip_names_zip_missing_and_available_folders(self, tmp_path):
        zip_path = tmp_path / "data.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("project/fragpipe/a.tsv", "A\n1\n")
            archive.writestr("project/maxquant/a.tsv", "A\n1\n")
        with pytest.raises(FileNotFoundError) as error:
            _files.list_names(f"{zip_path}/project/spectronaut")
        message = str(error.value)
        for text in [str(zip_path), "project/spectronaut", "'fragpipe'", "'maxquant'"]:
            assert text in message

    def test_file_inside_zip_raises_not_a_directory_error(self, tmp_path):
        zip_path = tmp_path / "data.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("a.tsv", "A\n1\n")
        with pytest.raises(NotADirectoryError, match="a.tsv"):
            _files.list_names(f"{zip_path}/a.tsv")

    @pytest.mark.parametrize("call", ["read_table", "find_file"])
    def test_missing_file_inside_zip_suggests_subfolder_syntax(self, tmp_path, call):
        zip_path = tmp_path / "data.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("fragpipe/combined_protein.tsv", "A\n1\n")
        with pytest.raises(FileNotFoundError) as error:
            if call == "read_table":
                _files.read_table(zip_path, "combined_protein.tsv")
            else:
                _files.find_file(zip_path, filetag="report")
        message = str(error.value)
        assert "'fragpipe'" in message
        assert f"{zip_path}/fragpipe" in message

    def test_invalid_zip_raises_reader_input_error(self, tmp_path):
        bad_zip = tmp_path / "broken.zip"
        bad_zip.write_text("not a zip archive", encoding="utf-8")
        with pytest.raises(ReaderInputError, match="not a valid zip file"):
            _files.list_names(bad_zip)

    def test_corrupt_zip_member_raises_reader_input_error(self, tmp_path):
        zip_path = tmp_path / "corrupt.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("a.tsv", "A\tB\n1\tx\n")
        raw = bytearray(zip_path.read_bytes())
        # Flip a byte in the stored file payload (after the 30-byte header and filename).
        payload_offset = 30 + len("a.tsv")
        raw[payload_offset] ^= 0xFF
        zip_path.write_bytes(raw)
        with pytest.raises(ReaderInputError, match=r"Could not read 'a\.tsv'"):
            _files.read_table(zip_path, "a.tsv")

    def test_evidence_import_in_zip_root_suggests_subfolder_syntax(self, tmp_path):
        zip_path = tmp_path / "fragpipe.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("fragpipe/SampleA_1/ion.tsv", "A\n1\n")
        reader = msreport.reader.FragPipeReader(str(zip_path))
        with pytest.raises(ReaderInputError) as error:
            reader.import_ion_evidence()
        message = str(error.value)
        assert "'fragpipe'" in message
        assert f"{zip_path}/fragpipe" in message


class TestReaderLocationCheck:
    @pytest.mark.parametrize(
        "reader_cls",
        [
            msreport.reader.MaxQuantReader,
            msreport.reader.FragPipeReader,
            msreport.reader.SpectronautReader,
        ],
    )
    @pytest.mark.parametrize(
        "name, error_type",
        [
            ("missing", FileNotFoundError),
            ("data.zip/missing", FileNotFoundError),
            ("a.tsv", NotADirectoryError),
            ("broken.zip", ReaderInputError),
        ],
    )
    def test_invalid_location_fails_at_reader_creation(self, tmp_path, reader_cls, name, error_type):
        (tmp_path / "a.tsv").write_text("A\n1\n", encoding="utf-8")
        (tmp_path / "broken.zip").write_text("not a zip", encoding="utf-8")
        with zipfile.ZipFile(tmp_path / "data.zip", "w") as archive:
            archive.writestr("sub/a.tsv", "A\n1\n")

        with pytest.raises(error_type):
            reader_cls(f"{tmp_path}/{name}")

    @pytest.mark.parametrize(
        "reader_cls",
        [
            msreport.reader.MaxQuantReader,
            msreport.reader.FragPipeReader,
            msreport.reader.SpectronautReader,
        ],
    )
    def test_empty_string_location_is_allowed_at_creation(self, reader_cls):
        reader = reader_cls("")
        assert reader.data_directory == ""
