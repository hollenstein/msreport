from __future__ import annotations

import pytest

from msreport.errors import ReaderInputError
from msreport.reader import _files

EXTENSIONS = ["xls", "tsv", "csv"]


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
