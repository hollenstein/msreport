import numpy as np
import pandas as pd
import pytest

import msreport.reader
import msreport.reader._reader


def test_extract_sample_names():
    reader = msreport.reader.ResultReader()
    reader._add_data_directory("./tests/testdata/common")
    table = reader._read_file("table.txt")
    sample_names = msreport.reader.extract_sample_names(table, "A_tag")
    assert set(sample_names) == set(["Column 1", "Column 2", "Column 3"])


@pytest.mark.parametrize(
    "tag, prefixed, columns, rearranged_columns",
    [
        (
            "Tag1",
            True,
            ["Tag1 Text1", "Text2 Tag1", "Tag1"],
            ["Tag1 Text1", "Tag1 Text2", "Tag1"],
        ),
        (
            "Tag1",
            False,
            ["Tag1 Text1", "Tag2 Text2", "Tag1"],
            ["Text1 Tag1", "Tag2 Text2", "Tag1"],
        ),
    ],
)
def test_rearrange_column_tag(tag, prefixed, columns, rearranged_columns):
    df = msreport.reader._reader._rearrange_column_tag(pd.DataFrame(columns=columns), tag, prefixed)
    assert df.columns.tolist() == rearranged_columns


def test_find_remaining_substrings():
    strings_list = [
        ["Test Sub1", "Test Sub2", "Test Sub3", "Test", "Test Sub3"],
        ["Sub1 Test", "Sub2 Test", "Sub3 Test", "Test"],
    ]
    split_with = "Test"
    for strings in strings_list:
        substrings = msreport.reader._reader._find_remaining_substrings(strings, split_with)
        assert len(substrings) == 3
        assert substrings == ["Sub1", "Sub2", "Sub3"]


def test_process_protein_entries():
    contaminant_tag = "CON__"
    leading_protein_entries = [
        ["A"],
        ["B", "C"],
        ["CON__x|D|x", "E"],
        ["x|F|x", "x|CON__G|x"],
    ]
    expected = {
        "Representative protein": ["A", "B", "D", "F"],
        "Protein reported by software": ["A", "B", "D", "F"],
        "Potential contaminant": [False, False, True, False],
        "Leading proteins": ["A", "B;C", "D;E", "F;CON__G"],
        "Leading potential contaminants": [
            "False",
            "False;False",
            "True;False",
            "False;True",
        ],
    }

    table = msreport.reader._reader._process_protein_entries(leading_protein_entries, contaminant_tag)
    for column, expected_values in expected.items():
        assert table[column].tolist() == expected_values


class TestFindProblematicSampleNames:
    def test_detects_reserved_and_tag_collisions_for_fragpipe(self):
        tags = msreport.reader.FragPipeReader("")._sample_name_tags()
        names = [
            "SampleA_1",
            "Total",
            "HeLa_Total",
            "HeLa_Total_1",
            "Intensity_low",
            "Unique",
            "WT_MaxLFQ",
            "ctrl_1",
            "intensity_low",
            np.nan,
            "Total",
        ]
        assert msreport.reader._reader._find_problematic_sample_names(names, tags) == [
            "Total",
            "HeLa_Total",
            "Intensity_low",
            "Unique",
            "WT_MaxLFQ",
        ]

    def test_ignores_non_colliding_spectronaut_tag_prefixes(self):
        tags = msreport.reader.SpectronautReader("")._sample_name_tags()
        names = ["Ion", "iBAQ", "Quantified", "Intensity_low"]
        assert msreport.reader._reader._find_problematic_sample_names(names, tags) == ["Intensity_low"]
