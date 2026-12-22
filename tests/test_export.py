import pandas as pd
import pytest

import msreport.export
from msreport.qtable import Qtable

"""
class TestValidateProteins:
    @pytest.fixture(autouse=True)
    def _init_qtable(self, example_qtable):
        self.qtable = example_qtable

    def test_valid_column_is_added(self):
        self.qtable.data = self.qtable.data.drop(columns="Valid")
        msreport.analyze.validate_proteins(self.qtable, remove_contaminants=False)
        data_columns = self.qtable.data.columns.to_list()
        assert "Valid" in data_columns

    @pytest.mark.parametrize(
        "min_peptides, expected_valid", [(0, 3), (1, 3), (2, 2), (3, 0)]
    )
    def test_validate_with_min_peptides(self, min_peptides, expected_valid):
        msreport.analyze.validate_proteins(
            self.qtable, remove_contaminants=False, min_peptides=min_peptides
        )
        assert expected_valid == self.qtable.data["Valid"].sum()
"""


@pytest.fixture
def amica_qtable():
    return Qtable(
        data=pd.DataFrame(
            {
                "Representative protein": ["P1"],
                "Expression sample-1": [20.0],
                "Expression sample-2": [22.0],
                "P-value sample-1 vs sample-2": [0.05],
            }
        ),
        design=pd.DataFrame(
            {
                "Sample": ["sample-1", "sample-2"],
                "Experiment": ["group-A", "group-A"],
                "Replicate": ["1", "2"],
            }
        ),
        id_column="Representative protein",
    )


def test_generate_html_sequence_map():
    # Note that this only tests for one specific example
    html_string = msreport.export._generate_html_sequence_map(
        sequence="aBBaCCCaaaaa",
        covered_regions=[(1, 2), (4, 6)],
        coverage_color="#FF0000",
        highlights={0: "#FF00FF"},
        column_length=3,
        row_length=6,
    )
    expected = (
        '<FONT COLOR="#606060">'
        '<FONT COLOR="#000000"> 1   </FONT>'
        '<FONT COLOR="#FF00FF"><u>a</u></FONT>'
        '<FONT COLOR="#FF0000">BB</FONT>'
        " a"
        '<FONT COLOR="#FF0000">CC</FONT>'
        "<br>"
        '<FONT COLOR="#000000"> 7   </FONT>'
        '<FONT COLOR="#FF0000">C</FONT>'
        "aa aaa"
        "</FONT>"
    )
    assert html_string == expected


def test_amica_design_from_replaces_dashes(amica_qtable):
    result = msreport.export._amica_design_from(amica_qtable)
    assert list(result["samples"]) == ["sample_1", "sample_2"]
    assert list(result["groups"]) == ["group_A", "group_A"]


def test_amica_table_from_replaces_dashes_in_column_names(amica_qtable):
    result = msreport.export._amica_table_from(amica_qtable)
    assert "ImputedIntensity_sample_1" in result.columns
    assert "ImputedIntensity_sample_2" in result.columns
    assert "P.Value_sample_1__vs__sample_2" in result.columns
    assert not any("-" in col for col in result.columns)


@pytest.mark.parametrize(
    "coverage_mask, expected_boundaries",
    [
        ([0, 1, 0, 1, 1, 0], [(1, 1), (3, 4)]),
        ([1, 0, 0, 0, 1, 1], [(0, 0), (4, 5)]),
        ([0, 0, 0, 0, 1, 1], [(4, 5)]),
        ([0, 0, 0, 0, 0, 0], []),
        ([1, 1, 1, 1, 1, 1], [(0, 5)]),
        ([1], [(0, 0)]),
    ],
)
def test_intensities_in_logspace(coverage_mask, expected_boundaries):
    boundaries = msreport.export._find_covered_region_boundaries(coverage_mask)
    assert boundaries == expected_boundaries


@pytest.mark.parametrize(
    "header_fields, expected_title",
    [
        ({"protein_name": "Actin, cytoplasmic 1"}, "Coverage map: Actin, cytoplasmic 1 (P60709)"),
        ({}, "Coverage map: P60709"),
    ],
)
def test_write_html_coverage_map_without_displayed_name(tmp_path, header_fields, expected_title):
    class Protein:
        header = "sp|P60709|ACTB_HUMAN"
        sequence = "MDDDIAALVV"

        def __init__(self, fields):
            self.header_fields = fields

    protein_db = {"P60709": Protein(header_fields)}
    peptide_table = pd.DataFrame(
        {
            "Representative protein": ["P60709"],
            "Start position": [1],
            "End position": [4],
        }
    )
    output_path = tmp_path / "coverage.html"
    with pytest.warns(FutureWarning):
        msreport.export.write_html_coverage_map(
            str(output_path),
            "P60709",
            peptide_table,
            protein_db,
        )
    html_text = output_path.read_text()
    assert f"<title>{expected_title}</title>" in html_text
