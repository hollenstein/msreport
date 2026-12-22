import warnings
from pathlib import Path

import pandas as pd
import pytest

import msreport.reader

SYNTHETIC_ION_EVIDENCE = Path("./tests/testdata/spectronaut_synthetic/synthetic_ion_evidence.tsv")


class TestSpectronautReader:
    def test_filetags_is_copied_from_class_default(self):
        reader = msreport.reader.SpectronautReader("./tests/testdata/spectronaut_synthetic")
        reader.filetags["proteins"] = "custom_tag"
        new_reader = msreport.reader.SpectronautReader("./tests/testdata/spectronaut_synthetic")
        assert msreport.reader.SpectronautReader.default_filetags["proteins"] != "custom_tag"
        assert new_reader.filetags["proteins"] != "custom_tag"

    def test_import_ion_evidence_with_empty_localization_column(self, tmp_path):
        template = pd.read_csv(SYNTHETIC_ION_EVIDENCE, sep="\t", dtype=str, keep_default_na=False)
        template["EG.PTMLocalizationProbabilities"] = ""
        report_path = tmp_path / "empty_ptm.tsv"
        template.to_csv(report_path, sep="\t", index=False)

        reader = msreport.reader.SpectronautReader(str(tmp_path))
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            table = reader.import_ion_evidence(filename=report_path.name)
        assert (table["Modification localization string"] == "").all()

    def test_import_ion_evidence_without_localization_column_warns(self, tmp_path):
        template = pd.read_csv(SYNTHETIC_ION_EVIDENCE, sep="\t", dtype=str, keep_default_na=False)
        template = template.drop(columns=["EG.PTMLocalizationProbabilities"])
        report_path = tmp_path / "no_ptm_col.tsv"
        template.to_csv(report_path, sep="\t", index=False)

        reader = msreport.reader.SpectronautReader(str(tmp_path))
        with pytest.warns(UserWarning, match=r"EG\.PTMLocalizationProbabilities"):
            table = reader.import_ion_evidence(filename=report_path.name)
        assert (table["Modification localization string"] == "").all()


class TestExtractSpectronautLocalizationProbabilities:
    def test_extract_single_modification_with_merged_amino_acid_entries(self):
        localization = msreport.reader.extract_spectronaut_localization_probabilities(
            "_FIMS[Phospho (STY): 33.0%]PT[Phospho (STY): 67.0%]LK_"
        )
        expected = {"Phospho (STY)": {4: 0.33, 6: 0.67}}
        assert localization == expected

    def test_extract_multiple_modifications(self):
        localization = msreport.reader.extract_spectronaut_localization_probabilities(
            "_FIM[Oxidation (M): 100.0%]S[Phospho (STY): 100.0%]PTLK_"
        )
        expected = {"Oxidation (M)": {3: 1.0}, "Phospho (STY)": {4: 1.0}}
        assert localization == expected

    def test_empty_localization_string_returns_empty_dict(self):
        localization = msreport.reader.extract_spectronaut_localization_probabilities("")
        expected = {}
        assert localization == expected
