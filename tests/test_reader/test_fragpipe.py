import os
import shutil
import warnings

import numpy as np
import pandas as pd
import pytest

import msreport.reader
import msreport.reader._reader


@pytest.fixture(autouse=True)
def test_reader():
    reader = msreport.reader.FragPipeReader(
        "./tests/testdata/fragpipe",
        contaminant_tag="contam_",
    )
    return reader


class TestFragPipeReader:
    def test_testdata_setup(self, test_reader):
        assert os.path.isdir(test_reader.data_directory)

    def test_filenames_is_copied_from_class_default(self, test_reader):
        test_reader.filenames["proteins"] = "custom.tsv"
        new_reader = msreport.reader.FragPipeReader("./tests/testdata/fragpipe")
        assert msreport.reader.FragPipeReader.default_filenames["proteins"] != "custom.tsv"
        assert new_reader.filenames["proteins"] != "custom.tsv"

    def test_init_with_sil_and_isobar_raises_value_error(self):
        with pytest.raises(ValueError):
            msreport.reader.FragPipeReader("", sil=True, isobar=True)

    def test_collect_leading_protein_entries(self, test_reader):
        table = pd.DataFrame(
            {
                "Protein": ["x|B|b", "x|D|d", "x|E|e", "x|G|g"],
                "Indistinguishable Proteins": ["x|A|a", "", "", "x|H|h, x|I|i"],
            }
        )
        expected = [
            ["x|B|b", "x|A|a"],
            ["x|D|d"],
            ["x|E|e"],
            ["x|G|g", "x|H|h", "x|I|i"],
        ]
        leading_proteins = test_reader._collect_leading_protein_entries(table)
        assert leading_proteins == expected

    def test_collect_leading_protein_entries_in_sil_mode(self):
        reader = msreport.reader.FragPipeReader("", sil=True)
        table = pd.DataFrame({"Protein": ["x|B|b", "x|D|d", "x|E|e", "x|G|g"]})
        expected = [["x|B|b"], ["x|D|d"], ["x|E|e"], ["x|G|g"]]
        leading_proteins = reader._collect_leading_protein_entries(table)
        assert leading_proteins == expected

    def test_add_protein_entries(self, test_reader):
        table = pd.DataFrame(
            {
                "Protein": ["x|B|b", "x|D|d", "x|E|e", "x|G|g"],
                "Indistinguishable Proteins": ["x|A|a", "", "", "x|H|h, x|I|i"],
            }
        )
        leading_proteins = ["B;A", "D", "E", "G;H;I"]
        representative_protein = ["B", "D", "E", "G"]
        protein_reported_by_software = representative_protein

        table = test_reader._add_protein_entries(table)
        assert table["Leading proteins"].tolist() == leading_proteins
        assert table["Representative protein"].tolist() == representative_protein
        assert table["Protein reported by software"].tolist() == protein_reported_by_software

    def test_collect_mapped_proteins(self):
        reader = msreport.reader.FragPipeReader("")
        table = pd.DataFrame(
            {
                "Representative protein": ["B", "D", "E", "G"],
                "Mapped Proteins": ["A", "", "", "H;I"],
            }
        )
        expected_mapped_proteins = ["B;A", "D", "E", "G;H;I"]
        mapped_proteins = reader._collect_mapped_proteins(table)
        assert mapped_proteins == expected_mapped_proteins


class TestImportManifest:
    def test_manifest_file_processed_correctly(self, test_reader):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            table = test_reader.import_manifest()
        expected_manifest_table = pd.DataFrame(
            {
                "Sample": ["SampleA_1", "SampleB_1"],
                "Experiment": ["SampleA", "SampleB"],
                "Replicate": ["1", "1"],
                "Rawfile": [
                    "20220926_E2_RSLC2_FAIMS_PepSep_Q4L_iso_0c4_cgf_4c4_01_CV70.raw",
                    "20220928_E2_RSLC2_FAIMS_PepSep_Q4L_iso_0c4_cgf_4c4_01_CV70.raw",
                ],
            }
        )
        pd.testing.assert_frame_equal(table, expected_manifest_table)

    def test_import_manifest_with_literal_nan_values(self, tmp_path):
        manifest_content = "\t".join(["C:\\rawfile.raw", "nan", "1", "DDA"])
        expected_manifest_table = pd.DataFrame(
            {
                "Sample": ["nan_1"],
                "Experiment": ["nan"],
                "Replicate": ["1"],
                "Rawfile": ["rawfile.raw"],
            }
        )
        manifest = self._write_temp_manifest_and_import_with_fragpipereader(tmp_path, manifest_content)  # fmt: skip
        pd.testing.assert_frame_equal(manifest, expected_manifest_table)

    def test_import_manifest_with_no_experiment_values(self, tmp_path):
        manifest_content = "\t".join(["C:\\rawfile.raw", "", "1", "DDA"])
        expected_manifest_table = pd.DataFrame(
            {
                "Sample": ["exp_1"],
                "Experiment": ["exp"],
                "Replicate": ["1"],
                "Rawfile": ["rawfile.raw"],
            }
        )
        manifest = self._write_temp_manifest_and_import_with_fragpipereader(tmp_path, manifest_content)  # fmt: skip
        pd.testing.assert_frame_equal(manifest, expected_manifest_table)

    def test_import_manifest_with_no_replicate_values(self, tmp_path):
        manifest_content = "\t".join(["C:\\rawfile.raw", "Sample", "", "DDA"])
        expected_manifest_table = pd.DataFrame(
            {
                "Sample": ["Sample"],
                "Experiment": ["Sample"],
                "Replicate": [""],
                "Rawfile": ["rawfile.raw"],
            }
        )
        manifest = self._write_temp_manifest_and_import_with_fragpipereader(tmp_path, manifest_content)  # fmt: skip
        pd.testing.assert_frame_equal(manifest, expected_manifest_table)

    def test_import_manifest_with_mixed_filled_and_empty_replicates(self, tmp_path):
        manifest_content = "\n".join(
            [
                "\t".join(["C:\\rawfile1.raw", "001", "01", "DDA"]),
                "\t".join(["C:\\rawfile2.raw", "SampleB", "", "DDA"]),
                "\t".join(["C:\\rawfile3.raw", "SampleC", "rep01", "DDA"]),
            ]
        )
        expected_manifest_table = pd.DataFrame(
            {
                "Sample": ["001_1", "SampleB", "SampleC_rep01"],
                "Experiment": ["001", "SampleB", "SampleC"],
                "Replicate": ["1", "", "rep01"],
                "Rawfile": ["rawfile1.raw", "rawfile2.raw", "rawfile3.raw"],
            }
        )
        manifest = self._write_temp_manifest_and_import_with_fragpipereader(tmp_path, manifest_content)
        pd.testing.assert_frame_equal(manifest, expected_manifest_table)

    def test_import_manifest_warns_for_problematic_sample_name(self, tmp_path):
        manifest_content = "\t".join(["C:\\rawfile.raw", "Total", "", "DDA"])
        with pytest.warns(UserWarning, match=r"The sample names 'Total'"):
            manifest = self._write_temp_manifest_and_import_with_fragpipereader(tmp_path, manifest_content)
        assert manifest["Sample"].tolist() == ["Total"]

    def test_import_manifest_with_wrong_number_of_columns_raises_error(self, tmp_path):
        manifest_content = "\t".join(["C:\\rawfile.raw", "Sample", "1"])
        with pytest.raises(ValueError, match="has 3 columns, but 4 are expected"):
            self._write_temp_manifest_and_import_with_fragpipereader(tmp_path, manifest_content)

    def _write_temp_manifest_and_import_with_fragpipereader(self, path, manifest_content):  # fmt: skip
        with open(path / "fragpipe-files.fp-manifest", "w") as tmp:
            tmp.write(manifest_content)
        reader = msreport.reader.FragPipeReader(path)
        return reader.import_manifest()


class TestImportProteins:
    def test_correct_columns_after_renaming(self, test_reader):
        table = test_reader.import_proteins(
            rename_columns=True,
            prefix_column_tags=True,
            drop_protein_info=True,
        )
        assert "Representative protein" in table
        assert table["Potential contaminant"].dtype == bool
        assert "Total peptides" in table
        assert "Intensity SampleA_1" in table
        assert "Protein Length" not in table.columns

    def test_non_existing_file_raises_error(self, tmp_path):
        reader = msreport.reader.FragPipeReader(str(tmp_path))
        with pytest.raises(FileNotFoundError):
            reader.import_proteins()

    def test_import_proteins_without_quantity_columns_warns(self, tmp_path):
        protein_table = pd.DataFrame(
            {
                "Protein": ["sp|P60709|ACTB_HUMAN"],
                "Protein ID": ["P60709"],
                "Indistinguishable Proteins": [""],
            }
        )
        protein_table.to_csv(tmp_path / "combined_protein.tsv", sep="\t", index=False)
        reader = msreport.reader.FragPipeReader(str(tmp_path))
        with pytest.warns(UserWarning, match=r"No sample quantity columns were found in 'combined_protein\.tsv'"):
            result = reader.import_proteins()
        assert result["Representative protein"].tolist() == ["P60709"]


class TestImportPeptides:
    def test_correct_columns_after_renaming(self, test_reader):
        table = test_reader.import_peptides(
            rename_columns=True,
            prefix_column_tags=True,
        )
        assert "Protein reported by software" in table
        assert "Representative protein" in table
        assert "Mapped proteins" in table
        assert "Peptide sequence" in table
        assert "Start position" in table
        assert "Intensity SampleA_1" in table

    def test_column_values_processed_after_import(self, test_reader):
        table = test_reader.import_psm_evidence(
            rename_columns=True,
            rewrite_modifications=True,
        )
        assert not (table["Mapped proteins"] == "").any()


class TestImportIons:
    def test_correct_columns_after_renaming(self, test_reader):
        table = test_reader.import_ions(
            rename_columns=True,
            rewrite_modifications=True,
            prefix_column_tags=True,
        )
        assert "Protein reported by software" in table
        assert "Representative protein" in table
        assert "Mapped proteins" in table
        assert "Start position" in table
        assert "Peptide sequence" in table
        assert "Modified sequence" in table
        assert "Modifications" in table
        assert "Intensity SampleA_1" in table
        assert "Ion ID" in table
        assert table["Peptide sequence"][1] == "CLAALASLR"
        assert table["Modified sequence"][1] == "C[57.0214]LAALASLR"
        assert table["Modifications"][1] == "1:57.0214"
        assert table["Ion ID"][1] == "C[57.0214]LAALASLR_c2"

    def test_column_values_processed_after_import(self, test_reader):
        table = test_reader.import_psm_evidence(
            rename_columns=True,
            rewrite_modifications=True,
        )
        assert not (table["Mapped proteins"] == "").any()


@pytest.mark.parametrize(
    "method, source_path",
    [
        ("import_peptides", "combined_peptide.tsv"),
        ("import_ions", "combined_ion.tsv"),
        ("import_ion_evidence", "SampleA_1/ion.tsv"),
        ("import_psm_evidence", "SampleA_1/psm.tsv"),
    ],
)
class TestPotentialContaminantColumn:
    def test_marks_only_contaminant_rows_as_bool(self, tmp_path, method, source_path):
        table = pd.read_csv(f"./tests/testdata/fragpipe/{source_path}", sep="\t", dtype=str, keep_default_na=False)
        table.loc[0, "Protein"] = "contam_sp|P00001|CONT1_TEST"
        table.loc[1, "Protein"] = "sp|contam_P00002|CONT2_TEST"
        target_path = tmp_path / source_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(target_path, sep="\t", index=False)

        result = getattr(msreport.reader.FragPipeReader(tmp_path, contaminant_tag="contam_"), method)()
        columns = result.columns.tolist()
        assert columns.index("Potential contaminant") == columns.index("Representative protein") + 1
        assert result["Potential contaminant"].dtype == bool
        assert result["Potential contaminant"].tolist() == [True, True] + [False] * (len(result) - 2)


@pytest.mark.parametrize("method, filename", [("import_ion_evidence", "ion.tsv"), ("import_psm_evidence", "psm.tsv")])
class TestReadSampleFolders:
    def test_samples_are_in_alphabetical_order(self, tmp_path, method, filename):
        for folder in ["b_1", "A_2", "a_1"]:
            (tmp_path / folder).mkdir()
            shutil.copy(f"./tests/testdata/fragpipe/SampleA_1/{filename}", tmp_path / folder)
        (tmp_path / "folder_without_table").mkdir()
        table = getattr(msreport.reader.FragPipeReader(tmp_path), method)()
        assert table["Sample"].unique().tolist() == ["a_1", "A_2", "b_1"]

    def test_no_sample_tables_raises_error(self, tmp_path, method, filename):
        (tmp_path / "other_folder").mkdir()
        with pytest.raises(ValueError, match=rf"No '{filename}' files .* Folders found: 'other_folder'"):
            getattr(msreport.reader.FragPipeReader(tmp_path), method)()


class TestImportIonEvidence:
    def test_correct_columns_after_renaming(self, test_reader):
        table = test_reader.import_ion_evidence(
            rename_columns=True,
            rewrite_modifications=True,
            prefix_column_tags=True,
        )
        assert "Protein reported by software" in table
        assert "Representative protein" in table
        assert "Mapped proteins" in table
        assert "Start position" in table
        assert "Peptide sequence" in table
        assert "Modified sequence" in table
        assert "Modifications" in table
        assert "Intensity" in table
        assert "Ion ID" in table

    def test_column_values_processed_after_import(self, test_reader):
        table = test_reader.import_psm_evidence(
            rename_columns=True,
            rewrite_modifications=True,
        )
        assert not (table["Mapped proteins"] == "").any()

    def test_integration_import_ion_evidence(self, test_reader):
        table = test_reader.import_ion_evidence(
            rename_columns=True,
            rewrite_modifications=True,
            prefix_column_tags=True,
        )
        assert sorted(table["Sample"].unique()) == ["SampleA_1", "SampleB_1"]

        table_sample_b = table[table["Sample"] == "SampleB_1"].reset_index()
        assert table_sample_b["Ion ID"][1] == "C[57.0214]YEM[15.9949]ASHLR_c3"
        assert table_sample_b["Modifications"][1] == "1:57.0214;4:15.9949"

    def test_tables_from_different_samples_are_different(self, test_reader):
        table = test_reader.import_ion_evidence()
        table_1 = table[table["Sample"] == "SampleA_1"]
        table_2 = table[table["Sample"] == "SampleB_1"]
        assert not table_1.equals(table_2)

    def test_sample_column_filled_with_parent_folder(self, test_reader):
        table = test_reader.import_ion_evidence()
        assert set(table["Sample"].unique()) == {"SampleA_1", "SampleB_1"}

    def test_concatenated_table_is_reindexed(self, test_reader):
        table = test_reader.import_ion_evidence()
        assert table.index.nunique() == len(table)


class TestImportPsmEvidence:
    def test_correct_columns_after_renaming(self, test_reader):
        table = test_reader.import_psm_evidence(
            rename_columns=True,
            rewrite_modifications=True,
        )
        assert "Protein reported by software" in table
        assert "Representative protein" in table
        assert "Mapped proteins" in table
        assert "Probability" in table
        assert "Start position" in table
        assert "End position" in table
        assert "Peptide sequence" in table
        assert "Modified sequence" in table
        assert "Modifications" in table
        assert "Missed cleavage" in table
        assert "Intensity" in table

    def test_column_values_processed_after_import(self, test_reader):
        table = test_reader.import_psm_evidence(
            rename_columns=True,
            rewrite_modifications=True,
        )
        assert not (table["Mapped proteins"] == "").any()

    def test_tables_from_different_samples_are_different(self, test_reader):
        table = test_reader.import_psm_evidence()
        table_1 = table[table["Sample"] == "SampleA_1"]
        table_2 = table[table["Sample"] == "SampleB_1"]
        assert not table_1.equals(table_2)

    def test_sample_column_filled_with_parent_folder(self, test_reader):
        table = test_reader.import_psm_evidence()
        assert set(table["Sample"].unique()) == {"SampleA_1", "SampleB_1"}

    def test_concatenated_table_is_reindexed(self, test_reader):
        table = test_reader.import_psm_evidence()
        assert table.index.nunique() == len(table)


def test_add_modification_localization_string_to_psm_evidence(test_reader):
    psm_table = pd.DataFrame(
        {
            "M:15.9949": ["SPESHM(1.0000)R", "M(1.0000)QAGPGSDR", ""],
            "M:15.9949 Best Localization": [1.0, 1.0, ""],
            "STY:79.9663": ["S(0.9255)PES(0.0745)HMR", "", ""],
            "STY:79.9663 Best Localization": [0.925, "", ""],
            "L:14.0157": ["", "", "L(1.0000)PEPTIDE"],
            "L:14.0157 Best Localization": ["", "", 1.0],
            "C:0.0000": [np.nan, np.nan, np.nan],
            "C:0.0000 Best Localization": ["", "", ""],
        }
    )
    psm_table_before = psm_table.copy()
    expected_localization_strings = [
        "15.9949@6:1.000;79.9663@1:0.925,4:0.074",
        "15.9949@1:1.000",
        "14.0157@1:1.000",
    ]
    updated_table = test_reader._add_modification_localization_string_to_psm_evidence(psm_table)
    pd.testing.assert_frame_equal(psm_table, psm_table_before)
    assert updated_table["Modification localization string"].tolist() == expected_localization_strings  # fmt: skip


@pytest.mark.parametrize(
    "prefix_column_tag, expected_column",
    [
        (True, "Modification localization string S1"),
        (False, "S1 Modification localization string"),
    ],
)
def test_add_modification_localization_string_with_filled_column(test_reader, prefix_column_tag, expected_column):
    table = pd.DataFrame(
        {
            "S1 Localization": [
                "M:15.9949@FIM(1.000)SPTLK;S:79.9663@FIMS(0.334)PTLK",
                "",
            ]
        }
    )
    updated_table = test_reader._add_modification_localization_string(table, prefix_column_tag=prefix_column_tag)
    assert expected_column in updated_table.columns
    assert updated_table[expected_column].tolist() == [
        "15.9949@3:1.000;79.9663@4:0.334",
        "",
    ]


class TestImportExperimentAnnotation:
    def test_numeric_sample_names_are_read_as_text(self, tmp_path):
        annotation_path = tmp_path / "experiment_annotation.tsv"
        annotation_path.write_text("channel\tsample\tplex\n126\t01\t1\n127N\t02\t1\n")
        reader = msreport.reader.FragPipeReader(str(tmp_path))
        design = reader.import_experiment_annotation(filename=annotation_path.name)
        assert design["Sample"].tolist() == ["01", "02"]
        assert design["Experiment"].tolist() == ["01", "02"]
        assert design["Replicate"].tolist() == ["", ""]
        assert design["Channel"].tolist() == ["126", "127N"]
        assert design["Plex"].dtype == np.int64

    def test_unused_na_channel_and_numeric_sample_keep_expected_values(self, tmp_path):
        annotation_path = tmp_path / "experiment_annotation.tsv"
        annotation_path.write_text("channel\tsample\tplex\n126\t01\t1\n127N\tNA\t1\n127C\t\t1\n")
        reader = msreport.reader.FragPipeReader(str(tmp_path))
        design = reader.import_experiment_annotation(filename=annotation_path.name)
        assert design["Sample"].iloc[0] == "01"
        assert pd.isna(design["Sample"].iloc[1])
        assert pd.isna(design["Sample"].iloc[2])
        assert design["Experiment"].iloc[0] == "01"
        assert pd.isna(design["Experiment"].iloc[1])
        assert pd.isna(design["Experiment"].iloc[2])
        assert design["Replicate"].tolist() == ["", "", ""]
        assert design["Channel"].tolist() == ["126", "127N", "127C"]
        assert design["Channel"].dtype == object
        assert design["Plex"].dtype == np.int64

    def test_unused_na_channel_with_text_sample_keeps_expected_values(self, tmp_path):
        annotation_path = tmp_path / "experiment_annotation.tsv"
        annotation_path.write_text("channel\tsample\tplex\n126\texpA_1\t1\n127N\tNA\t1\n127C\t\t1\n")
        reader = msreport.reader.FragPipeReader(str(tmp_path))
        design = reader.import_experiment_annotation(filename=annotation_path.name)
        assert design["Sample"].iloc[0] == "expA_1"
        assert pd.isna(design["Sample"].iloc[1])
        assert pd.isna(design["Sample"].iloc[2])
        assert design["Experiment"].iloc[0] == "expA"
        assert pd.isna(design["Experiment"].iloc[1])
        assert pd.isna(design["Experiment"].iloc[2])
        assert design["Replicate"].tolist() == ["1", "", ""]
        assert design["Channel"].tolist() == ["126", "127N", "127C"]
        assert design["Channel"].dtype == object
        assert design["Plex"].dtype == np.int64

    def test_warns_for_problematic_sample_name(self, tmp_path):
        annotation_path = tmp_path / "experiment_annotation.tsv"
        annotation_path.write_text("channel\tsample\tplex\n126\tHeLa_Total\t1\n")
        reader = msreport.reader.FragPipeReader(str(tmp_path))
        with pytest.warns(UserWarning, match=r"The sample names 'HeLa_Total'.*end with a prefix that collides"):
            design = reader.import_experiment_annotation(filename=annotation_path.name)
        assert design["Sample"].tolist() == ["HeLa_Total"]


class TestExtractFragpipeLocalizationProbabilities:
    def test_extract_single_modification_with_merged_amino_acid_entries(self):
        # Test case for FragPipe before version 22.0
        localization = msreport.reader.extract_fragpipe_localization_probabilities(
            "STY:79.9663@FIMS(0.334)PT(0.666)LK;"
        )
        expected = {"79.9663": {4: 0.334, 6: 0.666}}
        assert localization == expected

    def test_extract_single_modifications_with_split_amino_aicd_entries(self):
        # Test case for FragPipe version 22.0
        localization = msreport.reader.extract_fragpipe_localization_probabilities(
            "S:79.9663@FIMS(0.334)PTLK;T:79.9663@FIMSPT(0.666)LK;"
        )
        expected = {"79.9663": {4: 0.334, 6: 0.666}}
        assert localization == expected

    def test_extract_multiple_modifications(self):
        localization = msreport.reader.extract_fragpipe_localization_probabilities(
            "M:15.9949@FIM(1.000)SPTLK;S:79.9663@FIMS(0.334)PTLK"
        )
        expected = {"15.9949": {3: 1.0}, "79.9663": {4: 0.334}}
        assert localization == expected

    def test_empty_localization_string_returns_empty_dict(self):
        localization = msreport.reader.extract_fragpipe_localization_probabilities("")
        expected = {}
        assert localization == expected


@pytest.mark.parametrize(
    "modifications_entry, sequence, expected_modifications",
    [
        ("8C(5)", "AAAAAAAC", [(8, "5")]),
        ("3C(A),4C(5)", "AAAAAAAC", [(3, "A"), (4, "5")]),
        ("N-term(5),3A(M)", "AAAAAAAC", [(0, "5"), (3, "M")]),
        ("C-term(M)", "AAC", [(3, "M")]),
        ("C-term(M)", "AACAAC", [(6, "M")]),
        ("", "AAAAAAAC", []),
    ],
)
def test_extract_fragpipe_assigned_modifications(modifications_entry, sequence, expected_modifications):
    extracted_modifications = msreport.reader._reader._extract_fragpipe_assigned_modifications(
        modifications_entry, sequence
    )  # fmt: skip

    assert extracted_modifications == expected_modifications


def test_generate_modification_entries_from_assigned_modifications():
    sequences = ["STVHEILCK", "ATHGQTCAR"]
    assigned_modifications = ["N-term(42.0106),8C(57.0215)", "7C(57.0215)"]  # fmt:skip
    expected_result = {
        "Modified sequence": ["[42.0106]STVHEILC[57.0215]K", "ATHGQTC[57.0215]AR"],
        "Modifications": ["0:42.0106;8:57.0215", "7:57.0215"],
    }
    observed_result = msreport.reader._reader._generate_modification_entries_from_assigned_modifications(
        sequences, assigned_modifications
    )  # fmt:skip
    assert observed_result == expected_result
