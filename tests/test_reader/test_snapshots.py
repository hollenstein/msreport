from __future__ import annotations

import pytest

import msreport.reader

pytestmark = pytest.mark.filterwarnings("error::UserWarning")


class TestMaxQuantSnapshots:
    @pytest.fixture(autouse=True)
    def _init_reader(self):
        self.reader = msreport.reader.MaxQuantReader("./tests/testdata/maxquant", contaminant_tag="CON__")

    def test_maxquant_proteins(self, assert_matches_snapshot):
        table = self.reader.import_proteins()
        assert_matches_snapshot(table, "maxquant_proteins")

    def test_maxquant_proteins_suffix_dropinfo(self, assert_matches_snapshot):
        table = self.reader.import_proteins(prefix_column_tags=False, drop_protein_info=True)
        assert_matches_snapshot(table, "maxquant_proteins_suffix_dropinfo")

    def test_maxquant_proteins_raw(self, assert_matches_snapshot):
        table = self.reader.import_proteins(rename_columns=False)
        assert_matches_snapshot(table, "maxquant_proteins_raw")

    def test_maxquant_peptides(self, assert_matches_snapshot):
        table = self.reader.import_peptides()
        assert_matches_snapshot(table, "maxquant_peptides")

    def test_maxquant_ion_evidence(self, assert_matches_snapshot):
        table = self.reader.import_ion_evidence()
        assert_matches_snapshot(table, "maxquant_ion_evidence")


class TestFragPipeSnapshots:
    @pytest.fixture(autouse=True)
    def _init_reader(self):
        self.reader = msreport.reader.FragPipeReader("./tests/testdata/fragpipe", contaminant_tag="contam_")

    def test_fragpipe_design(self, assert_matches_snapshot):
        table = self.reader.import_design()
        assert_matches_snapshot(table, "fragpipe_design")

    def test_fragpipe_proteins(self, assert_matches_snapshot):
        table = self.reader.import_proteins()
        assert_matches_snapshot(table, "fragpipe_proteins")

    def test_fragpipe_proteins_suffix_dropinfo(self, assert_matches_snapshot):
        table = self.reader.import_proteins(prefix_column_tags=False, drop_protein_info=True)
        assert_matches_snapshot(table, "fragpipe_proteins_suffix_dropinfo")

    def test_fragpipe_proteins_raw(self, assert_matches_snapshot):
        table = self.reader.import_proteins(rename_columns=False)
        assert_matches_snapshot(table, "fragpipe_proteins_raw")

    def test_fragpipe_peptides(self, assert_matches_snapshot):
        table = self.reader.import_peptides()
        assert_matches_snapshot(table, "fragpipe_peptides")

    def test_fragpipe_ions(self, assert_matches_snapshot):
        table = self.reader.import_ions()
        assert_matches_snapshot(table, "fragpipe_ions")

    def test_fragpipe_ions_suffix(self, assert_matches_snapshot):
        table = self.reader.import_ions(prefix_column_tags=False)
        assert_matches_snapshot(table, "fragpipe_ions_suffix")

    def test_fragpipe_ion_evidence(self, assert_matches_snapshot):
        table = self.reader.import_ion_evidence()
        assert_matches_snapshot(table, "fragpipe_ion_evidence", sort_by=["Sample"])

    def test_fragpipe_psm_evidence(self, assert_matches_snapshot):
        table = self.reader.import_psm_evidence()
        assert_matches_snapshot(table, "fragpipe_psm_evidence", sort_by=["Sample"])

    def test_fragpipe_sample_proteins(self, assert_matches_snapshot):
        table = self.reader.import_proteins(filename="SampleA_1/protein.tsv")
        assert_matches_snapshot(table, "fragpipe_sample_proteins")


class TestSpectronautSyntheticSnapshots:
    @pytest.fixture(autouse=True)
    def _init_reader(self):
        self.reader = msreport.reader.SpectronautReader("./tests/testdata/spectronaut_synthetic")

    def test_spectronaut_synthetic_design(self, assert_matches_snapshot):
        table = self.reader.import_design()
        assert_matches_snapshot(table, "spectronaut_synthetic_design")

    def test_spectronaut_synthetic_proteins(self, assert_matches_snapshot):
        table = self.reader.import_proteins()
        assert_matches_snapshot(table, "spectronaut_synthetic_proteins")

    def test_spectronaut_synthetic_proteins_keepinfo_suffix(self, assert_matches_snapshot):
        table = self.reader.import_proteins(drop_protein_info=False, prefix_column_tags=False)
        assert_matches_snapshot(table, "spectronaut_synthetic_proteins_keepinfo_suffix")

    def test_spectronaut_synthetic_peptides(self, assert_matches_snapshot):
        table = self.reader.import_peptides(filetag="peptide")
        assert_matches_snapshot(table, "spectronaut_synthetic_peptides")

    def test_spectronaut_synthetic_ion_evidence(self, assert_matches_snapshot):
        table = self.reader.import_ion_evidence(filetag="ion_evidence")
        assert_matches_snapshot(table, "spectronaut_synthetic_ion_evidence")
