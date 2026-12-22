"""Provides tools for importing and standardizing quantitative proteomics data.

This module offers software-specific reader classes to import raw result tables (e.g.,
proteins, peptides, ions) from various proteomics software (MaxQuant, FragPipe,
Spectronaut) and convert them into a standardized `msreport` format. Additionally, it
provides functions for annotating imported data with biological metadata, such as
protein information (e.g., sequence length, molecular weight) and peptide positions,
extracted from a ProteinDatabase (FASTA file).

New columns added to imported protein tables:
- Representative protein
- Leading proteins
- Protein reported by software

Standardized column names for quantitative values (if available in the software output):
- Spectral count "sample name"
- Unique spectral count "sample name"
- Total spectral count "sample name"
- Intensity "sample name"
- LFQ intensity "sample name"
- iBAQ intensity "sample name"
"""

from ._annotate import (
    Protein,
    ProteinDatabase,
    add_ibaq_intensities,
    add_leading_proteins_annotation,
    add_peptide_positions,
    add_protein_annotation,
    add_protein_modifications,
    add_protein_site_annotation,
    add_protein_site_identifiers,
    add_sequence_coverage,
    propagate_representative_protein,
    sort_leading_proteins,
)
from ._reader import (
    FragPipeReader,
    MaxQuantReader,
    ResultReader,
    SpectronautReader,
    extract_fragpipe_localization_probabilities,
    extract_maxquant_localization_probabilities,
    extract_sample_names,
    extract_spectronaut_localization_probabilities,
)

__all__ = [
    "FragPipeReader",
    "MaxQuantReader",
    "Protein",
    "ProteinDatabase",
    "ResultReader",
    "SpectronautReader",
    "add_ibaq_intensities",
    "add_leading_proteins_annotation",
    "add_peptide_positions",
    "add_protein_annotation",
    "add_protein_modifications",
    "add_protein_site_annotation",
    "add_protein_site_identifiers",
    "add_sequence_coverage",
    "extract_fragpipe_localization_probabilities",
    "extract_maxquant_localization_probabilities",
    "extract_sample_names",
    "extract_spectronaut_localization_probabilities",
    "propagate_representative_protein",
    "sort_leading_proteins",
]
