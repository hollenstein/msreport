"""Functions for annotating and updating imported result tables."""

import warnings
from collections import defaultdict
from collections.abc import Callable, Iterable
from typing import Any, Protocol

import numpy as np
import pandas as pd

import msreport.helper as helper
from msreport.errors import ProteinsNotInFastaWarning
from msreport.helper.temp import extract_window_around_position


class Protein(Protocol):
    """Abstract protein entry"""

    # identifier: str
    header: str
    sequence: str
    header_fields: dict[str, str]


class ProteinDatabase(Protocol):
    """Abstract protein database"""

    def __getitem__(self, identifier: str) -> Protein: ...

    def __contains__(self, identifier: str) -> bool: ...


def sort_leading_proteins(
    table: pd.DataFrame,
    alphanumeric: bool = True,
    penalize_contaminants: bool = True,
    special_proteins: list[str] | None = None,
    database_order: list[str] | None = None,
) -> pd.DataFrame:
    """Returns a copy of 'table' with sorted leading proteins.

    "Leading proteins" are sorted according to the selected options. The first entry
    of the sorted leading proteins is selected as the new "Representative protein". If
    the columns are present, also the entries of "Leading proteins database origin" and
    "Leading potential contaminants" are reordered, and "Potential contaminant" is
    reassigned according to the representative protein.

    Additional protein annotation columns, refering to a representative protein that has
    been changed, will no longer be valid. It is therefore recommended to remove all
    columns containing protein specific information by enabling 'drop_protein_info'
    during the import of protein tables or to update protein annotation columns if
    possible.

    Args:
        table: Dataframe in which "Leading proteins" will be sorted.
        alphanumeric: If True, protein entries are sorted alpha numerical.
        penalize_contaminants: If True, protein contaminants are sorted to the back.
        special_proteins: Optional, allows specifying a list of protein IDs that
            will always be sorted to the beginning.
        database_order: Optional, allows specifying an order of protein databases that
            will be considered for sorting. Database names that are not present in
            'database_order' are sorted to the end. The protein database of a fasta
            entry is written in the very beginning of the fasta header, e.g. "sp" from
            the fasta header ">sp|P60709|ACTB_HUMAN Actin".

    Returns:
        A copy of 'table' containing sorted leading protein entries.
    """
    sorted_entries = defaultdict(list)
    contaminants_present = "Leading potential contaminants" in table
    db_origins_present = "Leading proteins database origin" in table

    database_encoding: dict[str, int] = defaultdict(lambda: 999)
    if database_order is not None:
        database_encoding.update({db: i for i, db in enumerate(database_order)})
    if penalize_contaminants is not None:
        contaminant_encoding = {"False": 0, "True": 1, False: 0, True: 1}

    for _, row in table.iterrows():
        protein_ids = row["Leading proteins"].split(";")

        sorting_info: list[list] = [[] for _ in protein_ids]
        if special_proteins is not None:
            for i, _id in enumerate(protein_ids):
                sorting_info[i].append(_id not in special_proteins)
        if penalize_contaminants:
            for i, is_contaminant in enumerate(
                row["Leading potential contaminants"].split(";")
            ):
                sorting_info[i].append(contaminant_encoding[is_contaminant])
        if database_order is not None:
            for i, db_origin in enumerate(
                row["Leading proteins database origin"].split(";")
            ):
                sorting_info[i].append(database_encoding[db_origin])
        if alphanumeric:
            for i, _id in enumerate(protein_ids):
                sorting_info[i].append(_id)
        sorting_order = [
            i[0] for i in sorted(enumerate(sorting_info), key=lambda x: x[1])
        ]

        protein_ids = [protein_ids[i] for i in sorting_order]
        sorted_entries["Representative protein"].append(protein_ids[0])
        sorted_entries["Leading proteins"].append(";".join(protein_ids))

        if contaminants_present:
            contaminants = row["Leading potential contaminants"].split(";")
            contaminants = [contaminants[i] for i in sorting_order]
            potential_contaminant = contaminants[0] == "True"
            contaminants = ";".join(contaminants)
            sorted_entries["Potential contaminant"].append(potential_contaminant)
            sorted_entries["Leading potential contaminants"].append(contaminants)

        if db_origins_present:
            db_origins = row["Leading proteins database origin"].split(";")
            db_origins = ";".join([db_origins[i] for i in sorting_order])
            sorted_entries["Leading proteins database origin"].append(db_origins)

    sorted_table = table.copy()
    for key in sorted_entries:
        sorted_table[key] = sorted_entries[key]
    return sorted_table


def add_protein_annotation(
    table: pd.DataFrame,
    protein_db: ProteinDatabase,
    id_column: str = "Representative protein",
    gene_name: bool = False,
    protein_name: bool = False,
    protein_entry: bool = False,
    protein_length: bool = False,
    molecular_weight: bool = False,
    fasta_header: bool = False,
    ibaq_peptides: bool = False,
    database_origin: bool = False,
) -> pd.DataFrame:
    """Uses a FASTA protein database to add protein annotation columns.

    Args:
        table: Dataframe to which the protein annotations are added.
        protein_db: A protein database containing entries from one or multiple FASTA
            files.
        id_column: Column in 'table' that contains protein uniprot IDs, which will be
            used to look up entries in the 'protein_db'.
        gene_name: If True, adds a "Gene name" column.
        protein_name: If True, adds "Protein name" column.
        protein_entry: If True, adds "Protein entry name" column.
        protein_length: If True, adds a "Protein length" column.
        molecular_weight: If True, adds a "Molecular weight [kDa]" column. The molecular
            weight is calculated as the monoisotopic mass in kilo Dalton, rounded to two
            decimal places. Note that there is an opinionated behaviour for non-standard
            amino acids code. "O" is Pyrrolysine, "U" is Selenocysteine, "B" is treated
            as "N", "Z" is treated as "Q", and "X" is ignored.
        fasta_header: If True, adds a "Fasta header" column.
        ibaq_peptides: If True, adds a "iBAQ peptides" columns. The number of iBAQ
            peptides is calculated as the theoretical number of tryptic peptides with
            a length between 7 and 30.
        database_origin: If True, adds a "Database origin" column.

    Returns:
        'table', modified in place.
    """
    proteins = table[id_column].to_list()

    proteins_not_in_db = [
        protein_id for protein_id in proteins if protein_id not in protein_db
    ]
    _warn_proteins_not_in_db(proteins_not_in_db)

    annotations = {}
    if gene_name:
        annotations["Gene name"] = _create_protein_annotations_from_db(
            proteins, protein_db, _get_annotation_gene_name, ""
        )
    if protein_name:
        annotations["Protein name"] = _create_protein_annotations_from_db(
            proteins, protein_db, _get_annotation_protein_name, ""
        )
    if protein_entry:
        annotations["Protein entry name"] = _create_protein_annotations_from_db(
            proteins, protein_db, _get_annotation_protein_entry_name, ""
        )
    if protein_length:
        annotations["Protein length"] = _create_protein_annotations_from_db(
            proteins, protein_db, _get_annotation_sequence_length, -1
        )
    if molecular_weight:
        annotations["Molecular weight [kDa]"] = _create_protein_annotations_from_db(
            proteins, protein_db, _get_annotation_molecular_weight, np.nan
        )
    if fasta_header:
        annotations["Fasta header"] = _create_protein_annotations_from_db(
            proteins, protein_db, _get_annotation_fasta_header, ""
        )
    if database_origin:
        annotations["Database origin"] = _create_protein_annotations_from_db(
            proteins, protein_db, _get_annotation_db_origin, ""
        )
    if ibaq_peptides:
        annotations["iBAQ peptides"] = _create_protein_annotations_from_db(
            proteins, protein_db, _get_annotation_ibaq_peptides, -1
        )
    for column in annotations.keys():
        table[column] = annotations[column]
    return table


def add_protein_site_annotation(
    table: pd.DataFrame,
    protein_db: ProteinDatabase,
    protein_column: str = "Representative protein",
    site_column: str = "Protein site",
) -> pd.DataFrame:
    """Uses a FASTA protein database to add protein site annotation columns.

    Adds the columns "Modified residue", which corresponds to the amino acid at the
    protein site position, and "Sequence window", which contains sequence windows of
    eleven amino acids surrounding the protein site. Sequence windows are centered on
    the respective protein site; missing amino acids due to the position being close to
    the beginning or end of the protein sequence are substituted with "-". For proteins
    missing from the protein database or sites outside the protein sequence, empty
    strings are added and a warning is emitted.

    Args:
        table: Dataframe to which the protein site annotations are added.
        protein_db: A protein database containing entries from one or multiple FASTA
            files.
        protein_column: Column in 'table' that contains protein identifiers, which will
            be used to look up entries in the 'protein_db'.
        site_column: Column in 'table' that contains protein sites, which will be used
            to extract information from the protein sequence. Protein sites are
            one-indexed, meaining the first amino acid of the protein is position 1.

    Returns:
        'table', modified in place.
    """
    proteins = table[protein_column].to_list()
    proteins_not_in_db = [
        protein_id for protein_id in proteins if protein_id not in protein_db
    ]
    _warn_proteins_not_in_db(proteins_not_in_db)

    annotations: dict[str, list[str]] = {
        "Modified residue": [],
        "Sequence window": [],
    }
    sites_outside_sequence = []
    for protein, site in zip(table[protein_column], table[site_column], strict=True):
        if protein not in protein_db:
            annotations["Modified residue"].append("")
            annotations["Sequence window"].append("")
            continue

        protein_sequence = protein_db[protein].sequence
        if site < 1 or site > len(protein_sequence):
            sites_outside_sequence.append(f"{protein}:{site}")
            annotations["Modified residue"].append("")
            annotations["Sequence window"].append("")
            continue

        modified_residue = protein_sequence[site - 1]
        annotations["Modified residue"].append(modified_residue)

        sequence_window = extract_window_around_position(protein_sequence, site)
        annotations["Sequence window"].append(sequence_window)

    _warn_sites_outside_sequence(sites_outside_sequence)

    for column, annotation_values in annotations.items():
        table[column] = annotation_values
    return table


def add_leading_proteins_annotation(
    table: pd.DataFrame,
    protein_db: ProteinDatabase,
    id_column: str = "Leading proteins",
    gene_name: bool = False,
    protein_entry: bool = False,
    protein_length: bool = False,
    fasta_header: bool = False,
    ibaq_peptides: bool = False,
    database_origin: bool = False,
) -> pd.DataFrame:
    """Uses a FASTA protein database to add leading protein annotation columns.

    Generates protein annotations for multi protein entries, where each entry can
    contain one or multiple protein ids, multiple protein ids are separated by ";".

    Args:
        table: Dataframe to which the protein annotations are added.
        protein_db: A protein database containing entries from one or multiple FASTA
            files.
        id_column: Column in 'table' that contains leading protein uniprot IDs, which
            will be used to look up entries in the 'protein_db'.
        gene_name: If True, adds a "Leading proteins gene name" column.
        protein_entry: If True, adds "Leading proteins entry name" column.
        protein_length: If True, adds a "Leading proteins length" column.
        fasta_header: If True, adds a "Leading proteins fasta header" column.
        ibaq_peptides: If True, adds a "Leading proteins iBAQ peptides" columns. The
            number of iBAQ peptides is calculated as the theoretical number of tryptic
            peptides with a length between 7 and 30.
        database_origin: If True, adds a "Leading proteins database origin" column.

    Returns:
        'table', modified in place.
    """
    leading_protein_entries = table[id_column].to_list()

    proteins_not_in_db = [
        protein_id
        for leading_entry in leading_protein_entries
        for protein_id in leading_entry.split(";")
        if protein_id not in protein_db
    ]
    _warn_proteins_not_in_db(proteins_not_in_db)

    annotations = {}
    if gene_name:
        annotation = _create_multi_protein_annotations_from_db(
            leading_protein_entries, protein_db, _get_annotation_gene_name
        )
        annotations["Leading proteins gene name"] = annotation
    if protein_entry:
        annotation = _create_multi_protein_annotations_from_db(
            leading_protein_entries, protein_db, _get_annotation_protein_entry_name
        )
        annotations["Leading proteins entry name"] = annotation
    if protein_length:
        annotation = _create_multi_protein_annotations_from_db(
            leading_protein_entries, protein_db, _get_annotation_sequence_length
        )
        annotations["Leading proteins length"] = annotation
    if fasta_header:
        annotation = _create_multi_protein_annotations_from_db(
            leading_protein_entries, protein_db, _get_annotation_fasta_header
        )
        annotations["Leading proteins fasta header"] = annotation
    if ibaq_peptides:
        annotation = _create_multi_protein_annotations_from_db(
            leading_protein_entries, protein_db, _get_annotation_ibaq_peptides
        )
        annotations["Leading proteins iBAQ peptides"] = annotation
    if database_origin:
        annotation = _create_multi_protein_annotations_from_db(
            leading_protein_entries, protein_db, _get_annotation_db_origin
        )
        annotations["Leading proteins database origin"] = annotation
    for column in annotations.keys():
        table[column] = annotations[column]
    return table


def add_protein_site_identifiers(
    table: pd.DataFrame,
    protein_db: ProteinDatabase,
    site_column: str,
    protein_name_column: str,
):
    """Adds a "Protein site identifier" column to the 'table'.

    The "Protein site identifier" is generated by concatenating the protein name
    with the amino acid and position of the protein site or sites, e.g. "P12345 - S123"
    or "P12345 - S123 / T125". The amino acid is extracted from the protein sequence at
    the position of the site. If the protein name is not available, the
    "Representative protein" entry is used instead. For proteins missing from the
    protein database or sites outside the protein sequence, the residue letter is
    omitted and only the position is kept, and a warning is emitted. Modifies 'table'
    in place and returns None.

    Args:
        table: Dataframe to which the protein site identifiers are added.
        protein_db: A protein database containing entries from one or multiple FASTA
            files. Protein identifiers in the 'table' column "Representative protein"
            are used to look up entries in the 'protein_db'.
        site_column: Column in 'table' that contains protein site positions. Positions
            are one-indexed, meaning the first amino acid of the protein is position 1.
            Multiple sites in a single entry should be separated by ";".
        protein_name_column: Column in 'table' that contains protein names, which will
            be used to generate the identifier. If no name is available, the accession
            is used instead.

    Raises:
        ValueError: If the "Representative protein", 'protein_name_column' or
            'site_column' is not found in the 'table'.
    """
    if site_column not in table.columns:
        raise ValueError(f"Column '{site_column}' not found in the table.")
    if protein_name_column not in table.columns:
        raise ValueError(f"Column '{protein_name_column}' not found in the table.")
    if "Representative protein" not in table.columns:
        raise ValueError("Column 'Representative protein' not found in the table.")

    site_identifiers = []
    proteins_not_in_db = []
    sites_outside_sequence = []
    for accession, sites, name in zip(
        table["Representative protein"],
        table[site_column].astype(str),
        table[protein_name_column],
        strict=True,
    ):
        protein_identifier = name if name else accession
        if accession not in protein_db:
            proteins_not_in_db.append(accession)
            aa_site_tag = " / ".join(sites.split(";"))
            site_identifiers.append(f"{protein_identifier} - {aa_site_tag}")
            continue

        protein_sequence = protein_db[accession].sequence
        aa_sites = []
        for site in sites.split(";"):
            site_pos = int(site)
            if 1 <= site_pos <= len(protein_sequence):
                aa = protein_sequence[site_pos - 1]
                aa_sites.append(f"{aa}{site}")
            else:
                sites_outside_sequence.append(f"{accession}:{site}")
                aa_sites.append(site)
        aa_site_tag = " / ".join(aa_sites)
        site_identifier = f"{protein_identifier} - {aa_site_tag}"
        site_identifiers.append(site_identifier)

    _warn_proteins_not_in_db(proteins_not_in_db)
    _warn_sites_outside_sequence(sites_outside_sequence)
    table["Protein site identifier"] = site_identifiers


def add_sequence_coverage(
    protein_table: pd.DataFrame,
    peptide_table: pd.DataFrame,
    id_column: str = "Protein reported by software",
) -> None:
    """Calculates "Sequence coverage" and adds a new column to the 'protein_table'.

    Sequence coverage is represented as a percentage, with values ranging from 0 to 100.
    Requires the columns "Start position" and "End position" in the 'peptide_table', and
    "Protein length" in the 'protein_table'. For protein entries where the sequence
    coverage cannot be calculated, `NaN` is added. Modifies 'protein_table' in place
    and returns None.

    Args:
        protein_table: Dataframe to which the "Sequence coverage" column is added.
        peptide_table: Dataframe which contains peptide information required for
            calculation of the protein sequence coverage.
        id_column: Column used to match entries between the 'protein_table' and the
            'peptide_table', must be present in both tables. Default
            "Protein reported by software".
    """
    peptide_positions = {}
    for protein_id, peptide_group in peptide_table.groupby(by=id_column):
        positions = list(
            zip(
                peptide_group["Start position"],
                peptide_group["End position"],
                strict=True,
            )
        )
        peptide_positions[protein_id] = sorted(positions)

    sequence_coverages = []
    for protein_id, protein_length in zip(
        protein_table[id_column], protein_table["Protein length"], strict=True
    ):
        can_calculate_coverage = True
        if protein_id not in peptide_positions:
            can_calculate_coverage = False
        if protein_length < 1:
            can_calculate_coverage = False
        try:
            protein_length = int(protein_length)
        except ValueError:
            can_calculate_coverage = False

        if can_calculate_coverage:
            sequence_coverage = helper.calculate_sequence_coverage(
                protein_length, peptide_positions[protein_id], ndigits=1
            )
        else:
            sequence_coverage = np.nan
        sequence_coverages.append(sequence_coverage)
    protein_table["Sequence coverage"] = sequence_coverages


def add_ibaq_intensities(
    table: pd.DataFrame,
    normalize: bool = True,
    ibaq_peptide_column: str = "iBAQ peptides",
    intensity_tag: str = "Intensity",
    ibaq_tag: str = "iBAQ intensity",
) -> None:
    """Adds iBAQ intensity columns to the 'table'.

    Requires a column containing the theoretical number of iBAQ peptides. Modifies
    'table' in place and returns None.

    Args:
        table: Dataframe to which the iBAQ intensity columns are added.
        normalize: Scales iBAQ intensities per sample so that the sum of all iBAQ
            intensities is equal to the sum of all Intensities.
        ibaq_peptide_column: Column in 'table' containing the number of iBAQ peptides.
            No iBAQ intensity is calculated for rows with negative values or zero in the
            ibaq_peptide_column.
        intensity_tag: Substring used to identify intensity columns from the 'table'
            that are used to calculate iBAQ intensities.
        ibaq_tag: Substring used for naming the new 'table' columns containing the
            calculated iBAQ intensities. The column names are generated by replacing
            the 'intensity_tag' with the 'ibaq_tag'.
    """
    for intensity_column in helper.find_columns(table, intensity_tag):
        ibaq_column = intensity_column.replace(intensity_tag, ibaq_tag)
        valid = table[ibaq_peptide_column] > 0

        table[ibaq_column] = np.nan
        table.loc[valid, ibaq_column] = (
            table.loc[valid, intensity_column] / table.loc[valid, ibaq_peptide_column]
        )

        if normalize:
            total_intensity = table.loc[valid, intensity_column].sum()
            total_ibaq = table.loc[valid, ibaq_column].sum()
            factor = total_intensity / total_ibaq
            table.loc[valid, ibaq_column] = table.loc[valid, ibaq_column] * factor


def add_peptide_positions(
    table: pd.DataFrame,
    protein_db: ProteinDatabase,
    peptide_column: str = "Peptide sequence",
    protein_column: str = "Representative protein",
) -> None:
    """Adds peptide "Start position" and "End position" positions to the table.

    For entries where the protein is absent from the FASTA or the peptide sequence
    could not be matched to the protein sequence, start and end positions of -1 are
    added. Modifies 'table' in place and returns None.

    Args:
        table: Dataframe to which the protein annotations are added.
        protein_db: A protein database containing entries from one or multiple FASTA
            files.
        peptide_column: Column in 'table' that contains the peptide sequence. Peptide
            sequences must only contain amino acids and no other symbols.
        protein_column: Column in 'table' that contains protein IDs that are used to
            find matching entries in the FASTA files.
    """
    peptide_positions: dict[str, list[int]] = {"Start position": [], "End position": []}
    proteins_not_in_db = []
    for peptide, protein_id in zip(
        table[peptide_column], table[protein_column], strict=True
    ):
        if protein_id in protein_db:
            sequence = protein_db[protein_id].sequence
            start = sequence.find(peptide) + 1
            end = start + len(peptide) - 1
            if start == 0:
                start, end = -1, -1
        else:
            proteins_not_in_db.append(protein_id)
            start, end = -1, -1
        peptide_positions["Start position"].append(start)
        peptide_positions["End position"].append(end)

    for key in peptide_positions:
        table[key] = peptide_positions[key]

    _warn_proteins_not_in_db(proteins_not_in_db)


def add_protein_modifications(table: pd.DataFrame):
    """Adds a "Protein modifications" column.

    To generate the "Protein modifications" column, the positions from the
    "Modifications" column are increased according to the peptide positions
    ("Start position" column). Modifies 'table' in place and returns None.

    Args:
        table: Dataframe to which the "Protein modifications" column is added.
    """
    protein_modification_entries = []
    for mod_entry, start_pos in zip(
        table["Modifications"], table["Start position"], strict=True
    ):
        if mod_entry:
            protein_mods = []
            for peptide_site, mod in [m.split(":") for m in mod_entry.split(";")]:
                protein_site = int(peptide_site) + start_pos - 1
                protein_mods.append([str(protein_site), mod])
            protein_mod_string = ";".join([f"{pos}:{mod}" for pos, mod in protein_mods])
        else:
            protein_mod_string = ""
        protein_modification_entries.append(protein_mod_string)
    table["Protein modifications"] = protein_modification_entries


def propagate_representative_protein(
    target_table: pd.DataFrame, source_table: pd.DataFrame
) -> None:
    """Propagates "Representative protein" column from the source to the target table.

    The column "Protein reported by software" is used to match entries between the two
    tables. Then entries from "Representative protein" are propagated from the
    'source_table' to matching rows in the 'target_table'. Modifies 'target_table' in
    place and returns None.

    All other protein-specific columns in 'target_table', including "Potential
    contaminant", are not updated and still describe the previous protein.

    Args:
        target_table: Dataframe to which "Representative protein" entries will be added.
        source_table: Dataframe from which "Representative protein" entries are
            propagated.
    """
    protein_lookup = {}
    for old, new in zip(
        source_table["Protein reported by software"],
        source_table["Representative protein"],
        strict=True,
    ):
        protein_lookup[old] = new

    new_protein_ids = []
    for old in target_table["Protein reported by software"]:
        new_protein_ids.append(protein_lookup[old] if old in protein_lookup else old)
    target_table["Representative protein"] = new_protein_ids


def _create_protein_annotations_from_db(
    protein_ids: Iterable[str],
    protein_db: ProteinDatabase,
    query_function: Callable,
    default_value: Any,
) -> list[Any]:
    """Returns a list of multi protein entry annotations.

    Used to generate protein annotations for protein entries. For each protein id an
    annotation is generated by looking up the protein entry in the protein database,
    which is then submitted to the specified query function.

    Args:
        protein_ids: Iterable of protein ids.
        protein_db: A protein database containing entries from one or multiple FASTA
            files.
        query_function: Function that gets as arguments an msreport.helper.temp.Protein
            instance and a default return value and returns either a string or float.
        default_value: Default value if a protein is absent from the 'protein_db' or
            the query_function cannot extract an annotation.

    Returns:
        A list of multi protein annotations, where each entry can either correspond to
        the annotation of one or multiple proteins, which are separated by ";".
    """
    annotation_values = []
    for protein_id in protein_ids:
        query_result = []
        if protein_id in protein_db:
            db_entry = protein_db[protein_id]
            query_result = query_function(db_entry, default_value)
            annotation_values.append(query_result)
        else:
            annotation_values.append(default_value)
    return annotation_values


def _create_multi_protein_annotations_from_db(
    protein_entries: Iterable[str],
    protein_db: ProteinDatabase,
    query_function: Callable,
) -> list[str]:
    """Returns a list of multi protein entry annotations.

    Can be used to generate protein annotations for multi protein entries, where each
    entry can contain one or multiple protein ids, multiple protein ids are separated
    by ";". For each protein id an annotation is generated by looking up the protein
    entry in the protein database, which is then submitted to the specified query
    function. If a protein id is not present in the protein database or if the query
    function cannot extract an annotation from the database entry, an empty string will
    be used.

    Args:
        protein_entries: Iterable of protein entries. Each protein entry correpsonds to
            one or multiple protein ids, separated by ";".
        protein_db: A protein database containing entries from one or multiple FASTA
            files.
        query_function: Function that gets as arguments an msreport.helper.temp.Protein
            instance and a default return value and returns either a string or float.

    Returns:
        A list of multi protein annotations, where each entry can either correspond to
        the annotation of one or multiple proteins, which are separated by ";".
    """
    annotation_values = []
    default_value = ""
    for protein_query in protein_entries:
        query_result = []
        for protein_id in protein_query.split(";"):
            if protein_id in protein_db:
                db_entry = protein_db[protein_id]
                query_result.append(query_function(db_entry, default_value))
            else:
                query_result.append(default_value)
        annotation_value = ";".join(map(str, query_result))
        annotation_values.append(annotation_value)
    return annotation_values


def _get_annotation_sequence_length(protein_entry: Protein, default_value: Any) -> Any:
    return len(protein_entry.sequence)


def _get_annotation_fasta_header(protein_entry: Protein, default_value: Any) -> Any:
    return protein_entry.header


def _get_annotation_gene_name(protein_entry: Protein, default_value: Any) -> Any:
    return protein_entry.header_fields.get("gene_name", default_value)


def _get_annotation_protein_name(protein_entry: Protein, default_value: Any) -> Any:
    return protein_entry.header_fields.get("protein_name", default_value)


def _get_annotation_protein_entry_name(
    protein_entry: Protein, default_value: Any
) -> Any:
    return protein_entry.header_fields.get("entry_name", default_value)


def _get_annotation_db_origin(protein_entry: Protein, default_value: Any) -> Any:
    return protein_entry.header_fields.get("db", default_value)


def _get_annotation_ibaq_peptides(protein_entry: Protein, default_value: Any) -> Any:
    return helper.calculate_tryptic_ibaq_peptides(protein_entry.sequence)


def _get_annotation_molecular_weight(protein_entry: Protein, default_value: Any) -> Any:
    """Returns moleculare weight in kilo Dalton, rounded to two decimal places."""
    monoisotopic_mass = helper.calculate_monoisotopic_mass(protein_entry.sequence)
    molecular_weight_kda = round(monoisotopic_mass / 1000, 2)
    return molecular_weight_kda


def _warn_proteins_not_in_db(missing_ids: list[str], stacklevel: int = 3) -> None:
    if not missing_ids:
        return
    unique_ids = list(dict.fromkeys(missing_ids))
    preview = ", ".join(repr(protein_id) for protein_id in unique_ids[:5])
    warnings.warn(
        f"{len(missing_ids)} protein IDs ({len(unique_ids)} unique) were not found "
        f"in the protein database and could not be annotated. "
        f"First {min(len(unique_ids), 5)}: {preview}. "
        "Check that the FASTA files are the ones used for the search.",
        ProteinsNotInFastaWarning,
        stacklevel=stacklevel,
    )


def _warn_sites_outside_sequence(sites_outside: list[str], stacklevel: int = 3) -> None:
    if not sites_outside:
        return
    preview = ", ".join(sites_outside[:3])
    if len(sites_outside) > 3:
        preview += ", ..."
    warnings.warn(
        f"{len(sites_outside)} protein site(s) lie outside the protein sequence "
        f"(first: {preview}). The FASTA file may differ from the one used for "
        "the search. These sites were not annotated.",
        UserWarning,
        stacklevel=stacklevel,
    )
