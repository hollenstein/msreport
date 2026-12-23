"""Readers and parsers for importing search engine result tables."""

import warnings
from collections import OrderedDict
from collections.abc import Iterable

import pandas as pd

import msreport.helper as helper
import msreport.peptidoform
from msreport.errors import ReaderInputError
from msreport.reader import _files
from msreport.reader._columns import require_columns


class ResultReader:
    """Base Reader class, is by itself not functional."""

    data_directory: str
    filenames: dict[str, str]
    default_filenames: dict[str, str]
    protected_columns: list[str]
    column_mapping: dict[str, str]
    column_tag_mapping: OrderedDict[str, str]
    sample_column_tags: list[str]

    def __init__(self):
        self.data_directory = ""
        self.filenames = {}

    def _read_file(self, which: str, sep: str | None = None) -> pd.DataFrame:
        """Read a result table.

        Args:
            which: Lookup the filename in self.filenames. If 'which' is not present in
                self.filenames, 'which' is used as the filename.
            sep: Delimiter to use when reading the file. If None, tabs are used, except
                for ".csv" files, which are detected from the first line as tab or
                comma.
        """
        if which in self.filenames:
            filename = self.filenames[which]
        else:
            filename = which
        return _files.read_table(self.data_directory, filename, sep=sep)

    def _rename_columns(self, df: pd.DataFrame, prefix_tag: bool) -> pd.DataFrame:
        """Returns a new dataframe with renamed columns.

        First columns are renamed according to self.column_mapping. Next, tags in
        columns are renamed according to self.column_tag_mapping. Then, for columns
        containing sample names, sample names are and tags are rearranged. Columns from
        self.protected_column_positions are not modified.

        Note that it is essential to rename column names before attempting to rename
        sample columns, as e.g. in FragPipe the "Intensity" substring is present in
        multiple columns.
        """
        new_df = df.copy()

        # Store positions of protected columns
        protected_column_positions = {}
        for col in self.protected_columns:
            if col in new_df.columns:
                protected_column_positions[col] = new_df.columns.get_loc(col)

        # Rename columns
        new_df.rename(columns=self.column_mapping, inplace=True)
        for old_tag, new_tag in self.column_tag_mapping.items():
            new_df.columns = [c.replace(old_tag, new_tag) for c in new_df.columns]

        for tag in self.sample_column_tags:
            # Original columns have already been replaced with new names
            tag = self.column_tag_mapping.get(tag, tag).strip()
            new_df = _rearrange_column_tag(new_df, tag, prefix_tag)

        # Rename protected columns to the original name
        protected_column_mapping = {}
        for col, col_idx in protected_column_positions.items():
            protected_column_mapping[new_df.columns[col_idx]] = col
        new_df.rename(columns=protected_column_mapping, inplace=True)
        return new_df

    def _drop_columns(
        self, df: pd.DataFrame, columns_to_drop: list[str]
    ) -> pd.DataFrame:
        """Returns a new data frame without the specified columns."""
        remaining_columns = []
        for column in df.columns:
            if column not in columns_to_drop:
                remaining_columns.append(column)
        return df[remaining_columns].copy()

    def _drop_columns_by_tag(self, df: pd.DataFrame, tag: str) -> pd.DataFrame:
        """Returns a new data frame without columns containing 'tag'."""
        columns = helper.find_columns(df, tag, must_be_substring=False)
        return self._drop_columns(df, columns)

    def _source_columns(self, name: str) -> tuple[str, ...]:
        """Returns all column names that are called 'name' after renaming."""
        sources = [old for old, new in self.column_mapping.items() if new == name]
        return (*sources, name)

    def _sample_name_tags(self) -> list[str]:
        raw_tags = [
            *self.sample_column_tags,
            *self.column_tag_mapping.keys(),
            *self.column_tag_mapping.values(),
        ]
        return list(dict.fromkeys(tag.strip() for tag in raw_tags if tag.strip()))

    def _warn_if_no_sample_columns(self, columns: Iterable[str], filename: str) -> None:
        raw_tags = list(
            dict.fromkeys([*self.sample_column_tags, *self.column_tag_mapping.keys()])
        )
        if any(tag in col for col in columns for tag in raw_tags):
            return
        preview = ", ".join(repr(tag) for tag in raw_tags)
        warnings.warn(
            f"No sample quantity columns were found in {filename!r} "
            f"(looked for: {preview}). The file may be a different report type, "
            "or the software changed its column names. The imported table contains "
            "no quantitative values.",
            UserWarning,
            stacklevel=3,
        )

    def _add_data_directory(self, path) -> None:
        """Checks that the location exists and stores the path as given."""
        _files.check_location(path)
        self.data_directory = path


class MaxQuantReader(ResultReader):
    """MaxQuant result reader.

    Methods:
        import_proteins: Reads a "proteinGroups.txt" file and returns a processed
            dataframe, conforming to the MsReport naming convention.
        import_peptides: Reads a "peptides.txt" file and returns a processed
            dataframe, conforming to the MsReport naming convention.
        import_ion_evidence: Reads an "evidence.txt" file and returns a processed
            dataframe, conforming to the MsReport naming convention.

    Attributes:
        default_filenames: (class attribute) Look up of filenames for the result files
            generated by MaxQuant.
        sample_column_tags: (class attribute) Column tags for which an additional column
            is present per sample.
        column_mapping: (class attribute) Used to rename original column names from
            MaxQuant according to the MsReport naming convention.
        column_tag_mapping: (class attribute) Mapping of original sample column tags
            from MaxQuant to column tags according to the MsReport naming convention,
            used to replace column names containing the original column tag.
        protein_info_columns: (class attribute) List of columns that contain protein
            specific information. Used to allow removing all protein specific
            information prior to changing the representative protein.
        protein_info_tags: (class attribute) List of tags present in columns that
            contain protein specific information per sample.
        data_directory (str): Location of the MaxQuant "txt" folder
        filenames (dict[str, str]): Look up of filenames generated by MaxQuant
    """

    default_filenames: dict[str, str] = {
        "proteins": "proteinGroups.txt",
        "peptides": "peptides.txt",
        "ion_evidence": "evidence.txt",
    }
    protected_columns: list[str] = ["iBAQ peptides"]
    sample_column_tags: list[str] = [
        "LFQ intensity",
        "Intensity",
        "iBAQ",
        "MS/MS count",
        "Sequence coverage",
    ]
    column_mapping: dict[str, str] = {
        "Peptides": "Total peptides",
        "Sequence coverage [%]": "Sequence coverage",
        "MS/MS count": "Spectral count Combined",  # proteinGroups, evidence
        "MS/MS Count": "Spectral count Combined",  # peptides
        "Sequence": "Peptide sequence",  # peptides, evidence
        "Sequence length": "Protein length",
        "Mol. weight [kDa]": "Molecular weight [kDa]",
        "Experiment": "Sample",
    }
    column_tag_mapping: OrderedDict[str, str] = OrderedDict(
        [("MS/MS count", "Spectral count"), ("iBAQ", "iBAQ intensity")]
    )
    protein_info_columns: list[str] = [
        "Protein names",
        "Gene names",
        "Fasta headers",
        "Sequence coverage [%]",
        "Unique + razor sequence coverage [%]",
        "Unique sequence coverage [%]",
        "Mol. weight [kDa]",
        "Sequence length",
        "Sequence lengths",
        "iBAQ peptides",
    ]
    protein_info_tags: list[str] = ["iBAQ", "Sequence coverage", "site positions"]

    def __init__(
        self, directory: str, isobar: bool = False, contaminant_tag: str = "CON__"
    ) -> None:
        """Initializes the MaxQuantReader.

        Args:
            directory: Location of the MaxQuant "txt" folder. Can also be a zip file
                (`'my.zip'`) or a folder inside a zip file (`'my.zip/project/txt'`).
                Nested zip files, password-protected archives and other archive formats
                are not supported.
            isobar: Unused; has no effect and emits a `UserWarning` if True. Defaults
                to False.
            contaminant_tag: Prefix of Protein ID entries to identify contaminants.

        Raises:
            FileNotFoundError: If `directory` or a folder inside a zip does not exist.
            NotADirectoryError: If `directory` is not a folder.
            ReaderInputError: If `directory` is an invalid zip file.
        """
        self._add_data_directory(directory)
        self.filenames: dict[str, str] = self.default_filenames.copy()
        self._isobar: bool = isobar
        self._contaminant_tag: str = contaminant_tag
        if isobar:
            warnings.warn(
                "The 'isobar' argument of MaxQuantReader has no effect.",
                UserWarning,
                stacklevel=2,
            )

    def import_proteins(
        self,
        filename: str | None = None,
        rename_columns: bool = True,
        prefix_column_tags: bool = True,
        drop_decoy: bool = True,
        drop_idbysite: bool = True,
        drop_protein_info: bool = False,
    ) -> pd.DataFrame:
        """Reads a "proteinGroups.txt" file and returns a processed dataframe.

        Adds three new protein entry columns to comply with the MsReport convention:
        "Protein reported by software", "Leading proteins", "Representative protein".

        "Protein reported by software" contains the first protein ID from the "Majority
        protein IDs" column. "Leading proteins" contain all entries from the "Majority
        protein IDs" column that have the same and highest number of mapped peptides in
        the "Peptide counts (all)" column, multiple protein entries are separated by
        ";". "Representative protein" contains the first entry form "Leading proteins".

        Several columns in the "proteinGroups.txt" file contain information specific
        for the protein entry of the "Majority protein IDs" column. If leading proteins
        will be re-sorted later, it is recommended to remove columns containing protein
        specific information by setting 'drop_protein_info=True'.

        Args:
            filename: allows specifying an alternative filename, otherwise the default
                filename is used.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            prefix_column_tags: If True, column tags such as "Intensity" are added
                in front of the sample names, e.g. "Intensity sample_name". If False,
                column tags are added afterwards, e.g. "Sample_name Intensity"; default
                True.
            drop_decoy: If True, decoy entries are removed and the "Reverse" column is
                dropped; default True.
            drop_idbysite: If True, protein groups that were only identified by site are
                removed and the "Only identified by site" columns is dropped; default
                True.
            drop_protein_info: If True, columns containing protein specific information,
                such as "Gene names", "Sequence coverage [%]" or "iBAQ peptides". See
                MaxQuantReader.protein_info_columns and MaxQuantReader.protein_info_tags
                for a full list of columns that will be removed. Default False.

        Returns:
            A dataframe containing the processed protein table.

        Raises:
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        which = "proteins" if filename is None else filename
        df = self._read_file(which)
        filename = self.filenames.get(which, which)
        required = ["Majority protein IDs", "Peptide counts (all)"]
        if drop_decoy:
            required.append("Reverse")
        if drop_idbysite:
            required.append("Only identified by site")
        require_columns(
            df.columns,
            required,
            table='MaxQuant protein table ("proteinGroups.txt")',
            source=f"'{filename}' in '{self.data_directory}'",
        )
        self._warn_if_no_sample_columns(df.columns, filename)
        df = self._add_protein_entries(df)

        if drop_decoy:
            df = self._drop_decoy(df)
        if drop_idbysite:
            df = self._drop_idbysite(df)
        if drop_protein_info:
            df = self._drop_columns(df, self.protein_info_columns)
            for tag in self.protein_info_tags:
                df = self._drop_columns_by_tag(df, tag)
        if rename_columns:
            df = self._rename_columns(df, prefix_column_tags)
        return df

    def import_peptides(
        self,
        filename: str | None = None,
        rename_columns: bool = True,
        prefix_column_tags: bool = True,
        drop_decoy: bool = True,
    ) -> pd.DataFrame:
        """Reads a "peptides.txt" file and returns a processed dataframe.

        Adds new columns to comply with the MsReport convention:
        "Protein reported by software" and "Representative protein", both contain the
        first entry from "Leading razor protein".

        Args:
            filename: allows specifying an alternative filename, otherwise the default
                filename is used.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            prefix_column_tags: If True, column tags such as "Intensity" are added
                in front of the sample names, e.g. "Intensity sample_name". If False,
                column tags are added afterwards, e.g. "Sample_name Intensity"; default
                True.
            drop_decoy: If True, decoy entries are removed and the "Reverse" column is
                dropped; default True.

        Returns:
            A dataframe containing the processed peptide table.

        Raises:
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        which = "peptides" if filename is None else filename
        df = self._read_file(which)
        filename = self.filenames.get(which, which)
        required = ["Leading razor protein"]
        if drop_decoy:
            required.append("Reverse")
        require_columns(
            df.columns,
            required,
            table='MaxQuant peptide table ("peptides.txt")',
            source=f"'{filename}' in '{self.data_directory}'",
        )
        self._warn_if_no_sample_columns(df.columns, filename)
        df["Protein reported by software"] = _extract_protein_ids(
            df["Leading razor protein"]
        )
        df["Representative protein"] = df["Protein reported by software"]
        # Note that _add_protein_entries would need to be adapted for the peptide table.
        # df = self._add_protein_entries(df)
        if drop_decoy:
            df = self._drop_decoy(df)
        if rename_columns:
            df = self._rename_columns(df, prefix_column_tags)
        return df

    def import_ion_evidence(
        self,
        filename: str | None = None,
        rename_columns: bool = True,
        rewrite_modifications: bool = True,
        drop_decoy: bool = True,
    ) -> pd.DataFrame:
        """Reads an "evidence.txt" file and returns a processed dataframe.

        Adds new columns to comply with the MsReport convention. "Modified sequence",
        "Modifications columns", "Modification localization string". "Protein reported
        by software" and "Representative protein", both contain the first entry from
        "Leading razor protein". "Ion ID" contains unique entries for each ion, which
        are generated by concatenating the "Modified sequence" and "Charge" columns, and
        if present, the "Compensation voltage" column.

        "Modified sequence" entries contain modifications within square brackets.
        "Modification" entries are strings in the form of "position:modification_tag",
        multiple modifications are joined by ";". An example for a modified sequence and
        a modification entry: "PEPT[Phospho]IDO[Oxidation]", "4:Phospho;7:Oxidation".

        "Modification localization string" contains localization probabilities in the
        format "Mod1@Site1:Probability1,Site2:Probability2;Mod2@Site3:Probability3",
        e.g. "15.9949@11:1.000;79.9663@3:0.200,4:0.800". Refer to
        `msreport.peptidoform.make_localization_string` for details.

        Args:
            filename: Allows specifying an alternative filename, otherwise the default
                filename is used.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            rewrite_modifications: If True, the peptide format in "Modified sequence" is
                changed according to the MsReport convention, and a "Modifications" is
                added to contains the amino acid position for all modifications.
                Requires 'rename_columns' to be true. Default True.
            drop_decoy: If True, decoy entries are removed and the "Reverse" column is
                dropped; default True.

        Returns:
            A dataframe containing the processed ion table.

        Raises:
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        which = "ion_evidence" if filename is None else filename
        df = self._read_file(which)
        filename = self.filenames.get(which, which)
        required: list[str | tuple[str, ...]] = ["Leading razor protein"]
        if drop_decoy:
            required.append("Reverse")
        if rewrite_modifications and rename_columns:
            for name in ["Peptide sequence", "Modified sequence", "Charge"]:
                required.append(self._source_columns(name))
        require_columns(
            df.columns,
            required,
            table='MaxQuant ion evidence table ("evidence.txt")',
            source=f"'{filename}' in '{self.data_directory}'",
        )
        df["Protein reported by software"] = _extract_protein_ids(
            df["Leading razor protein"]
        )
        df["Representative protein"] = df["Protein reported by software"]

        if drop_decoy:
            df = self._drop_decoy(df)
        if rename_columns:
            # Actually there are no column tags as the table is in long format
            df = self._rename_columns(df, prefix_tag=True)
        if rewrite_modifications and rename_columns:
            df = self._add_peptide_modification_entries(df)
            df = self._add_modification_localization_string(df)
            df["Ion ID"] = df["Modified sequence"] + "_c" + df["Charge"].astype(str)
            if "Compensation voltage" in df.columns:
                _cv = df["Compensation voltage"].astype(str)
                df["Ion ID"] = df["Ion ID"] + "_cv" + _cv
        return df

    def _add_protein_entries(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds standardized protein entry columns to the data frame.

        Adds new columns to comply with the MsReport convention. "Protein reported by
        software" contains the first protein ID from the "Majority protein IDs" column.
        "Leading proteins" contain all entries from the "Majority protein IDs" column
        that have the same and highest number of mapped peptides in the "Peptide counts
        (all)" column, multiple protein entries are separated by ";". "Representative
        protein" contains the first entry form "Leading proteins". "Potential
        contaminant" contains Boolean values.

        Args:
            df: Dataframe containing a MaxQuant result table.

        Returns:
            A copy of the input dataframe with updated columns.
        """
        # NOTE: not tested directly, only via integration #
        leading_protein_entries = self._collect_leading_protein_entries(df)
        protein_entry_table = _process_protein_entries(
            leading_protein_entries, self._contaminant_tag
        )
        for key in protein_entry_table:
            df[key] = protein_entry_table[key]
        return df

    def _collect_leading_protein_entries(self, df: pd.DataFrame) -> list[list[str]]:
        """Generates a list of leading proteins from the "Majority protein IDs" column.

        Each entry in the list contains a list of all entries from the "Majority
        protein IDs" column that have the same and highest number of mapped peptides in
        the "Peptide counts (all)" column.

        Can only be used for "proteinGroups.txt" tables.

        Args:
            df: Dataframe containing a "proteinGroups.txt" table.

        Returns:
            A list of the same length as the input dataframe. Each position contains a
            list of leading protein entries, which a minimum of one entry.
        """
        leading_protein_entries = []
        for majority_ids_entry, count_entry in zip(
            df["Majority protein IDs"], df["Peptide counts (all)"], strict=True
        ):
            proteins = majority_ids_entry.split(";")
            counts = [int(i) for i in count_entry.split(";")]
            highest_count = max(counts)
            # The counts refer to "Protein IDs", which can contain additional proteins
            # after those listed in "Majority protein IDs".
            protein_entries = [
                f for f, c in zip(proteins, counts, strict=False) if c >= highest_count
            ]
            leading_protein_entries.append(protein_entries)
        return leading_protein_entries

    def _add_peptide_modification_entries(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds standardized "Modified sequence" and "Modifications columns".

        "Modified sequence" entries contain modifications within square brackets.
        "Modification" entries are strings in the form of "position:modification_text",
        multiple modifications are joined by ";". An example for a modified sequence and
        a modification entry: "PEPT[Phospho]IDO[Oxidation]", "4:Phospho;7:Oxidation".

        Requires the columns "Peptide sequence" and "Modified sequence" from the
        software output.

        Args:
            df: Dataframe containing "Peptide sequence" and "Modified sequence" columns.

        Returns:
            A copy of the input dataframe with updated columns.
        """
        # TODO: not tested
        mod_sequences = df["Modified sequence"].str.split("_").str[1]
        mod_entries = _generate_modification_entries(
            df["Peptide sequence"], mod_sequences, "(", ")"
        )
        new_df = df.copy()
        new_df["Modified sequence"] = mod_entries["Modified sequence"]
        new_df["Modifications"] = mod_entries["Modifications"]
        return new_df

    def _add_modification_localization_string(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds modification localization string columns.

        Extracts localization probabilities from all "MODIFICATION Probabilities"
        columns, converts them into the standardized modification localization string
        format used by msreport, and adds new columns with the tag
        "Modification localization string". Probabilities are written in the format
        "Mod1@Site1:Probability1,Site2:Probability2;Mod2@Site3:Probability3",
        e.g. "15.9949@11:1.000;79.9663@3:0.200,4:0.800". Refer to
        `msreport.peptidoform.make_localization_string` for details.

        Args:
            df: Dataframe containing a "MODIFICATION Probabilities" columns.

        Returns:
            A copy of the input dataframe with updated columns.
        """
        # TODO: not tested
        new_df = df.copy()
        mod_probability_columns = msreport.helper.find_columns(new_df, "Probabilities")
        localization_string_column = "Modification localization string"

        mod_localization_probabilities: list[dict[str, dict[int, float]]] = [
            {} for _ in range(new_df.shape[0])
        ]
        for probability_column in mod_probability_columns:
            # FUTURE: Type should be checked and enforced during the import
            if not pd.api.types.is_string_dtype(new_df[probability_column].dtype):
                new_df[probability_column] = (
                    new_df[probability_column].astype(str).replace("nan", "")
                )
            mod_tag = probability_column.split("Probabilities")[0].strip()

            for row_idx, entry in enumerate(new_df[probability_column]):
                mod_probabilities = extract_maxquant_localization_probabilities(entry)
                if mod_probabilities:
                    mod_localization_probabilities[row_idx][mod_tag] = mod_probabilities

        localization_strings = []
        for mod_localization_entry in mod_localization_probabilities:
            localization_string = msreport.peptidoform.make_localization_string(
                mod_localization_entry
            )
            localization_strings.append(localization_string)
        new_df[localization_string_column] = localization_strings
        return new_df

    def _drop_decoy(self, df: pd.DataFrame) -> pd.DataFrame:
        """Returns a dataframe not containing decoy entries.

        Also removes the "Reverse" column.
        """
        return self._drop_columns(df.loc[df["Reverse"] != "+"], ["Reverse"])

    def _drop_idbysite(self, df: pd.DataFrame) -> pd.DataFrame:
        """Returns a dataframe not containing entries only identified by site.

        Also removes the "Only identified by site" column.
        """
        return self._drop_columns(
            df.loc[df["Only identified by site"] != "+"], ["Only identified by site"]
        )


class FragPipeReader(ResultReader):
    """FragPipe result reader.

    Methods:
        import_design: Depending on the quantification strategy, imports either the
            manifest file or the experiment annotation file and returns a processed
            design dataframe.
        import_manifest: Reads a "fragpipe-files.fp-manifest" file and returns a
            processed design dataframe.
        import_experiment_annotation: Reads a "experiment_annotation" file and returns a
            processed design dataframe.
        import_proteins: Reads a "combined_protein.tsv" or "protein.tsv" file and
            returns a processed dataframe, conforming to the MsReport naming
            convention.
        import_peptides: Reads a "combined_peptide.tsv" or "peptide.tsv" file and
            returns a processed dataframe, conforming to the MsReport naming
            convention.
        import_ions: Reads a "combined_ion.tsv" or "ion.tsv" file and returns a
            processed dataframe, conforming to the MsReport naming convention.
        import_ion_evidence: Reads and concatenates all "ion.tsv" files and returns a
            processed dataframe, conforming to the MsReport naming convention.

    Attributes:
        default_filenames: (class attribute) Look up of default filenames of the result
            files generated by FragPipe.
        isobar_filenames: (class attribute) Look up of default filenames of the result
            files generated by FragPipe, which are relevant when using isobaric
            quantification.
        sample_column_tags: (class attribute) Tags (column name substrings) that
            idenfity sample columns. Sample columns are those, for which one unique
            column is present per sample, for example intensity columns.
        column_mapping: (class attribute) Used to rename original column names from
            FragPipe according to the MsReport naming convention.
        column_tag_mapping: (class attribute) Mapping of original sample column tags
            from FragPipe to column tags according to the MsReport naming convention,
            used to replace column names containing the original column tag.
        protein_info_columns: (class attribute) List of columns that contain information
            specific to the leading protein.
        protein_info_tags: (class attribute) List of substrings present in columns that
            contain information specific to the leading protein.
        data_directory (str): Location of the folder containing FragPipe result files.
        filenames (dict[str, str]): Look up of FragPipe result filenames used for
            importing protein or other tables.
    """

    default_filenames: dict[str, str] = {
        "proteins": "combined_protein.tsv",
        "peptides": "combined_peptide.tsv",
        "ions": "combined_ion.tsv",
        "ion_evidence": "ion.tsv",
        "psm_evidence": "psm.tsv",
        "manifest": "fragpipe-files.fp-manifest",
        "experiment_annotation": "experiment_annotation.tsv",
    }
    sil_filenames: dict[str, str] = {
        "proteins": "combined_protein_label_quant.tsv",
        "peptides": "combined_modified_peptide_label_quant.tsv",
        "ions": "combined_ion_label_quant.tsv",
    }

    protected_columns: list[str] = []
    sample_column_tags: list[str] = [
        "Spectral Count",
        "Unique Spectral Count",
        "Total Spectral Count",
        "Intensity",
        "MaxLFQ Intensity",
    ]
    column_mapping: dict[str, str] = {
        "Peptide": "Peptide sequence",  # PSM
        "Modified Peptide": "Modified sequence",  # PSM
        "Protein Start": "Start position",  # PSM
        "Protein End": "End position",  # PSM
        "Number of Missed Cleavages": "Missed cleavage",  # PSM
        "PeptideProphet Probability": "Probability",  # PSM
        "Compensation Voltage": "Compensation voltage",  # PSM and ion
        "Peptide Sequence": "Peptide sequence",  # Peptide and ion
        "Modified Sequence": "Modified sequence",  # Modified peptide and ion
        "Start": "Start position",  # Peptide and ion
        "End": "End position",  # Peptide and ion
        "Mapped Proteins": "Mapped proteins",  # All PSM, ion, and peptide tables
        "Combined Total Peptides": "Total peptides",  # From LFQ
        "Total Peptides": "Total peptides",  # From TMT
        "Description": "Protein name",
        "Protein Length": "Protein length",
        "Entry Name": "Protein entry name",
        "Gene": "Gene name",
    }
    column_tag_mapping: OrderedDict[str, str] = OrderedDict(
        [
            ("MaxLFQ Intensity", "LFQ intensity"),
            ("Total Spectral Count", "Total spectral count"),
            ("Unique Spectral Count", "Unique spectral count"),
            ("Spectral Count", "Spectral count"),
        ]
    )
    protein_info_columns: list[str] = [
        "Protein",
        "Protein ID",
        "Entry Name",
        "Gene",
        "Protein Length",
        "Organism",
        "Protein Existence",
        "Description",
        "Indistinguishable Proteins",
    ]
    protein_info_tags: list[str] = []

    def __init__(
        self,
        directory: str,
        isobar: bool = False,
        sil: bool = False,
        contaminant_tag: str = "contam_",
    ) -> None:
        """Initializes the FragPipeReader.

        Args:
            directory: Location of the FragPipe result folder. Can also be a zip file
                (`'my.zip'`) or a folder inside a zip file
                (`'my.zip/project/fragpipe'`). Nested zip files, password-protected
                archives and other archive formats are not supported.
            isobar: Set to True if quantification strategy was TMT, iTRAQ or similar;
                default False.
            sil: Set to True if the FragPipe result files are from a stable isotope
                labeling experiment, such as SILAC; default False.
            contaminant_tag: Prefix of Protein ID entries to identify contaminants;
                default "contam_".

        Raises:
            ValueError: If both `isobar` and `sil` are True.
            FileNotFoundError: If `directory` or a folder inside a zip does not exist.
            NotADirectoryError: If `directory` is not a folder.
            ReaderInputError: If `directory` is an invalid zip file.
        """
        if sil and isobar:
            raise ValueError("Cannot set both 'isobar' and 'sil' to True.")
        self._add_data_directory(directory)
        self._isobar: bool = isobar
        self._sil: bool = sil
        self._contaminant_tag: str = contaminant_tag

        self.filenames = self.default_filenames.copy()
        if sil:
            self.filenames.update(self.sil_filenames)

    def import_design(self, sort: bool = False) -> pd.DataFrame:
        """Reads the experimental design file and returns a processed design dataframe.

        Depending on the quantification strategy (isobaric or label-free/sil), either
        the experiment annotation file or the manifest file is imported.

        Args:
            sort: If True, the design dataframe is sorted by "Experiment" and
                "Replicate"; default False.
        """
        if self._isobar:
            return self.import_experiment_annotation(sort=sort)
        else:
            return self.import_manifest(sort=sort)

    def import_manifest(
        self, filename: str | None = None, sort: bool = False
    ) -> pd.DataFrame:
        """Read a 'fp-manifest' file and returns a processed design dataframe.

        The manifest columns "Path", "Experiment", and "Bioreplicate" are mapped to the
        design table columns "Rawfile", "Experiment", and "Replicate". Whole-number
        bioreplicates are normalized per value (for example "01" becomes "1") to match
        FragPipe, while empty values and experiment names stay as written. The
        "Rawfile" column is extracted as the filename from the full path. The "Sample"
        column is generated by combining "Experiment" and "Replicate" with an underscore
        (e.g., "Experiment_Replicate"), except when "Replicate" is empty, in which case
        "Sample" is set to "Experiment". If "Experiment" is missing, it is set to "exp"
        by default.

        Args:
            filename: Allows specifying an alternative filename, otherwise the default
                filename is used.
            sort: If True, the design dataframe is sorted by "Experiment" and
                "Replicate"; default False.

        Returns:
            A dataframe containing the processed design table with columns:
            "Sample", "Experiment", "Replicate", "Rawfile".

        Raises:
            FileNotFoundError: If the specified manifest file does not exist.
            ReaderInputError: If the manifest file does not have four columns.
        """
        if filename is None:
            filename = self.filenames["manifest"]
        fp_manifest = _files.read_table(
            self.data_directory,
            filename,
            header=None,
            dtype=str,
            keep_default_na=False,
        )
        if len(fp_manifest.columns) != 4:
            raise ReaderInputError(
                f"The FragPipe manifest '{filename}' in '{self.data_directory}' has "
                f"{len(fp_manifest.columns)} columns, but 4 are expected (path, "
                "experiment, bioreplicate, data type)."
            )
        fp_manifest.columns = ["Path", "Experiment", "Bioreplicate", "Data type"]

        design = pd.DataFrame(
            {
                "Sample": "",
                "Experiment": fp_manifest["Experiment"],
                "Replicate": fp_manifest["Bioreplicate"].map(_normalize_bioreplicate),
                "Rawfile": fp_manifest["Path"].apply(
                    # Required to handle Windows and Unix style paths on either system
                    lambda x: x.replace("\\", "/").split("/")[-1]
                ),
            }
        )
        # FragPipe uses "exp" for missing 'Experiment' values
        design.loc[design["Experiment"] == "", "Experiment"] = "exp"
        # FragPipe combines 'Experiment' + "_" + 'Replicate' into 'Sample', except when
        # 'Replicate' is empty, in which case 'Sample' is set to 'Experiment'.
        design["Sample"] = design["Experiment"] + "_" + design["Replicate"]
        design.loc[design["Replicate"] == "", "Sample"] = design["Experiment"]

        if sort:
            design.sort_values(by=["Experiment", "Replicate"], inplace=True)
            design.reset_index(drop=True, inplace=True)
        self._warn_problematic_sample_names(design["Sample"])
        return design

    def import_experiment_annotation(
        self, filename: str | None = None, sort: bool = False
    ) -> pd.DataFrame:
        """Read a 'experiment_annotation' file and returns a processed design dataframe.

        The annotation columns "sample", "channel", and "plex" are mapped to the design
        table columns "Sample", "Channel", and "Plex". The "Experiment" and "Replicate"
        columns are extracted from the "Sample" column by splitting at the last
        underscore, if there is no underscore, "Replicate" is set to an empty string.

        Note that this convention of splitting the "Sample" column does confirm to the
        FragPipe convention, but FragPipe does not enforce it for the experiment
        annotation file.

        Args:
            filename: Allows specifying an alternative filename, otherwise the default
                filename is used.
            sort: If True, the design dataframe is sorted by "Experiment" and
                "Replicate"; default False.

        Returns:
            A dataframe containing the processed design table with columns:
            "Sample", "Experiment", "Replicate", "Channel", and "Plex".

        Raises:
            FileNotFoundError: If the experiment annotation file does not exist.
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        if filename is None:
            filename = self.filenames["experiment_annotation"]
        annotation = _files.read_table(
            self.data_directory,
            filename,
            fill_missing_text=False,
            dtype={"sample": str},
        )
        require_columns(
            annotation.columns,
            ["sample", "channel", "plex"],
            table='FragPipe experiment annotation ("experiment_annotation.tsv")',
            source=f"'{filename}' in '{self.data_directory}'",
        )

        design = pd.DataFrame(
            {
                "Sample": annotation["sample"],
                "Experiment": annotation["sample"].str.rsplit("_", n=1).str[0],
                "Replicate": annotation["sample"].str.rsplit("_", n=1).str[1],
                "Channel": annotation["channel"],
                "Plex": annotation["plex"],
            }
        )
        design["Replicate"] = design["Replicate"].fillna("")

        if sort:
            design.sort_values(by=["Experiment", "Replicate"], inplace=True)
            design.reset_index(drop=True, inplace=True)

        self._warn_problematic_sample_names(design["Sample"])
        return design

    def _warn_problematic_sample_names(self, sample_names: Iterable[str]) -> None:
        problematic_names = _find_problematic_sample_names(
            sample_names, self._sample_name_tags()
        )
        if not problematic_names:
            return
        names = ", ".join(repr(name) for name in problematic_names)
        warnings.warn(
            f"The sample names {names} are reserved words, contain a column tag "
            "of the FragPipe tables (for example 'Intensity' or 'Spectral Count'), "
            "or end with a prefix that collides with a multi-word column tag "
            "(for example 'Total' before 'Spectral Count'). "
            "The columns of these samples get wrong names when a protein, peptide "
            "or ion table is imported, or are not found by functions that select "
            "sample columns by tag. Rename the samples in FragPipe (experiment and "
            "bioreplicate, or the sample names in the experiment annotation file), "
            "or rename the columns of the imported table by hand.",
            UserWarning,
            stacklevel=3,
        )

    def import_proteins(
        self,
        filename: str | None = None,
        rename_columns: bool = True,
        prefix_column_tags: bool = True,
        drop_protein_info: bool = False,
    ) -> pd.DataFrame:
        """Reads a "combined_protein.tsv" or "protein.tsv" file and returns a processed
        dataframe.

        Adds four protein entry columns to comply with the MsReport convention:
        "Protein reported by software", "Leading proteins", "Representative protein",
        "Potential contaminant".

        "Protein reported by software" contains the protein ID extracted from the
        "Protein" column. "Leading proteins" contains the combined protein IDs extracted
        from the "Protein" and "Indistinguishable Proteins" columns, multiple entries
        are separated by ";". "Representative protein" contains the first entry form
        "Leading proteins".

        Several columns in the "combined_protein.tsv" file contain information specific
        for the protein entry of the "Protein" column. If leading proteins will be
        re-sorted later, it is recommended to remove columns containing protein specific
        information by setting 'drop_protein_info=True'.

        Args:
            filename: Allows specifying an alternative filename, otherwise the default
                filename is used.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            prefix_column_tags: If True, column tags such as "Intensity" are added
                in front of the sample names, e.g. "Intensity sample_name". If False,
                column tags are added afterwards, e.g. "Sample_name Intensity"; default
                True.
            drop_protein_info: If True, columns containing protein specific information,
                such as "Gene" or "Protein Length". See
                FragPipeReader.protein_info_columns and FragPipeReader.protein_info_tags
                for a full list of columns that will be removed. Default False.

        Returns:
            A dataframe containing the processed protein table.

        Raises:
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        which = "proteins" if filename is None else filename
        df = self._read_file(which)
        filename = self.filenames.get(which, which)
        required = ["Protein"]
        if not self._sil:
            required.append("Indistinguishable Proteins")
        require_columns(
            df.columns,
            required,
            table='FragPipe protein table ("combined_protein.tsv" or "protein.tsv")',
            source=f"'{filename}' in '{self.data_directory}'",
        )
        self._warn_if_no_sample_columns(df.columns, filename)
        df = self._add_protein_entries(df)
        if drop_protein_info:
            df = self._drop_columns(df, self.protein_info_columns)
            for tag in self.protein_info_tags:
                df = self._drop_columns_by_tag(df, tag)
        if rename_columns:
            df = self._rename_columns(df, prefix_column_tags)
        return df

    def import_peptides(
        self,
        filename: str | None = None,
        rename_columns: bool = True,
        prefix_column_tags: bool = True,
    ) -> pd.DataFrame:
        """Reads a "combined_peptide.tsv" file and returns a processed dataframe.

        Adds new columns to comply with the MsReport convention:
        "Protein reported by software", "Representative protein", and
        "Potential contaminant". "Potential contaminant" checks only the representative
        protein from "Protein", not mapped proteins. The existing "Mapped Proteins"
        column is rewritten to prepend the representative protein and separate IDs with
        ";", and is renamed to "Mapped proteins" when `rename_columns=True`.

        Args:
            filename: allows specifying an alternative filename, otherwise the default
                filename is used.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            prefix_column_tags: If True, column tags such as "Intensity" are added
                in front of the sample names, e.g. "Intensity sample_name". If False,
                column tags are added afterwards, e.g. "Sample_name Intensity"; default
                True.

        Returns:
            A dataframe containing the processed peptide table.

        Raises:
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        which = "peptides" if filename is None else filename
        df = self._read_file(which)
        filename = self.filenames.get(which, which)
        require_columns(
            df.columns,
            ["Protein", "Mapped Proteins"],
            table='FragPipe peptide table ("combined_peptide.tsv" or "peptide.tsv")',
            source=f"'{filename}' in '{self.data_directory}'",
        )
        self._warn_if_no_sample_columns(df.columns, filename)
        df["Protein reported by software"] = _extract_protein_ids(df["Protein"])
        df["Representative protein"] = df["Protein reported by software"]
        df["Potential contaminant"] = _mark_contaminants(
            df["Protein"], self._contaminant_tag
        )
        df["Mapped Proteins"] = self._collect_mapped_proteins(df)
        # Note that _add_protein_entries would need to be adapted for the peptide table.
        # df = self._add_protein_entries(df)
        if rename_columns:
            df = self._rename_columns(df, prefix_column_tags)
        return df

    def import_ions(
        self,
        filename: str | None = None,
        rename_columns: bool = True,
        rewrite_modifications: bool = True,
        prefix_column_tags: bool = True,
    ) -> pd.DataFrame:
        """Reads a "combined_ion.tsv" or "ion.tsv" file and returns a processed
        dataframe.

        Adds new columns to comply with the MsReport convention. "Modified sequence",
        "Modifications", and "Modification localization string" columns. "Protein
        reported by software" and "Representative protein" both contain the first entry
        from "Protein". "Potential contaminant" checks only the representative protein
        from "Protein", not mapped proteins. The existing "Mapped Proteins" column is
        rewritten to prepend the representative protein and separate IDs with ";", and
        is renamed to "Mapped proteins" when `rename_columns=True`. "Ion ID" contains
        unique entries for each ion, which are generated by concatenating the
        "Modified sequence" and "Charge" columns, and if present, the
        "Compensation voltage" column.

        "Modified sequence" entries contain modifications within square brackets.
        "Modification" entries are strings in the form of "position:modification_text",
        multiple modifications are joined by ";". An example for a modified sequence and
        a modification entry: "PEPT[Phospho]IDO[Oxidation]", "4:Phospho;7:Oxidation".

        If the table contains "Localization" columns, their probabilities are converted
        into "Modification localization string" columns. Note that the format of the
        modification itself is not modified, and no protein site entries are added.

        Args:
            filename: Allows specifying an alternative filename, otherwise the default
                filename is used.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            rewrite_modifications: If True, the peptide format in "Modified sequence" is
                changed according to the MsReport convention, and a "Modifications" is
                added to contains the amino acid position for all modifications.
                Requires 'rename_columns' to be true. Default True.
            prefix_column_tags: If True, column tags such as "Intensity" are added
                in front of the sample names, e.g. "Intensity sample_name". If False,
                column tags are added afterwards, e.g. "Sample_name Intensity"; default
                True.

        Returns:
            A DataFrame containing the processed ion table.

        Raises:
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        which = "ions" if filename is None else filename
        df = self._read_file(which)
        filename = self.filenames.get(which, which)
        required: list[str | tuple[str, ...]] = ["Protein", "Mapped Proteins"]
        if rewrite_modifications and rename_columns:
            for name in ["Peptide sequence", "Modified sequence", "Charge"]:
                required.append(self._source_columns(name))
        require_columns(
            df.columns,
            required,
            table='FragPipe ion table ("combined_ion.tsv" or "ion.tsv")',
            source=f"'{filename}' in '{self.data_directory}'",
        )
        self._warn_if_no_sample_columns(df.columns, filename)

        # FUTURE: replace this by _add_protein_entries(df, False) if FragPipe adds
        #         'Indistinguishable Proteins' to the ion table.
        df["Protein reported by software"] = _extract_protein_ids(df["Protein"])
        df["Representative protein"] = df["Protein reported by software"]
        df["Potential contaminant"] = _mark_contaminants(
            df["Protein"], self._contaminant_tag
        )
        df["Mapped Proteins"] = self._collect_mapped_proteins(df)

        if rename_columns:
            df = self._rename_columns(df, prefix_column_tags)
        if rewrite_modifications and rename_columns:
            df = self._add_peptide_modification_entries(df)
            df = self._add_modification_localization_string(df, prefix_column_tags)
            df["Ion ID"] = df["Modified sequence"] + "_c" + df["Charge"].astype(str)
            if "Compensation voltage" in df.columns:
                _cv = df["Compensation voltage"].astype(str)
                df["Ion ID"] = df["Ion ID"] + "_cv" + _cv

        return df

    def import_ion_evidence(
        self,
        filename: str | None = None,
        rename_columns: bool = True,
        rewrite_modifications: bool = True,
        prefix_column_tags: bool = True,
    ) -> pd.DataFrame:
        """Reads and concatenates all "ion.tsv" files and returns a processed dataframe.

        Adds new columns to comply with the MsReport convention. "Modified sequence",
        "Modifications", and "Modification localization string" columns. "Protein
        reported by software" and "Representative protein" both contain the first entry
        from "Protein". "Potential contaminant" checks only the representative protein
        from "Protein", not mapped proteins. The existing "Mapped Proteins" column is
        rewritten to prepend the representative protein and separate IDs with ";", and
        is renamed to "Mapped proteins" when `rename_columns=True`. "Ion ID" contains
        unique entries for each ion, which are generated by concatenating the
        "Modified sequence" and "Charge" columns, and if present, the
        "Compensation voltage" column.

        "Modified sequence" entries contain modifications within square brackets.
        "Modification" entries are strings in the form of "position:modification_text",
        multiple modifications are joined by ";". An example for a modified sequence and
        a modification entry: "PEPT[Phospho]IDO[Oxidation]", "4:Phospho;7:Oxidation".

        "Modification localization string" contains localization probabilities in the
        format "Mod1@Site1:Probability1,Site2:Probability2;Mod2@Site3:Probability3",
        e.g. "15.9949@11:1.000;79.9663@3:0.200,4:0.800". Refer to
        `msreport.peptidoform.make_localization_string` for details.

        Args:
            filename: Allows specifying an alternative filename, otherwise the default
                filename is used.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            rewrite_modifications: If True, the peptide format in "Modified sequence" is
                changed according to the MsReport convention, and a "Modifications" is
                added to contains the amino acid position for all modifications.
                Requires 'rename_columns' to be true. Default True.
            prefix_column_tags: If True, column tags such as "Intensity" are added
                in front of the sample names, e.g. "Intensity sample_name". If False,
                column tags are added afterwards, e.g. "Sample_name Intensity"; default
                True.

        Returns:
            A DataFrame containing the processed ion table. The rows are ordered by the
            names of the sample folders.

        Raises:
            ReaderInputError: If no sample folder contains the file.
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        if filename is None:
            filename = self.default_filenames["ion_evidence"]
        df = self._read_sample_tables(filename)
        required: list[str | tuple[str, ...]] = [
            "Protein",
            "Mapped Proteins",
            "Modified Sequence",
            "Charge",
        ]
        if rewrite_modifications and rename_columns:
            required.append(self._source_columns("Peptide sequence"))
        require_columns(
            df.columns,
            required,
            table='FragPipe ion tables of the samples ("ion.tsv")',
            source=f"'<sample>/{filename}' in '{self.data_directory}'",
        )

        # --- Process dataframe --- #
        df["Ion ID"] = df["Modified Sequence"] + "_c" + df["Charge"].astype(str)
        if "Compensation Voltage" in df.columns:
            df["Ion ID"] = df["Ion ID"] + "_cv" + df["Compensation Voltage"].astype(str)
        # FUTURE: replace this by _add_protein_entries(df, False) if FragPipe adds
        #         'Indistinguishable Proteins' to the ion table.
        df["Protein reported by software"] = _extract_protein_ids(df["Protein"])
        df["Representative protein"] = df["Protein reported by software"]
        df["Potential contaminant"] = _mark_contaminants(
            df["Protein"], self._contaminant_tag
        )
        df["Mapped Proteins"] = self._collect_mapped_proteins(df)

        if rename_columns:
            df = self._rename_columns(df, prefix_column_tags)
        if rewrite_modifications and rename_columns:
            df = self._add_peptide_modification_entries(df)
            df = self._add_modification_localization_string(df, prefix_column_tags)
        return df

    def import_psm_evidence(
        self,
        filename: str | None = None,
        rename_columns: bool = True,
        rewrite_modifications: bool = True,
    ) -> pd.DataFrame:
        """Concatenate all "psm.tsv" files and return a processed dataframe.

        Adds "Sample", "Protein reported by software", "Representative protein",
        "Potential contaminant", "Modified sequence", "Modifications", and
        "Modification localization string". "Potential contaminant" checks only the
        representative protein from "Protein", not mapped proteins. The existing
        "Mapped Proteins" column is rewritten to prepend the representative protein and
        separate IDs with ";", and is renamed to "Mapped proteins" when
        `rename_columns=True`.

        Args:
            filename: Allows specifying an alternative filename, otherwise the default
                filename is used.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            rewrite_modifications: If True, the peptide format in "Modified sequence" is
                changed according to the MsReport convention, and a "Modifications" is
                added to contains the amino acid position for all modifications.
                Requires 'rename_columns' to be true. Default True.

        Returns:
            A DataFrame containing the processed psm evidence tables. The rows are
            ordered by the names of the sample folders.

        Raises:
            ReaderInputError: If no sample folder contains the file.
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        if filename is None:
            filename = self.default_filenames["psm_evidence"]
        df = self._read_sample_tables(filename)
        required: list[str | tuple[str, ...]] = ["Protein", "Mapped Proteins"]
        if rewrite_modifications and rename_columns:
            for name in ["Peptide sequence", "Assigned Modifications"]:
                required.append(self._source_columns(name))
        require_columns(
            df.columns,
            required,
            table='FragPipe PSM tables of the samples ("psm.tsv")',
            source=f"'<sample>/{filename}' in '{self.data_directory}'",
        )

        df["Protein reported by software"] = _extract_protein_ids(df["Protein"])
        df["Representative protein"] = df["Protein reported by software"]
        df["Potential contaminant"] = _mark_contaminants(
            df["Protein"], self._contaminant_tag
        )
        df["Mapped Proteins"] = self._collect_mapped_proteins(df)

        if rename_columns:
            df = self._rename_columns(df, prefix_tag=True)
        if rewrite_modifications and rename_columns:
            mod_entries = _generate_modification_entries_from_assigned_modifications(
                df["Peptide sequence"], df["Assigned Modifications"]
            )
            df["Modified sequence"] = mod_entries["Modified sequence"]
            df["Modifications"] = mod_entries["Modifications"]
            df = self._add_modification_localization_string_to_psm_evidence(df)
        return df

    def _read_sample_tables(self, filename: str) -> pd.DataFrame:
        """Reads the file from each sample folder and concatenates the tables.

        The tables are ordered by the names of the sample folders, which are added as
        the column "Sample".
        """
        _, folders = _files.list_names(self.data_directory)
        tables = []
        for folder in folders:
            name = f"{folder}/{filename}"
            if _files.file_exists(self.data_directory, name):
                table = _files.read_table(self.data_directory, name)
                table["Sample"] = folder
                tables.append(table)
        if not tables:
            found = _files.format_names(folders) if folders else "no folders"
            hint = _files.zip_folder_hint(self.data_directory, folders)
            raise ReaderInputError(
                f"No '{filename}' files were found in the sample folders of "
                f"'{self.data_directory}'. This import reads one '{filename}' per "
                f"sample folder. Folders found: {found}.{hint}"
            )
        return pd.concat(tables, ignore_index=True)

    def _add_protein_entries(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds standardized protein entry columns to the data frame.

        Adds new columns to comply with the MsReport convention. "Protein reported by
        software" contains the protein ID extracted from the "Protein" column. "Leading
        proteins" contains the combined protein IDs extracted from the "Protein" and
        "Indistinguishable Proteins" columns, multiple entries are separated by ";".
        "Representative protein" contains the first entry from "Leading proteins".
        "Potential contaminant" contains Boolean values.

        Args:
            df: Dataframe containing a FragPipe result table.

        Returns:
            A copy of the input dataframe with updated columns.
        """
        leading_protein_entries = self._collect_leading_protein_entries(df)
        protein_entry_table = _process_protein_entries(
            leading_protein_entries, self._contaminant_tag
        )
        for key in protein_entry_table:
            df[key] = protein_entry_table[key]
        return df

    def _collect_mapped_proteins(self, df: pd.DataFrame) -> list[str]:
        """Generates a list of mapped proteins entries.

        This method extracts protein IDs from the 'Representative protein' and the
        'Mapped Proteins' column and combines them into a single string for each row,
        where multiple protein IDs are separated by semicolons.

        Args:
            df: DataFrame containing the 'Mapped Proteins' column.

        Returns:
            A list of mapped proteins entries.
        """
        mapped_proteins_entries = []
        for protein, mapped_protein_fp in zip(
            df["Representative protein"],
            df["Mapped Proteins"].astype(str).replace("nan", ""),
            strict=True,
        ):
            if mapped_protein_fp == "":
                mapped_proteins = [protein]
            else:
                additional_mapped_proteins = _extract_protein_ids(
                    mapped_protein_fp.split(", ")
                )
                mapped_proteins = [protein] + additional_mapped_proteins
            mapped_proteins_entries.append(";".join(mapped_proteins))
        return mapped_proteins_entries

    def _collect_leading_protein_entries(self, df: pd.DataFrame) -> list[list[str]]:
        """Generates a list of leading protein entries.

        Each entry in the list contains a list of all entries from the "Protein" and
        "Indistinguishable Proteins" columns.

        Can only be used for "combined_protein.tsv" and "protein.tsv" tables.

        Args:
            df: Dataframe containing a protein table.

        Returns:
            A list of the same length as the input dataframe. Each position contains a
            list of leading protein entries, which a minimum of one entry.
        """
        if self._sil:  # No "Indistinguishable Proteins" columns in 'SIL' data
            return [[p] for p in df["Protein"]]

        leading_protein_entries = []
        for protein_entry, indist_protein_entry in zip(
            df["Protein"],
            df["Indistinguishable Proteins"].fillna("").astype(str),
            strict=True,
        ):
            protein_entries = [protein_entry]
            if indist_protein_entry:
                for entry in indist_protein_entry.split(", "):
                    protein_entries.append(entry)
            leading_protein_entries.append(protein_entries)
        return leading_protein_entries

    def _add_peptide_modification_entries(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds standardized "Modified sequence" and "Modifications columns".

        "Modified sequence" entries contain modifications within square brackets.
        "Modification" entries are strings in the form of "position:modification_text",
        multiple modifications are joined by ";". An example for a modified sequence and
        a modification entry: "PEPT[Phospho]IDO[Oxidation]", "4:Phospho;7:Oxidation".

        Requires the columns "Peptide sequence" and "Modified sequence" from the
        software output.

        Args:
            df: Dataframe containing "Peptide sequence" and "Modified sequence" columns.

        Returns:
            A copy of the input dataframe with updated columns.
        """
        # TODO: not tested
        mod_sequences = (
            df["Modified sequence"]
            .str.replace("n[", "[", regex=False)
            .str.replace("c[", "[", regex=False)
        )
        mod_entries = _generate_modification_entries(
            df["Peptide sequence"], mod_sequences, "[", "]"
        )
        new_df = df.copy()
        new_df["Modified sequence"] = mod_entries["Modified sequence"]
        new_df["Modifications"] = mod_entries["Modifications"]
        return new_df

    def _add_modification_localization_string(
        self,
        df: pd.DataFrame,
        prefix_column_tag: bool,
    ) -> pd.DataFrame:
        """Adds modification localization string columns.

        Extracts localization probabilities from "Localization" or "SAMPLE Localization"
        columns, converts them into the standardized modification localization string
        format used by msreport, and adds new columns with the tag
        "Modification localization string". Probabilities are written in the format
        "Mod1@Site1:Probability1,Site2:Probability2;Mod2@Site3:Probability3",
        e.g. "15.9949@11:1.000;79.9663@3:0.200,4:0.800". Refer to
        `msreport.peptidoform.make_localization_string` for details.

        Args:
            df: Dataframe containing a "Localization" column.
            prefix_column_tag: If True, the "Modification localization string" tag is
                added in front of the sample name. If False, it is added afterwards.

        Returns:
            A copy of the input dataframe with updated columns.
        """
        new_df = df.copy()
        column_mapping = {}
        for column in msreport.helper.find_columns(new_df, "Localization"):
            if column == "Localization":
                new_column = "Modification localization string"
            else:
                sample = column.replace("Localization", "").strip()
                if prefix_column_tag:
                    new_column = f"Modification localization string {sample}"
                else:
                    new_column = f"{sample} Modification localization string"
            column_mapping[column] = new_column

        for localization_column, new_column in column_mapping.items():
            # FUTURE: Type should be checked and enforced during the import
            if not pd.api.types.is_string_dtype(new_df[localization_column].dtype):
                new_df[localization_column] = (
                    new_df[localization_column].astype(str).replace("nan", "")
                )

            localization_strings = []
            for localization in new_df[localization_column]:
                localization_probabilities = (
                    extract_fragpipe_localization_probabilities(localization)
                )
                localization_string = msreport.peptidoform.make_localization_string(
                    localization_probabilities
                )
                localization_strings.append(localization_string)
            new_df[new_column] = localization_strings
        return new_df

    def _add_modification_localization_string_to_psm_evidence(
        self, df: pd.DataFrame
    ) -> pd.DataFrame:
        """Adds a modification localization string column to a PSM evidence table.

        Extracts localization probabilities from all columns in the form
        f"{aa:modification}", converts them into the standardized modification
        localization string format used by msreport, and adds a new column
        "Modification localization string".

        Probabilities are written in the format
        "Mod1@Site1:Probability1,Site2:Probability2;Mod2@Site3:Probability3",
        e.g. "15.9949@11:1.000;79.9663@3:0.200,4:0.800". Refer to
        `msreport.peptidoform.make_localization_string` for details.

        Args:
            df: A dataframe containing PSM tables from FragPipe.

        Returns:
            A copy of the input dataframe with the added
            "Modification localization string" column.
        """
        new_df = df.copy()
        _search_tag = " Best Localization"
        mod_localization_columns = [
            c.removesuffix(_search_tag)
            for c in new_df.columns
            if c.endswith(_search_tag)
        ]
        if not mod_localization_columns:
            new_df["Modification localization string"] = ""
            return new_df

        localization_table = df[mod_localization_columns].astype(str).replace("nan", "")
        row_mod_probabilities: list[dict[str, dict[int, float]]] = [
            {} for i in range(df.shape[0])
        ]
        for mod_localization_column in mod_localization_columns:
            modification = mod_localization_column.split(":")[1]
            for modification_probabilities, probability_sequence in zip(
                row_mod_probabilities,
                localization_table[mod_localization_column],
                strict=True,
            ):
                if not probability_sequence:
                    continue
                _, probabilities = msreport.peptidoform.parse_modified_sequence(
                    probability_sequence, "(", ")"
                )
                modification_probabilities[modification] = {
                    site: float(probability) for site, probability in probabilities
                }

        localization_strings = []
        for localization_probabilities in row_mod_probabilities:
            localization_string = msreport.peptidoform.make_localization_string(
                localization_probabilities
            )
            localization_strings.append(localization_string)
        new_df["Modification localization string"] = localization_strings
        return new_df


class SpectronautReader(ResultReader):
    """Spectronaut result reader.

    Methods:
        import_proteins: Reads a LFQ protein report file and returns a processed
            dataframe, conforming to the MsReport naming convention.
        import_design: Reads a ConditionSetup file and returns a processed dataframe,
            containing the default columns of an MsReport experimental design table.

    Attributes:
        default_filetags: (class attribute) Look up of default file tags for the outputs
            generated by Spectronaut.
        sample_column_tags: (class attribute) Tags (column name substrings) that
            idenfity sample columns. Sample columns are those, for which one unique
            column is present per sample, for example intensity columns.
        column_mapping: (class attribute) Used to rename original column names from
            Spectronaut according to the MsReport naming convention.
        column_tag_mapping: (class attribute) Mapping of original sample column tags
            from Spectronaut to column tags according to the MsReport naming convention,
            used to replace column names containing the original column tag.
        protein_info_columns: (class attribute) List of columns that contain information
            specific to the leading protein.
        protein_info_tags: (class attribute) List of substrings present in columns that
            contain information specific to the leading protein.
        data_directory (str): Location of the folder containing Spectronaut result
            files.
        filetags (dict[str, str]): Look up of file tags used for matching files during
            the import of protein or other tables.
    """

    default_filetags: dict[str, str] = {
        "proteins": "report",
        "design": "conditionsetup",
    }
    protected_columns: list[str] = []
    column_mapping: dict[str, str] = {
        "R.FileName": "Filename",
        "R.Label": "Sample",
        "PG.Qvalue": "Protein qvalue",
        "PG.Cscore": "Protein cscore",
        "PG.NrOfStrippedSequencesIdentified (Experiment-wide)": "Total peptides",
        "PG.NrOfPrecursorsIdentified (Experiment-wide)": "Total ions",
        "PEP.StrippedSequence": "Peptide sequence",
        "PEP.AllOccurringProteinAccessions": "Mapped proteins",
        "EG.ModifiedSequence": "Modified sequence",
        "EG.CompensationVoltage": "Compensation voltage",
        "EG.Qvalue": "Qvalue",
        "EG.ApexRT": "Apex retention time",
        "EG.DatapointsPerPeak": "Datapoints per peak",
        "EG.FWHM": "FWHM",
        "EG.SignalToNoise": "Signal to noise",
        "FG.FragmentCount": "Fragment count",
        "FG.Charge": "Charge",
        "FG.MS1Quantity": "MS1 intensity",
        "FG.MS1RawQuantity": "MS1 raw intensity",
        "FG.MS2Quantity": "MS2 intensity",
        "FG.MS2RawQuantity": "MS2 raw intensity",
        "FG.MeasuredMz": "Observed m/z",
        "FG.TheoreticalMz": "Theoretical m/z",
        "FG.CalibratedMz": "Calibrated m/z",
    }
    sample_column_tags: list[str] = [
        ".PG.NrOfPrecursorsIdentified",
        ".PG.IBAQ",
        ".PG.Quantity",
        ".PG.NrOfPrecursorsUsedForQuantification",
        ".PG.NrOfStrippedSequencesUsedForQuantification",
    ]
    column_tag_mapping: OrderedDict[str, str] = OrderedDict(
        [
            (".PG.NrOfPrecursorsIdentified", " Ion count"),
            (".PG.IBAQ", " iBAQ intensity"),
            (".PG.Quantity", " Intensity"),
            (".PG.NrOfPrecursorsUsedForQuantification", " Quantified ion count"),
            (
                ".PG.NrOfStrippedSequencesUsedForQuantification",
                " Total quantified peptides",
            ),
            (".PEP.Quantity", " Intensity"),  # Ions
        ]
    )
    protein_info_columns: list[str] = [
        "PG.ProteinGroups",
        "PG.ProteinAccessions",
        "PG.Genes",
        "PG.Organisms",
        "PG.ProteinDescriptions",
        "PG.UniProtIds",
        "PG.ProteinNames",
        "PG.FastaHeaders",
        "PG.OrganismId",
        "PG.MolecularWeight",
    ]
    protein_info_tags: list[str] = []

    def __init__(self, directory: str, contaminant_tag: str = "contam_") -> None:
        """Initializes the SpectronautReader.

        Args:
            directory: Location of the Spectronaut result folder. Can also be a zip file
                (`'my.zip'`) or a folder inside a zip file
                (`'my.zip/project/spectronaut'`). Nested zip files, password-protected
                archives and other archive formats are not supported.
            contaminant_tag: Prefix of Protein ID entries to identify contaminants;
                default "contam_".

        Raises:
            FileNotFoundError: If `directory` or a folder inside a zip does not exist.
            NotADirectoryError: If `directory` is not a folder.
            ReaderInputError: If `directory` is an invalid zip file.
        """
        self._add_data_directory(directory)
        self.filetags: dict[str, str] = self.default_filetags.copy()
        self.filenames = {}
        self._contaminant_tag: str = contaminant_tag

    def import_design(
        self,
        filename: str | None = None,
        filetag: str | None = None,
        sort: bool = False,
    ) -> pd.DataFrame:
        """Reads a ConditionSetup file and returns an experimental design table.

        The following columns from the Spectronaut ConditionSetup file will be imported
        to the design table and renamed:
            Replicate -> Replicate
            Condition -> Experiment
            File Name -> Filename
            Run Label -> Run label

        In addition, a "Sample" is added containing values from the Experiment and
        Replicate columns, separated by an underscore.

        If neither filename nor filetag is specified, the default file tag
        "conditionsetup" is used to select a file from the data directory. If no file
        or multiple files match, an exception is thrown. The check for the presence of
        the file tag is not case sensitive.

        Args:
            filename: Optional, allows specifying a specific file that will be imported.
            filetag: Optional, can be used to select a file that contains the filetag as
                a substring, instead of specifying a filename.
            sort: If True, the design table is sorted by Experiment and Replicate;
                default False.

        Returns:
            A dataframe containing the processed design table.

        Raises:
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        filetag = self.filetags["design"] if filetag is None else filetag
        filename = self._select_file(
            filename, filetag, "Spectronaut ConditionSetup file"
        )
        df = self._read_file(filename)
        require_columns(
            df.columns,
            ["Condition", "Replicate", "File Name", "Run Label"],
            table="Spectronaut ConditionSetup file",
            source=f"'{filename}' in '{self.data_directory}'",
        )
        df["Sample"] = df["Condition"].astype(str) + "_" + df["Replicate"].astype(str)
        df = pd.DataFrame(
            {
                "Sample": df["Sample"].astype(str),
                "Replicate": df["Replicate"].astype(str),
                "Experiment": df["Condition"].astype(str),
                "Filename": df["File Name"].astype(str),
                "Run label": df["Run Label"].astype(str),
            }
        )
        if sort:
            df = df.sort_values(by=["Experiment", "Replicate"]).reset_index(drop=True)

        problematic_names = _find_problematic_sample_names(
            df["Run label"], self._sample_name_tags()
        )
        if problematic_names:
            names = ", ".join(repr(name) for name in problematic_names)
            warnings.warn(
                f"The run labels {names} are reserved words or contain a column tag "
                "of the Spectronaut tables (for example 'Intensity'). The columns of "
                "these runs get wrong names when a protein or peptide table is "
                "imported, or are not found by functions that select sample columns "
                "by tag. Rename the run labels in Spectronaut, or rename the columns "
                "of the imported table by hand.",
                UserWarning,
                stacklevel=2,
            )

        return df

    def import_proteins(
        self,
        filename: str | None = None,
        filetag: str | None = None,
        rename_columns: bool = True,
        prefix_column_tags: bool = True,
        drop_protein_info: bool = True,
    ) -> pd.DataFrame:
        """Reads a Spectronaut protein report file and returns a processed DataFrame.

        Adds four protein entry columns to comply with the MsReport convention:
        "Protein reported by software", "Leading proteins", "Representative protein",
        "Potential contaminant".

        "Protein reported by software" and "Representative protein" contain the first
        entry from the "PG.ProteinAccessions" column, and "Leading proteins" contains
        all entries from this column. Multiple leading protein entries are separated by
        ";".

        Several columns in the Spectronaut report file can contain information specific
        for the leading protein entry. If leading proteins will be re-sorted later, it
        is recommended to remove columns containing protein specific information by
        setting 'drop_protein_info=True'.

        Args:
            filename: Optional, allows specifying a specific file that will be imported.
            filetag: Optional, can be used to select a file that contains the filetag as
                a substring, instead of specifying a filename.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            prefix_column_tags: If True, column tags such as "Intensity" are added
                in front of the sample names, e.g. "Intensity sample_name". If False,
                column tags are added afterwards, e.g. "Sample_name Intensity"; default
                True.
            drop_protein_info: If True, columns containing protein specific information,
                such as "PG.ProteinGroups" or "PG.ProteinAccessions". See
                SpectronautReader.protein_info_columns and
                SpectronautReader.protein_info_tags for a full list of columns that will
                be removed. Default True.

        Returns:
            A dataframe containing the processed protein table.

        Raises:
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        filetag = self.filetags["proteins"] if filetag is None else filetag
        filename = self._select_file(filename, filetag, "Spectronaut protein report")
        df = self._read_file(filename)
        df = self._tidy_up_sample_columns(df)
        require_columns(
            df.columns,
            ["PG.ProteinAccessions"],
            table="Spectronaut protein report",
            source=f"'{filename}' in '{self.data_directory}'",
        )
        self._warn_if_no_sample_columns(df.columns, filename)
        df = self._add_protein_entries(df)
        if drop_protein_info:
            df = self._drop_columns(df, self.protein_info_columns)
            for tag in self.protein_info_tags:
                df = self._drop_columns_by_tag(df, tag)
        if rename_columns:
            df = self._rename_columns(df, prefix_column_tags)
        return df

    def import_peptides(
        self,
        filename: str | None = None,
        filetag: str | None = None,
        rename_columns: bool = True,
        prefix_column_tags: bool = True,
    ) -> pd.DataFrame:
        """Reads a Spectronaut peptide report file and returns a processed DataFrame.

        Uses and renames the following Spectronaut report columns:
        PG.ProteinAccessions, PEP.Quantity, PEP.StrippedSequence, and
        PEP.AllOccurringProteinAccessions

        Adds four protein entry columns to comply with the MsReport convention:
        "Protein reported by software", "Leading proteins", "Representative protein",
        "Potential contaminant".

        "Protein reported by software" and "Representative protein" contain the first
        entry from the "PG.ProteinAccessions" column, and "Leading proteins" contains
        all entries from this column. Multiple leading protein entries are separated by
        ";".

        Args:
            filename: Optional, allows specifying a specific file that will be imported.
            filetag: Optional, can be used to select a file that contains the filetag as
                a substring, instead of specifying a filename.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            prefix_column_tags: If True, column tags such as "Intensity" are added
                in front of the sample names, e.g. "Intensity sample_name". If False,
                column tags are added afterwards, e.g. "Sample_name Intensity"; default
                True.

        Returns:
            A dataframe containing the processed protein table.

        Raises:
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        filename = self._select_file(filename, filetag, "Spectronaut peptide report")
        df = self._read_file(filename)
        df = self._tidy_up_sample_columns(df)
        require_columns(
            df.columns,
            ["PG.ProteinAccessions"],
            table="Spectronaut peptide report",
            source=f"'{filename}' in '{self.data_directory}'",
        )
        self._warn_if_no_sample_columns(df.columns, filename)
        df = self._add_protein_entries(df)
        if rename_columns:
            df = self._rename_columns(df, prefix_column_tags)
        return df

    def import_ions(self) -> None:
        raise NotImplementedError

    def import_ion_evidence(
        self,
        filename: str | None = None,
        filetag: str | None = None,
        rename_columns: bool = True,
        rewrite_modifications: bool = True,
    ) -> pd.DataFrame:
        """Reads an ion evidence file (long format) and returns a processed dataframe.

        Adds new columns to comply with the MsReport convention. "Protein reported
        by software" and "Representative protein", both contain the first entry from
        "PG.ProteinAccessions". "Ion ID" contains unique entries for each ion, which are
        generated by concatenating the "Modified sequence" and "Charge" columns, and if
        present, the "Compensation voltage" column.

        "Modified sequence" entries contain modifications within square brackets.
        "Modification" entries are strings in the form of "position:modification_tag",
        multiple modifications are joined by ";". An example for a modified sequence and
        a modification entry: "PEPT[Phospho]IDO[Oxidation]", "4:Phospho;7:Oxidation".

        "Modification localization string" contains localization probabilities in the
        format "Mod1@Site1:Probability1,Site2:Probability2;Mod2@Site3:Probability3",
        e.g. "15.9949@11:1.000;79.9663@3:0.200,4:0.800". Refer to
        `msreport.peptidoform.make_localization_string` for details.

        Args:
            filename: Optional, allows specifying a specific file that will be imported.
            filetag: Optional, can be used to select a file that contains the filetag as
                a substring, instead of specifying a filename.
            rename_columns: If True, columns are renamed according to the MsReport
                convention; default True.
            rewrite_modifications: If True, the peptide format in "Modified sequence" is
                changed according to the MsReport convention, and a "Modifications" is
                added to contains the amino acid position for all modifications.
                Requires 'rename_columns' to be true. Default True.

        Returns:
            A dataframe containing the processed ion table.

        Raises:
            MissingColumnsError: If the table lacks a column that is needed for the
                import.
        """
        filename = self._select_file(filename, filetag, "Spectronaut precursor report")
        df = self._read_file(filename)
        df = self._tidy_up_sample_columns(df)
        required: list[str | tuple[str, ...]] = ["PG.ProteinAccessions"]
        if rewrite_modifications and rename_columns:
            for name in ["Peptide sequence", "Modified sequence", "Charge"]:
                required.append(self._source_columns(name))
        require_columns(
            df.columns,
            required,
            table="Spectronaut precursor report",
            source=f"'{filename}' in '{self.data_directory}'",
        )
        df = self._add_protein_entries(df)
        if rename_columns:
            df = self._rename_columns(df, True)
        if rewrite_modifications and rename_columns:
            df = self._add_peptide_modification_entries(df)
            df = self._add_modification_localization_string(df)
            df["Ion ID"] = df["Modified sequence"] + "_c" + df["Charge"].astype(str)
            if "Compensation voltage" in df.columns:
                _cv = df["Compensation voltage"].astype(str)
                df["Ion ID"] = df["Ion ID"] + "_cv" + _cv

        return df

    def _select_file(
        self, filename: str | None, filetag: str | None, description: str
    ) -> str:
        """Returns the name of the report file selected by its name or by a tag."""
        return _files.find_file(
            self.data_directory,
            filename=filename,
            filetag=filetag,
            extensions=["xls", "tsv", "csv"],
            description=description,
        )

    def _tidy_up_sample_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Removes leading brackets, such as "[1]", from columns."""
        tidy_df = df.copy()
        tidy_df.columns = tidy_df.columns.str.replace(r"^\[[0-9]+\] ", "", regex=True)
        return tidy_df

    def _add_protein_entries(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds standardized protein entry columns to the data frame.

        Adds new columns to comply with the MsReport convention. "Protein reported by
        software" and "Representative protein" contain the first protein ID extracted
        from the "PG.ProteinAccessions" column. "Leading proteins" contains all entries
        from "PG.ProteinAccessions", separated by ";". "Potential contaminant" contains
        Boolean values.

        Args:
            df: Dataframe containing a Spectronaut result table.

        Returns:
            A copy of the input dataframe with updated columns.
        """
        leading_protein_entries = self._collect_leading_protein_entries(df)
        protein_entry_table = _process_protein_entries(
            leading_protein_entries, self._contaminant_tag
        )
        for key in protein_entry_table:
            df[key] = protein_entry_table[key]
        return df

    def _collect_leading_protein_entries(self, df: pd.DataFrame) -> list[list[str]]:
        """Generates a list of leading protein entries.

        Each entry in the list contains a list of protein entries extracted by splitting
        the values from the "PG.ProteinAccessions" column on ";".

        Args:
            df: Dataframe containing a protein table.

        Returns:
            A list of the same length as the input dataframe. Each position contains a
            list of leading protein entries, which a minimum of one entry.
        """
        leading_protein_entries = df["PG.ProteinAccessions"].str.split(";").tolist()
        return leading_protein_entries

    def _add_peptide_modification_entries(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds standardized "Modified sequence" and "Modifications" columns.

        "Modified sequence" entries contain modifications within square brackets.
        "Modifications" entries are strings in the form of "position:modification_text",
        multiple modifications are joined by ";". An example for a modified sequence and
        a modification entry: "PEPT[Phospho]IDO[Oxidation]", "4:Phospho;7:Oxidation".

        Requires the columns "Peptide sequence" and "Modified sequence" from the
        software output.

        Args:
            df: Dataframe containing "Peptide sequence" and "Modified sequence" columns.

        Returns:
            A copy of the input dataframe with updated columns.
        """
        # TODO: not tested
        mod_sequences = df["Modified sequence"].str[1:-1]  # Remove sourrounding "_"
        mod_entries = _generate_modification_entries(
            df["Peptide sequence"], mod_sequences, "[", "]"
        )
        new_df = df.copy()
        new_df["Modified sequence"] = mod_entries["Modified sequence"]
        new_df["Modifications"] = mod_entries["Modifications"]
        return new_df

    def _add_modification_localization_string(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds modification localization string columns.

        Extracts localization probabilities from the "EG.PTMLocalizationProbabilities"
        column, converts them into the standardized modification localization string
        format used by msreport, and adds new column "Modification localization string".

        Probabilities are written in the format
        "Mod1@Site1:Probability1,Site2:Probability2;Mod2@Site3:Probability3",
        e.g. "15.9949@11:1.000;79.9663@3:0.200,4:0.800". Refer to
        `msreport.peptidoform.make_localization_string` for details.

        Args:
            df: Dataframe containing a "EG.PTMLocalizationProbabilities" column.

        Returns:
            A copy of the input dataframe with the added column
            "Modification localization string".
        """
        # TODO: not tested
        new_df = df.copy()
        column_name = "EG.PTMLocalizationProbabilities"
        if column_name not in new_df.columns:
            warnings.warn(
                f"The Spectronaut report has no column '{column_name}'. "
                "The column 'Modification localization string' is empty, so no site "
                "localization probabilities are available. Add the column to the "
                "Spectronaut report schema if you need them.",
                UserWarning,
                stacklevel=3,
            )
            new_df["Modification localization string"] = ""
            return new_df

        localization_strings = []
        for localization_entry in new_df[column_name]:
            # Local fix until text columns are read as text at import time.
            if not isinstance(localization_entry, str) or localization_entry == "":
                localization_strings.append("")
                continue

            localization_probabilities = extract_spectronaut_localization_probabilities(
                localization_entry
            )
            localization_string = msreport.peptidoform.make_localization_string(
                localization_probabilities
            )
            localization_strings.append(localization_string)
        new_df["Modification localization string"] = localization_strings
        return new_df


def extract_sample_names(df: pd.DataFrame, tag: str) -> list[str]:
    """Extracts sample names from columns containing the 'tag' substring.

    Sample names are extracted from column names containing the 'tag' string, by
    splitting the column name with the 'tag', and removing all trailing and leading
    white spaces from the resulting strings.

    Args:
        df: Column names from this dataframe are used for extracting sample names.
        tag: Column names containing the 'tag' are selected for extracting sample names.

    Returns:
        A list of sample names.
    """
    columns = helper.find_columns(df, tag)
    sample_names = _find_remaining_substrings(columns, tag)
    return sample_names


def _rearrange_column_tag(df: pd.DataFrame, tag: str, prefix: bool) -> pd.DataFrame:
    """Moves the column 'tag' to the beginning or end of each column name.

    Args:
        df: Rearrange columns in this dataframe.
        tag: A substring that when found in column names should be moved to the
            beginning or end of the column name.
        prefix: If true, the tag string is moved to the beginning of the new column
            names, else to the end.
    """
    old_columns = helper.find_columns(df, tag)
    new_columns = []
    for column_name in old_columns:
        column_name = column_name.replace(tag, "").strip()
        if prefix:
            new_column_name = " ".join([tag, column_name]).strip()
        else:
            new_column_name = " ".join([column_name, tag]).strip()
        new_columns.append(new_column_name)
    column_lookup = dict(zip(old_columns, new_columns, strict=True))
    df = df.rename(columns=column_lookup, inplace=False)
    return df


def _find_remaining_substrings(strings: list[str], split_with: str) -> list[str]:
    """Finds the remaining part from several strings after splitting."""
    substrings = []
    for string in strings:
        substrings.extend([s.strip() for s in string.split(split_with)])
    # Remove empty entries
    substrings = sorted(set(filter(None, substrings)))
    return substrings


def _process_protein_entries(
    leading_protein_entries: list[list[str]],
    contaminant_tag: str,
) -> pd.DataFrame:
    """Returns a dataframe containing standardized protein entry columns.

    For each entry of 'leading_protein_entries', a list of protein IDs is extracted. The
    first entry of the protein IDs is added to the "Protein reported by software"
    column. Multiple protein IDs are joined with ";" and added to the "Leading proteins"
    column. The first protein ID from the "Leading proteins" entry is added to the
    "Representative protein" column. If the "Representative protein" protein ID contains
    the 'contaminant_tag' then True is added to the "Potential contaminant" column,
    otherwise False is added.

    Args:
        leading_protein_entries: A list containing lists of leading protein entries.
        contaminant_tag: String used to identify potential contaminants.

    Returns:
        A dataframe containing the columns "Protein reported by software",
        "Leading proteins", "Representative protein", and "Potential contaminant".
    """
    new_entries: dict[str, list[str | bool]] = {
        "Protein reported by software": [],
        "Representative protein": [],
        "Potential contaminant": [],
        "Leading proteins": [],
        "Leading potential contaminants": [],
    }

    for leading_proteins in leading_protein_entries:
        protein_ids = _extract_protein_ids(leading_proteins)
        potential_contaminants = _mark_contaminants(leading_proteins, contaminant_tag)

        new_entries["Protein reported by software"].append(protein_ids[0])
        new_entries["Representative protein"].append(protein_ids[0])
        new_entries["Potential contaminant"].append(potential_contaminants[0])
        new_entries["Leading proteins"].append(";".join(protein_ids))
        new_entries["Leading potential contaminants"].append(
            ";".join(map(str, potential_contaminants))
        )

    table = pd.DataFrame(new_entries)
    return table


def _generate_modification_entries(
    sequences: Iterable[str],
    modified_sequences: Iterable[str],
    tag_start: str,
    tag_close: str,
) -> dict[str, list]:
    """Creates standardized "Modified sequence" and "Modifications" values.

    Uses 'tag_start' and 'tag_close' for extracting modifications and their positions
    from 'modified_sequences' entries. The extracted modifications are then used
    together with the 'sequences' entries to generate modified sequences according to
    the MsReport convention, where each modification is surrounded by square brackets.

    Requires that modifications in the 'modified_sequences' entries are surrounded by
    symbols such as "()" or "[]".

    Args:
        sequences: A list of plain amino acid sequences.
        modified_sequences: A list of modified amino acid sequences.
        tag_start: String indicating the beginning of a modification in
            'modified_sequences' entries.
        tag_close: String indicating the ending of a modification in
            'modified_sequences' entries.

    Returns:
        A dictionary containing a "Modified sequence" list and a "Modifications" list.
        "Modified sequence" entries contain modifications within square brackets.
        "Modification" entries are strings in the form of "position:modification_text",
        multiple modifications are joined by ";". An example for a modified sequence and
        a modification entry: "PEPT[Phospho]IDO[Oxidation]", "4:Phospho;7:Oxidation".
    """
    # TODO: not tested
    modified_sequence_entries = []
    modification_entries = []
    for sequence, modified_sequence in zip(sequences, modified_sequences, strict=True):
        modifications = helper.extract_modifications(
            modified_sequence, tag_start, tag_close
        )
        modified_sequence = helper.modify_peptide(sequence, modifications)
        modification_entry = ";".join([f"{pos}:{mod}" for pos, mod in modifications])
        modified_sequence_entries.append(modified_sequence)
        modification_entries.append(modification_entry)
    entries = {
        "Modified sequence": modified_sequence_entries,
        "Modifications": modification_entries,
    }
    return entries


def _generate_modification_entries_from_assigned_modifications(
    sequences: Iterable[str],
    assigned_modifications: Iterable[str],
) -> dict[str, list[str]]:
    modified_sequence_entries = []
    modification_entries = []
    for sequence, modifications_entry in zip(
        sequences, assigned_modifications, strict=True
    ):
        modifications = _extract_fragpipe_assigned_modifications(
            modifications_entry, sequence
        )
        modified_sequence = helper.modify_peptide(sequence, modifications)
        modification_entry = ";".join([f"{pos}:{mod}" for pos, mod in modifications])
        modified_sequence_entries.append(modified_sequence)
        modification_entries.append(modification_entry)

    entries = {
        "Modified sequence": modified_sequence_entries,
        "Modifications": modification_entries,
    }
    return entries


def _extract_fragpipe_assigned_modifications(
    modifications_entry: str,
    sequence: str,
) -> list[tuple[int, str]]:
    """Extracts modifications from a FragPipe "Modifications" entry.

    Example for a modification entry: "N-term(42.0106),8C(57.0215)"

    Returns:
        A list of tuples, where each tuple contains the position of the modification and
        the modification text. The position is one-indexed, meaning that the first amino
        acid position is 1. N-term and C-term are represented as 0 and len(sequence)
        respectively.
    """
    if modifications_entry == "":
        return []
    modifications = []
    for mod_entry in modifications_entry.split(","):
        position_entry, modification = mod_entry.split(")")[0].split("(")
        if position_entry == "N-term":
            position = 0
        elif position_entry == "C-term":
            position = len(sequence)
        else:
            position = int(position_entry[:-1])
        modifications.append((position, modification))
    return modifications


def extract_maxquant_localization_probabilities(
    localization_entry: str,
) -> dict[int, float]:
    """Extract localization probabilites from a MaxQuant "Probabilities" entry.

    Args:
        localization_entry: Entry from the "Probabilities" columns of a MaxQuant
            msms.txt, evidence.txt or Sites.txt table.

    Returns:
        A dictionary of {position: probability} mappings. Positions are one-indexed,
        which means that the first amino acid position is 1.

    Example:
    >>> extract_maxquant_localization_probabilities("IRT(0.989)AMNS(0.011)IER")
    {3: 0.989, 7: 0.011}
    """
    _, probabilities = msreport.peptidoform.parse_modified_sequence(
        localization_entry, "(", ")"
    )
    site_probabilities = {
        site: float(probability) for site, probability in probabilities
    }
    return site_probabilities


def extract_fragpipe_localization_probabilities(localization_entry: str) -> dict:
    """Extract localization probabilites from a FragPipe "Localization" entry.

    Args:
        localization_entry: Entry from the "Localization" column of a FragPipe
            ions.tsv or combined_ions.tsv table.

    Returns:
        A dictionary of modifications containing a dictionary of {position: probability}
        mappings. Positions are one-indexed, which means that the first amino acid
        position is 1.

    Example:
    >>> extract_fragpipe_localization_probabilities(
    ...     "M:15.9949@FIM(1.000)TPTLK;STY:79.9663@FIMT(0.334)PT(0.666)LK;"
    ... )
    {'15.9949': {3: 1.0}, '79.9663': {4: 0.334, 6: 0.666}}
    """
    modification_probabilities: dict[str, dict[int, float]] = {}
    for modification_entry in filter(None, localization_entry.split(";")):
        specified_modification, probability_sequence = modification_entry.split("@")
        _, modification = specified_modification.split(":")
        _, probabilities = msreport.peptidoform.parse_modified_sequence(
            probability_sequence, "(", ")"
        )
        if modification not in modification_probabilities:
            modification_probabilities[modification] = {}
        modification_probabilities[modification].update(
            {site: float(probability) for site, probability in probabilities}
        )
    return modification_probabilities


def extract_spectronaut_localization_probabilities(localization_entry: str) -> dict:
    """Extract localization probabilites from a Spectronaut localization entry.

    Args:
        localization_entry: Entry from the "EG.PTMLocalizationProbabilities" column of a
            spectronaut elution group (EG) output table.

    Returns:
        A dictionary of modifications containing a dictionary of {position: probability}
        mappings. Positions are one-indexed, which means that the first amino acid
        position is 1.

    Example:
    >>> extract_spectronaut_localization_probabilities(
    ...     "_HM[Oxidation (M): 100%]S[Phospho (STY): 45.5%]GS[Phospho (STY): 54.5%]PG_"
    ... )
    {'Oxidation (M)': {2: 1.0}, 'Phospho (STY)': {3: 0.455, 5: 0.545}}
    """
    modification_probabilities: dict[str, dict[int, float]] = {}
    localization_entry = localization_entry.strip("_")
    _, raw_probability_entries = msreport.peptidoform.parse_modified_sequence(
        localization_entry, "[", "]"
    )

    for site, mod_probability_entry in raw_probability_entries:
        modification, probability_entry = mod_probability_entry.split(": ")
        if modification not in modification_probabilities:
            modification_probabilities[modification] = {}
        probability = float(probability_entry.replace("%", "")) / 100.0
        modification_probabilities[modification][site] = probability
    return modification_probabilities


def _extract_protein_ids(entries: Iterable[str]) -> list[str]:
    """Returns a list of protein IDs, extracted from protein entries.

    If a protein entry contains two "|" it is considered a FASTA header and the string
    between the first two "|" is extracted as the protein ID. Otherwise the entry is
    directly used as a protein ID.

    Args:
        entries: A list of protein entries.

    Returns:
        A list of protein IDs
    """
    # not tested #
    protein_ids = []
    for protein_entry in entries:
        if protein_entry.count("|") >= 2:
            protein_id = protein_entry.split("|")[1]
        else:
            protein_id = protein_entry
        protein_ids.append(protein_id)
    return protein_ids


def _mark_contaminants(entries: Iterable[str], tag: str) -> list[bool]:
    """Returns a list of booleans, True for each entry that contains the tag.

    Args:
        entries: List of protein entries.
        tag: String used to identify potential contaminants.

    Returns:
        A list of booleans with the same length as 'entries'.
    """
    # TODO: not tested #
    return [True if tag in entry else False for entry in entries]


def _find_problematic_sample_names(
    sample_names: Iterable[str], tags: Iterable[str]
) -> list[str]:
    tag_list = list(tags)
    colliding_suffixes = tuple(
        dict.fromkeys(
            long.removesuffix(f" {short}")
            for long in tag_list
            for short in tag_list
            if long.endswith(f" {short}")
        )
    )
    problematic: list[str] = []
    seen: set[str] = set()
    for name in sample_names:
        if not isinstance(name, str) or name in seen:
            continue
        is_reserved = name.lower() in {"total", "combined"}
        has_tag = any(tag in name for tag in tag_list)
        collides_with_tag = bool(colliding_suffixes) and name.endswith(
            colliding_suffixes
        )
        if is_reserved or has_tag or collides_with_tag:
            problematic.append(name)
            seen.add(name)
    return problematic


def _normalize_bioreplicate(value: str) -> str:
    if value.isascii() and value.isdigit():
        return str(int(value))
    return value
