# Changelog

## [0.0.36] - 2026-12-23

Reader package refactor, zip input, clearer import errors and fixes

### Added
- Added documentation pages for importing results (`docs/importing-results.md`) and for the standardized tables (`docs/standardized-tables.md`).
- `reader.MaxQuantReader`, `reader.FragPipeReader` and `reader.SpectronautReader` can now read results directly from a zip file (for example `'my.zip'` or `'my.zip/project/fragpipe'`) without extracting it. Nested zip files, password-protected archives and other archive formats are not supported.
- `reader.FragPipeReader.import_peptides`, `import_ions`, `import_ion_evidence` and `import_psm_evidence` now include a boolean `"Potential contaminant"` column directly after `"Representative protein"`, derived from the raw `"Protein"` entries.

### Changed
- `reader.MaxQuantReader`, `reader.FragPipeReader` and `reader.SpectronautReader` now check the result path when they are created instead of at the first import, so a missing folder, a missing folder inside a zip file, a file path or an invalid zip file fails immediately. The folder must therefore exist before the reader is created, also if only absolute file paths are passed to the import methods. Passing `""` stays valid and refers to the current folder. A result path that is a file now raises `NotADirectoryError` (previously some imports raised `FileNotFoundError`).
- Errors for missing or ambiguous result files now name the folder, what was looked for and which files or sample folders were found. The new `errors.ReaderInputError` is a `ValueError` and replaces it for ambiguous or unspecified files, for a FragPipe manifest with a wrong number of columns, and when no sample folder contains the "ion.tsv" or "psm.tsv" files.
- Importing a table that lacks a needed column, for example a table of the wrong program or report type, now raises the new `errors.MissingColumnsError` that names the file, the missing columns and the first columns found. It is a `ReaderInputError` and also a `KeyError`, so code that catches the previous `KeyError` keeps working.
- `reader.FragPipeReader.import_manifest`, `import_experiment_annotation` and `reader.SpectronautReader.import_design` now emit a warning when sample names or run labels are reserved words or contain a column tag; for the two `FragPipeReader` methods, this also includes names that end with `Total`, `Unique` or `MaxLFQ` (such as `HeLa_Total` before `Spectral Count`), which collide with multi-word column tags. Imported tables are unchanged.
- Importing a wide protein, peptide or ion table now emits a warning when no column name contains a recognized quantity tag, listing all raw tags that were checked. Because the check matches any column containing a tag, total columns count as well, so a table that lost its per-sample columns but still has total columns with a tag gets no warning. Imported tables are unchanged.
- `ProteinsNotInFastaWarning` now reports how many protein IDs (total and unique) were missing from the FASTA database and lists only the first five unique IDs instead of all of them.
- `reader.MaxQuantReader(isobar=True)` now emits a `UserWarning` stating that the argument has no effect. Previously, it was silently ignored.

### Fixed
- Fixed `reader.FragPipeReader.import_manifest` turning numeric bioreplicates into floats (e.g. `"1.0"`, producing sample `"S_1.0"`) when other rows in the same manifest have empty bioreplicates. Manifest columns are now read as text so empty values and experiment names stay as written (e.g. `"001"` instead of `"1"`), and each whole-number bioreplicate is normalized on its own the way FragPipe writes it (e.g. `"01"` becomes `"1"`).
- Corrected docstrings and outdated comments in the `reader` module, including the FragPipe `"Potential contaminant"` note, `MaxQuantReader(isobar=...)`, `SpectronautReader.import_proteins(drop_protein_info=...)`, and in-place vs. copy behavior of the annotation functions.
- Comma-separated ".csv" files are now read with a comma delimiter instead of a tab, so `reader.SpectronautReader` can import comma-separated ".csv" reports while tab-separated ".csv" files keep working.
- The row order of `reader.FragPipeReader.import_ion_evidence` and `reader.FragPipeReader.import_psm_evidence` no longer depends on the file system; sample folders are always read in alphabetical order. Also, `"Sample"` is now the sample folder name even when `filename` contains a subfolder (for example `"sub/ion.tsv"`).
- Fixed `reader.add_protein_site_annotation` and `reader.add_protein_site_identifiers` silently annotating site `0` and negative sites from the end of the protein and failing on missing proteins or out-of-range sites. Both now warn; `add_protein_site_annotation` adds empty strings and `add_protein_site_identifiers` writes the position without the residue.
- Fixed `reader.SpectronautReader.import_ion_evidence` failing when `EG.PTMLocalizationProbabilities` is missing or contains empty/`NaN` entries (now warns and adds an empty `"Modification localization string"` column when the column is absent; empty entries give an empty string).
- Fixed `reader.FragPipeReader.import_experiment_annotation` failing with an `AttributeError` when all sample names are numeric; the `sample` column is now read as text.
- Changing `filenames` of a `reader.MaxQuantReader` or `filetags` of a `reader.SpectronautReader` no longer changes the defaults of all other readers of that class.
- Fixed `reader.FragPipeReader.import_psm_evidence` failing with a `KeyError` for localization columns whose name starts with one of the letters of `" Best Localization"` (for example `n:42.0106 Best Localization`).

### Internal
- Turned `msreport.reader` into a package with submodules `reader/_reader.py`, `reader/_annotate.py`, `reader/_files.py` and `reader/_columns.py`, re-exporting all 20 public names in `reader.__all__`. `__module__` is now `msreport.reader._reader` or `msreport.reader._annotate`, `from msreport.reader import *` no longer imports third-party modules such as `np` or `pd`, and private names are no longer exposed on `msreport.reader`.
- Added snapshot tests for the reader module (`tests/test_reader/test_snapshots.py`) with synthetic Spectronaut test fixtures, plus characterization tests for peptide position and protein site functions.
- All file access of the readers goes through one private module, `reader/_files.py`.

## [0.0.35] - 2026-12-21

Python 3.12, stricter input checks and project modernization

### Changed
- (!) `import_protein_database` now defaults to the `'uniprot_like'` header parser, matching `profasta` 0.2.0. The `'uniprot'` parser is now strict and rejects headers without `OS=` or with unknown, repeated, or invalid tags, so explicit `header_parser='uniprot'` calls can fail on headers that previously worked. Protein and gene names parsed with the default parser can also differ for non-standard headers. Malformed FASTA files rejected by `profasta` 0.2.0 (text before the first `>` other than `;` comments, or files that contain text but no FASTA entries) now raise `ValueError`.
- `import_protein_database` now accepts `os.PathLike[str]` paths and `profasta` parser classes or instances for `header_parser`.
- The placement of labels in `plot.sample_pca`, `plot.volcano_ma` and `plot.expression_comparison` can differ from previous versions, because of the switch to adjustText 1.x.

### Fixed
- Fix `export.to_amica` writing files that Amica rejects as an invalid format when sample or experiment names contain dashes. Dashes in the sample names, group names and column names of the exported files are now replaced with underscores.
- Mismatched inputs now raise a `ValueError` instead of being cut off: `analyze.apply_transformer` and `analyze.apply_category_transformer` when a sample has no column for the specified tag, and `helper.rename_mq_reporter_channels` when the number of channel names is wrong (previously an `AssertionError`).
- `impute.FixedValueImputer` now raises a `ValueError` that names the allowed values when it is created with an unknown `strategy` (previously an `UnboundLocalError` in `fit`).
- `peptidoform.Peptide`, `peptidoform.parse_modified_sequence` and `helper.extract_modifications` now raise a `ValueError` for a modified sequence with a closing symbol that has no matching opening symbol, for example `PEP]T[mod]IDE`. Previously, modifications were silently lost. The readers and the functions that extract localization probabilities also raise this error, because they use these functions.
- Fix `export.write_html_coverage_map` failing with an `UnboundLocalError` for a covered protein sequence with only one amino acid.
- `from msreport.helper import *` now imports all public helper functions; several were missing, for example `join_tables` and `mode`.

### Dependencies
- (!) Dropped Python 3.11 support, now requires Python 3.12 or higher.
- Raised the minimum dependency versions to pandas 2.1.1 and scikit-learn 1.3.1, the first releases that install on Python 3.12.
- Raised the minimum required version of profasta to 0.2.0.
- (!) Raised the minimum required version of adjustText to 1.3.0; versions below 1.0 are no longer supported.
- Removed the dependency on typing_extensions.

### Internal
- Move the package to the `src` layout and migrate the build backend from hatchling to uv_build.
- Replace the `dev`, `test` and `docs` extras with pinned `dev` and `docs` dependency groups, and update the uv lock file to current versions.
- Adopt a shared configuration for ruff, pytest and coverage, and add type checking with pyrefly.
- Replace the GitHub test workflow with a CI workflow that tests the built wheel on Linux, Windows and macOS and with the lowest supported dependency versions.
- Add a GitHub release workflow that publishes to PyPI and creates the GitHub release when a version tag is pushed.

## [0.0.34] - 2026-02-05

Hotfix: Multi-group LIMMA

### Fixed
- Fix `analysis.calculate_multi_group_limma` output columns to correctly include comparison pairs (e.g., "P-value exp1 vs exp2") instead of generic metric names.

## [0.0.33] - 2026-02-05

Enhanced Statistics

### Added
- Add `analysis.calculate_anova_limma`, `analysis.calculate_anova` and `analysis.calculate_multi_group_ttest` functions to complete the existing LIMMA statistics suite.
- (!) Allow custom `min_replicates` threshold for all LIMMA-based tests (two-group, multi-group, and ANOVA) to provide more flexibility in handling missing data. This replaces the previous hardcoded behaviour of ignoring all rows with any missing values.
- Add batch effect support to two-group limma analysis for feature parity with the multi-group limma analysis.
- Add sort argument to `reader.SpectronautReader.import_design`.

### Fixed
- Fix `make_expression_table` not respecting the temporary design.
- Fix `experiment_ratios` not respecting the temporary design.

### Changed
- (!) Renamed `analysis.two_group_comparison` to `analysis.calculate_two_group_comparison` to ensure consistent naming conventions.
- (!) `analysis.calculate_two_group_limma` and `analysis.calculate_multi_group_limma` no longer exclude rows with any missing values.

### Dependencies
- Dropped Python 3.10 support, now requires Python 3.11 or higher.
- Added Python 3.14 support.
- Bumped minimum required version of scipy to 1.16.0 and pandas to 2.0.0
- Pinned pandas to < 3.0.0 until migration is complete.
- Revisited and bumped up minimum required versions for all dependencies.

### Internal
- Migrate build backend to hatchling.
- Update GitHub actions to use astral uv for building and testing.
- Update uv lock file to use minimal supported versions for all dependencies.

## [0.0.32] - 2025-10-30

FragPipeReader PTM isobar support

### Added
- Extract modification localization probabilities when importing psm evidence tables with `reader.FragPipeReader.import_psm_evidence`.
- Added `reader.FragPipeReader.import_manifest` and `reader.FragPipeReader.import_experiment_annotation` methods for importing FragPipe manifest and experimental design tables (which holds the channel to sample mapping information for isobaric quantification).
- When calling the method `reader.FragPipeReader.import_design` in "isobar" mode, the experimental annotation table is imported. In default mode, the manifest file is imported as before.
- Added parameter to exclude all rows with missing values from `plot.expression_clustermap` and `plot.sample_pca`.

### Fixed
- Fixed and edge case that resulted in a different number of data points being plotted in `plot.volcano_ma` when some rows contained ratios but not p-values.

## [0.0.31] - 2025-08-01

Transformer and Normalizer update

### Added
- Add the `normalize.Log2Transformer` class
- Add the `normalize.SumNormalizer` class for normalizing with sample-wise summed intensities.
- Add function `analyze.apply_category_transformer` for applying a categorical transformer, such as a site-to-protein normalizer, to a `Qtable` instance.
- Add function `reader.add_protein_site_identifiers` to add well-formatted protein site identifiers to a table.
- Add processing of PTM related columns to `reader.SpectronautReader.import_ion_evidence`

### Fixed
- Handle edge cases when importing the FragPipe manifest file in `reader.FragPipeReader.import_design`, such as when the "Experiment" column is empty or no replicates have been specified.

## [0.0.30] - 2025-06-17

FragPipeReader updates

### Added
- Added `import_design` method to `reader.FragPipeReader` for importing experimental design tables from FragPipe manifest files.
- Added processing of the "Mapped Proteins" column in FragPipeReader for peptide, ion, and evidence tables.
- Introduced a `sil` (stable isotope label) mode to FragPipeReader, enabling support for stable isotope quantification workflows.

### Changed
- (!) The `id_column` argument is now mandatory when initializing a `Qtable` instance. This change enforces explicit definition of a unique identifier column.
- (!) The `design` argument is now mandatory when initializing a `Qtable` instance, ensuring that experimental design information is always provided.

### Fixed
- Fixed an error in `plot.experiment_ratios` when `Qtable.data` used a custom index (i.e., not the default integer range starting from 0).
- Fixed issues with `Qtable.load` and `Qtable.copy` to ensure the `id_column` attribute is correctly set and preserved.

### Dependencies
- Restricted the `rpy2` dependency to versions `<3.5.13` for Windows compatibility, as  `rpy2 > 3.5.12 < 3.6.0` caused build errors on Windows and `rpy2 >= 3.6.0` requires `sh` and `make`, which are not available on Windows by default.

## [0.0.29] - 2025-04-30

Optional R dependencies and Ion ID support

### Added
- Added `reader.FragPipeReader.import_psm_evidence()` to concatenate all PSM tables from a FragPipe result folder into a single table.
- Added a unique "Ion ID" column to ion and ion evidence tables from all supported tools (FragPipe, MaxQuant, Spectronaut), which is generated by concatenating "Modified sequence", "Charge", and optionally "Compensation voltage".
  - The "Ion ID" column is meant to be used as `id_column` when creating a `Qtable` instance.

### Dependencies
- Made the R interface optional by moving `rpy2` to optional dependencies
  - Install with `pip install msreport[R]` to enable statistical analysis with LIMMA
- Added optional `test` dependencies for running tests with GitHub actions
- Dropped Python 3.9 support, now requires Python 3.10+

### Internal
- Added automated testing via GitHub Actions
- Improved README structure, documentation of features, and installation instructions
- Added release dates to CHANGELOG entries

## [0.0.28] - 2025-04-25

Improved visual consistency of plots and Qtable QOL features

### Added
- Added a new plot function, `plot.sample_correlation`, to display a heatmap of pairwise sample correlations based on expression values.
- Added matplotlib rcParams style sheets to the `plot` module to ensure consistent styling across all plots.
  - The default active style sheet is "msreport-notebook", which is automatically applied to all plotting functions in the `plot` module using a context manager.
  - The new submodule `plot.style` manages the active style sheet and provides functions to set an active style sheet and provide overrides for individual rcParams.
- Added customization options to `plot.expression_clustermap`:
  - `remove_imputation`: Allows retaining imputed values instead of setting them to 0.
  - `mean_center`: Enables row-wise mean-centering of the data before creating the clustermap.
  - `cluster_samples`: Provides the option to disable sample clustering and use the sample order from the qtable design.
- Introduced `id_column` to the `Qtable` class to replace the hardcoded "Representative protein" column. This allows specifying a column in `qtable.data` that contains unique identifiers to enable compatibility with other data types, such as peptide tables.
  - The default value for `id_column` is set to "Representative protein" for backward compatibility.
  - Updated modules `analyze` and `plot` to access `qtable.id_column` instead of relying on the hardcoded "Representative protein" column.
- Added the context manager method `Qtable.temp_design` to temporarily use an alternative design table. This allows using a different design table for plotting or analysis without directly modifying the `Qtable` instance.

### Changed
- Cosmetic improvements to all plots.
  - Instead of globally applying seaborn styles in the plot functions, the "msreport-notebook" style sheet is now applied using a context manager, ensuring a consistent style and that the style is reset after plotting.
  - Added descriptive suptitles for better context.
  - Adjusted font sizes for consistency across plots.
  - Adjusted spine visibility and thickness for consistency.
  - Improved bar and scatter plot aesthetics by refining colors and outlines.
- Instead of raising an error when not enough samples or experiments are present in the design, the functions `plot.replicate_ratios`, `plot.experiment_ratios`, and `plot.sample_pca` now display an empty plot with a warning message.

### Fixed
- Improved robustness of all plots for long experiment or samples names that could lead to overlapping labels or shrinked subplot sizes.
- Ensure consistent plot layout and subplot sizes and spacing independent of the number of samples, experiments and subplots.
- Corrected the number of principal components in the "explained variance" plot of `plot.sample_pca` to be one less than the number of samples.

### Deprecated
- `plot.missing_values_vertical` is now deprecated and will be removed in a future release.
- The 'special_proteins' argument in `plot.volcano_ma` and `plot.expression_comparison` is now deprecated and will be removed in a future release. The argument is replaced by the 'special_entries' argument.

### Dependencies
- Added `pytest` as an optional development dependency.
- Added `mypy` as an optional development dependency.
- Excluded `rpy2` version 3.5.13 due to compatibility issues.

### Internal
- Applied code formatting, linting and import sorting with `ruff`.
- Fixed (most) wrong or missing type hints using `mypy`.
- Restructured `plot` module into submodules for better organization.

## [0.0.27] - 2024-11-22

PercentageScaler, minor features and fixes

### Added
- Added a new normalizer, `normalize.PercentageScaler`, which scales the data to transform the values to percentages of the sum of the values in each column. This is useful for calculating relative iBAQ values.
- Added `analyze.apply_transformer`, a universal function for applying fitted transformers (such as normalizers or imputers) to a qtable.
- Added the option to validate proteins based on total spectral counts by adding a `min_spectral_count` argument to the `analyze.validate_proteins` function.

### Fixed
- Fixed an issue in the `plot.volcano_ma` function that occured when plotting special proteins with missing values.
- Fixed a rare issue with the `mode` calculation function, which caused it to not return a local maximum instead of the global maximum.
- Improved error messages for `analyze.calculate_multi_group_limma`

## [0.0.26] - 2024-09-02

Minor fixes

### Changed
- `msreport.helper.table.find_sample_columns` now returns the list of sample columns in the same order as in the sample argument.

### Fixed

- Fixed issue of wrong column selection with `msreport.helper.table.find_sample_columns` when samples contain a substring of another sample name.

## [0.0.25] - 2024-07-24

Minor fixes

### Fixed

- Added missing x-label to the pvalue histogram.
- Fixed wrong y-label in volcano-ma plot.
- Fixed issue of wrong column renaming when calling `Qtable.make_sample_table` with `samples_as_columns=True` when the design contained sample names that are substrings of other sample names.
- Fixed faulty modification site probability extraction for peptides with multiple modifications from FragPipe results, which was caused by a change in the site localization format in FragPipe version 22.0

## [0.0.24] - 2024-02-16

Removed msreport_scripts and dependency updates

### Changed

- Replaced the FASTA parsing functionality from the `helper.temp` module with the `profasta` library.
- Added a `fasta` module which now contains the `import_protein_database` function, which previously was located in the `helper.temp` module.

### Removed

- Removed the `msreport_scripts` package, which is now an independent package.
- Removed the deprecated `helper.temp.importProteinDatabase` function.

### Dependencies

- Added minimal required versions for all package dependencies
- Removed the `xslxreport` as a dependency.
- Added `profasta` as a dependency.
- Set required version of `adjustText` < 1.0.0 to avoid breaking changes.

### Fixed

- Fixed non-breaking issues with seaborn version >= 0.13.0
- Fixed future warnings caused by using pandas >= 2.0.0 and >= 2.2.0

## [0.0.23] - 2023-10-19

iBAQ transformer and zscore scaler

### Added

- Added `analyze.create_ibaq_transformer` function that creates a `CategoricalNormalizer` object for converting protein intensity values to iBAQ values. The created normalizer can be passed to `analyze.normalize_expression_by_category` together with a `Qtable` to apply the iBAQ transformation on the expression values.
- Added a new normalizer, `normalize.ZscoreScaler`, to apply z-score transformation to a table. As other normalizer, it can be passed to `analyze.normalize_expression` to apply the normalization to the expression values in a `Qtable`.

## [0.0.22] - 2023-10-09

Isotope impurity correction

### Added

- Added a new module, `msreport.isobar`, which contains logic specific for datasets utilizing isobaric labeling for quantification.
- Added an `IsotopeImpurityCorrecter` transformer to the `isobar` module that can be used together with `analyze.normalize_expression` to perform reporter isotope impurity correction.
- Added an `import_ion_evidence` method to the `reader.SpectronautReader` for reading ion evidence files in long format. Note that modified sequence and modification localization probabilities are currently not processed.

## [0.0.21] - 2023-09-27

Generation of quantified protein sites table

### Added

- Added the `aggregate_ions_to_site_quant_table` function to the `msreport_scripts.aggregation` module. This function allows the generation of a quantiative protein sites table from a qtable containing quantitative ion or peptide data.
- Added a `CategoricalNormalizer` to the `normalize` module, which forms the basis for site to protein normalization.
- Added `create_site_to_protein_normalizer` and `normalize_expression_by_category` to the `analyze` module, which can be used to create a fitted site to protein normalizer from a protein containing qtable, and apply the normalization to a qtable containing ion, peptide or site data.

### Changed

- Added a `cluster_method` argument to `plot.expression_clustermap` that allows selecting the preferred linkage method to use for calculating clusters.
- Changed the default linkage method used in `plot.expression_clustermap` for calculating clusters from "median" to "average", which in some cases greatly improves the quality of the formed clusters.

### Fixed

- Fixed an issue in `msreport_scripts.excel_report.proteins.write_protein_report` that prevented config files outside of the xlsxreport appdata directory to be found when passing the `config` argument.
- Add missing "[-log10]" to the y-label of the `volcano_ma` plot
- Resolved an issue in the `import_design` method of `reader.SpectronautReader`. This problem occurred when the "Run Label" column of the Spectronaut ConditionSetup file contained only numeric values. Now `import_design` converts all columns to string.
- Resolved an issue in the `import_protein` method of `reader.FragPipeReader` that was caused by an empty "Indistinguishable Proteins" column in the "combined_protein.tsv" file.

## [0.0.20] - 2023-08-25

Minor fixes and tweaks

### Added

- Added an argument to `msreport_scripts.aggregation.aggregate_ions_to_site_id_table` that allows applying a site localization probability filter on the PSM level.

### Changed

- More robust renaming of columns when using `helper.rename_sample_columns`.

### Fixed

- Resolved an issue in the `import_design` method of `reader.SpectronautReader`. This problem occurred when the "Condition" column of the Spectronaut ConditionSetup file contained only numeric values.

## [0.0.19] - 2023-08-10

Spectral counts per sample for protein sites table

### Added

- The table created with `msreport_scripts.aggregation.aggregate_ions_to_site_id_table` now contains additional spectral counts columns for each sample.

### Changed

- During the import of tables with the `reader.MaxQuantReader` the "Experiment" column is now renamed to "Sample" to comply with the MsReport conventions.
- Renamed "Spectral count" to "Total spectral count" in the aggregated site id table.

## [0.0.18] - 2023-08-07

Identified protein sites table from MaxQuant

### Added

- Added two functions to the `helper` module that allow filtering of a dataframe based on partial matches of a string to column values, keeping or removing matched rows: `keep_rows_by_partial_match` and `remove_rows_by_partial_match`.
- Added a method to the `peptidoform.Peptide` class that allows calculation of the best isoform probability.

### Changed

- Added a "score_column" argument to the functions for generating the site id table in the `msreport_scripts.aggregation` module. Instead of using the columns "Probability" and "Expectation" from the FragPipe output, it is now required to specify the name of the column that is used to extract the best score for a given modified protein site. This change enables the creation of site id tables also from the results of other software, such as MaxQuant.
- Updated the `import_ion_evidence` method of the `reader.MaxQuantReader` to add a column containing standardized localization probabilities strings.
- Updated the `import_ions` method of the `reader.FragPipeReader` to add a column containing standardized localization probabilities strings.

### Fixed

- The "filename" argument was not used when calling the `import_ion_evidence` method of the `reader.MaxQuantReader`.

## [0.0.17] - 2023-07-27

Generation of identified protein sites table

### Added

- New module `msreport.peptidoform` for standardized processing of modified peptide information, including modification localization probabilities.
  - The `Peptide` class represents a modified peptide identified by mass spectrometry with convenience method for extracting modifications and localization probabilities and for generating a modified sequence string.
  - Contains functions to make and read a site localization probabilities string that represents all modifications and their localization probabilities of a peptide. The localization string is used to encode this information in a standardized string during the import of mass spectrometry analysis results from different software.
  - Contains functions to parse and write a modified peptide sequence.
- Added the `add_protein_site_annotation` function to the `reader` module, which adds two protein site annotation columns to a table containing protein sites. The column "Modified residue" contains single amino acid characters that correspond to the respective protein site; "Sequence window" contains protein sequence windows of eleven amino acids centered on the respective protein site.
- The new module `msreport_scripts.aggregation` will provide functions for the user friendly creation of aggregated tables, e.g. protein or a protein site tables, from tables of a lower abstraction level, such as ion or peptide tables.
  - Added `aggregate_ions_to_site_id_table` function that requires an ion evidence table and a target modification as input and creates an identified protein sites table by aggregation of the ion entries.

### Changed

- Updated the `import_ion_evidence` method of the `reader.FragPipeReader` to add a column containing standardized localization probabilities strings. 

## [0.0.16] - 2023-06-14

Minimal peptide import from Spectronaut

### Added
- Added a method for importing peptide tables to the `SpectronautReader`. Note that currently no processing of peptide entries is performed and the imported peptide table is mainly used for protein sequence coverage calculation.

## [0.0.15] - 2023-06-09

Improved html coverage map

### Changed

- Changed the output of the HTML page generated with `msreport.export.write_html_coverage_map`
  - The default displayed name now contains the protein name and protein ID.
  - The coverage map contains the percent of covered protein sequence.

### Fixed

- In some situations protein entries were not properly parsed when importing ion tables with `FragPipeReader.import_ions`
- Calling `msreport.export.write_html_coverage_map` caused an error when the covered regions started after the first row of the protein sequence was already written.

## [0.0.14] - 2023-04-28

Adding color

### Changed

- Changed the scatter point colors to cyan with red highlights in `msreport.plot.volcano_ma` and `msreport.plot.expression_comparison`.
- The `msreport.plot.expression_comparison` plots now always display strip plots for the left and right subplots, instead of mixing strip plots and swarm plots.
- Changed the interface of `msreport.export.write_html_coverage_map` to use a peptide table and a protein database to automatically extract the protein sequence from the FASTA file and covered regions from the identified peptides.
  - Note that this function is still experimental and the interface might be changed.
- Changed the appearance of the html coverage map:
  - Added amino acid position indicators to the beginning of each row.
  - Added underscores to highlighted position to improve visibility.
  - Changed the default font colors to increase the contrast.
- Added more detailed explanations to the docstrings of the plotting functions.

### Fixed

- Fixed an error when using `msreport.plot.replicate_ratios()` with only one experiment present in the design table.

## [0.0.13] - 2023-04-21

The export update

### Added

- New function `msreport.export.to_perseus_matrix` exports data from a qtable into a tsv file that can be imported into perseus and already contains column annotation types.
- `Qtable` got a `Qtable.save` and `Qtable.load` method, which allows exporting and importing a configured qtable instance. Saving a qtable generates three separate files, for the tabular data, the design table, and configuration information.
- Added a function to generate an html file containing a nicely formated protein coverage map. Using `msreport.export.write_html_coverage_map` allows specifying covered regions that will be indicated with a specific color, as well as individual protein positions that will be highlighted with a different color (which can be used for example to highlight modified sites).

### Fixed

- Fixed an issue of the exported amica table containing unequal numbers of samples for different intensity columns. The issue emerged when only a subset of the samples present in a protein table were used in the design, and thus as expression columns. In this case the amica table contained the full set of sample intensity columns, but only the subset of sample expression columns that were present in the design. Now, only sample intensity columns are exported for samples that are present in the design.

### Deprecated

- The `Qtable.to_tsv` method will be removed in the future, use `Qtable.save` insted.

## [0.0.12] - 2023-04-20

Methods for data aggregation and MaxLFQ

### Added

- New module `msreport.aggregate`, containing the submodules:
  - `pivot` for converting a table in long format to wide format.
  - `condense` provides various low-level functions to condense multiple rows into a single one, for example by summing up values, counting unique values, are summing up data by median ratio regression similar to the MaxLFQ algorithm.
  - `summarize` provides high-level functions to aggregate a table on unique entries and condense the row information in various ways. 
- New module `msreport.helper.maxlfq` that contains functions to perform the various steps required for aggregating a table with the MaxLFQ algorithm.
- Added `reader.FragPipeReader` method `import_ion_evidence` to read and concatenate all ion.tsv files from a FragPipe result folder.

### Fixed

- Mode calculation did now work with np.nan or when all values are identical.
- Replaced wrong "sklearn" library requirement with the correct one: "scikit-learn"

### Changed

- (!) Renamed `reader.MaxQuantReader` method `import_ions` to `import_ion_evidence`

### Deprecated

- Removed deprecated `msreport.helper.calc.solve_ratio_matrix`, which functionality is now contained in the `msreport.helper.maxlfq` module

## [0.0.11] - 2023-04-19

New imputation and normalization interface

### Added

- Added new module `msreport.imputer`, which includes a number of classes for various imputation strategies. To apply a particular imputation strategy, an `Imputer` object can be passed to `msreport.analyze.impute_missing_values()` together with a qtable.
- Added `msreport.imputer.FixedValueImputer`. The `FixedValueImputer` can be used with on of two different imputation strategies: either to replace missing values with a user defined fixed value (strategy="constant") or to replace missing values with a value that is smaller than the lowest observed value (strategy="below").
- Added `msreport.imputer.GaussianImputer`, which allows replacing missing values by drawing values from a gaussian distribution with specified mu and sigma.
- Added `msreport.imputer.PerseusImputer`, which is an implementation of the Perseus-style imputation. Missing values are replaced by drawing values from a gaussian distribution, which parameters are calculated using the standard deviation and median of the observed values.
- Added `msreport.helper.apply_intensity_cutoff()` function for replacing intensity values below a specified threshold with NaN.
- Made relevant msreport submodules available when importing `msreport`, so they don't need to be imported separately: `reader`, `normalize`, `impute`, `analyze`, `plot`, and `export`
- The `msreport.reader.SpectronautReader` can now also be accessed via `msreport.SpectronautReader`, similar as for the other reader classes.

### Changed

- (!) Changed the interface of `msreport.analyze.impute_missing_values()`. Instead of performing a Perseus-style imputation, `impute_missing_values()` now takes an `Imputer` object as input, which specifies the imputation strategy that is used to replace missing values. The new interface allows to add new imputation strategies by creating additional `Imputer` classes, without requiring additional changes to the `impute_missing_values()` interface.
- (!) Changed the interface of `msreport.analyze.normalize_expression()`. Instead of specifying the normalization method with a keyword `impute_missing_values()` now takes an `Normalizer` object as input, which specifies the normalization strategy that is used. The changed interface of `normalize_expression()` is identical to the new interface of `impute_missing_values()`.

### Fixed

- Added missing "Intensity" columns to amica tables exported from qtable.
- Fixed negative iBAQ intensities, which were caused by calculation of iBAQ intensities with negative iBAQ peptides. Negative or zero iBAQ peptides now results in iBAQ intensities being reported as NaN.
  - This also fixes the issue of all iBAQ intensities being zero when calling `add_ibaq_intensities` with `normlize=True` in the presence of negative iBAQ peptide entries.
- The scitkit learn requirement was wrongly specified as sklearn, and was now replaced with Replaced wrong "sklearn" requirement with "scikit-learn>=1.0.0"

## [0.0.10] - 2023-03-09

Fix annotated scatter plot issues

### Changed

- Added minimal version for seaborn library (>= 0.12.0)

### Fixed

- Error that might occur when using `plot.expression_comparison()` and for any suplot no special protein is specified for annotation.
- Add missing y-label in the expression comparison plot
- Annotation of wrong data points in scatter plots when using seaborn version < 0.12.0 

## [0.0.9] - 2023-02-24

SpectronautReader for LFQ protein reports

### Added
- A prototype reader for Spectronaut has been added. The `reader.SpectronautReader` class currently supports import of DIA LFQ protein reports and Spectronaut "ConditionSetup" files.
- Added `helper.rename_sample_columns()` for cautious renaming sample names that appear as substring of dataframe columns.
- Added `helper.import_protein_database()` to replace `helper.importProteinDatabase()`.
- Added `sort_by` argument to `msreport_scripts.proteins.write_protein_report()` which can be used to specify by which column the Excel table is sorted.

### Changed
- The "Replicate" column has been made mandatory in the `Qtable` experimental design.
- The "Raw files" column has been changed to "Filename" in the "Info" tab of the Excel report generated by `msreport_scripts.proteins.write_protein_report()`.

### Fixed

- The default `tag` parameter in `plot.sample_pca()` should have been "Expression" and not "Intensity".
- Unequal bar size in several plots when a different number of samples or experiments were plotted.
- X-axis boundaries in `plot.expression_comparison()` were displaced by adding special protein annotations.
- Error when using `plot.expression_comparison()` to plot data with no missing values. 

### Deprecated

- `helper.importProteinDatabase()` will be removed in the future.

## [0.0.8] - 2023-02-20

Analyze functions exclude invalid by default

### Added

- Added `exclude_invalid` parameter to `analyze.impute_missing_values()`.
- Added `analyze.calculate_multi_group_comparison()` for calculation of ratios and average expression for multiple pair wise experiment comparisons.

### Changed

- Default behavior of `analyze.impute_missing_values()` is now to impute missing values only for valid rows.
- Default behavior of `analyze.two_group_comparison()` is now to calculate values only for valid rows.

## [0.0.7] - 2023-02-06

More and better plots

### Added

- Added new plot `plot.pvalue_histogram()`.
- Added option to annotate and highlight special proteins in  `plot.expression_comparison()` by using the `special_proteins` argument.
- Added option to annotate and highlight special proteins in `plot.volcano_ma()` by using the `special_proteins` argument.
- Added option to specify which experiments are used in `plot.experiment_ratios()` by using the `experiments` argument.

### Changed

- Decreased the transparency of the density distributions in `plot.experiment_ratios()` and `plot.replicate_ratios()`.
- The first subplot from `plot.experiment_ratios()` now displays the number of data points used for generating the distribution as "n = xxxx".
- Overlapping replicate annotations in `plot.sample_pca()` are now automatically adjusted.
- Added the python package "adjustText" to the msreport requirements.
- Added missing docstring descriptions.
- Removed return value from `analyze.calculate_two_group_limma()`
- Switched from `setup.py` to `pyproject.toml` for specifying build instructions and package meta data.

### Fixes

- Fixed `plot.replicate_ratios()` displaying no or too few gridlines.
- Fixed `plot.contaminants()` y-axis label not being adjusted to the specified tag.
- Fixed wrong p-value calculation of multi group LIMMA when the sample order in `qtable.data` and `qtable.design` was different.
- Corrected wrong type hints for arguments and return values.
- Corrected docstring typos.

## [0.0.6] - 2023-01-27

Minor API changes, small extensions and bug fixes

### Added

- Qtable.data is now always initiliazed with a "Valid" column with all rows being True.
- `rinterface.package_version()` to return the version of an installed R package
- Add `plot.expression_clustermap()` for plotting sample expession values as a hierarchically-clustered heatmap.
- Added two additional arguments for `reader.add_protein_annotation()`
  - `molecular_weight` and `protein_name`

### Changed

- (!) Renamed MQReader to MaxQuantReader
- (!) Renamed FPReader to FragPipeReader
- The `rename_columns` argument in MaxQuantReader now renames additional columns:
  - "Intensity" to "Intensity combined"
  - "iBAQ" to "iBAQ intensity combined"
  - "Protein length" to "Molecular weight [kDA]"
- The `rename_columns` argument in FragPipeReader now renames additional columns:
  - "Description" to "Protein name"
  - "Gene" to "Gene name"
  - "Protein Length" to "Protein length"
  - "Entry Name" to "Protein entry name"
- Renamed the group comparison column tag "logFC" to "Ratio [log2]". This affects the output of the following functions:
  - `analyze.two_group_comparison()`
  - `analyze.calculate_multi_group_limma()`
  - `analyze.calculate_two_group_limma()`
- `reader.add_protein_annotation()` now returns -1 for missing "Protein length" and "iBAQ peptides" entries.
- "Total" and "Combined", and their lower case variants, are ignored as samples names when using `guess_design()`.
- When using `qtable.set_expression_by_tag()`, only sample names present in the design are considered. In addition.
- When setting expression columns for a qtable instance, the exact samples present in the design table must be present in the expression columns.
- Renamed outdated XlsxReport config file for LFQ protein reports from "qtable_proteins.yaml" to "msreport_lfq_protein.yaml"
- Removed maspy dependency

### Fixes

- Calling `reader.add_sequence_coverage()` with protein length as float instead of integer values does no longer raise an error.
- The replicate labels in `plot.replicate_ratios()` and `plot.sample_pca()` were previously extracted from sample names. Now they are read from the qtable.design.

## [0.0.5] - 2023-01-04

Overhaul sorting of leading proteins

- Reader module
  - Leading proteins are no longer sorted during the protein import. Protein sorting is now done by a dedicated function, `reader.sort_leading_proteins`.
  - Added `reader.sort_leading_proteins`, which allows sorting of leading proteins with four options: Alphanumeric sorting by protein ID, penalization of contaminants, promotion of special proteins, and sorting of protein entries by the database from which the entry originates.
  - Added `reader.add_protein_annotation`, which allows adding protein annotations from a protein database. Optional arguments allow to specify the added annotation columns.
  - Added `reader.add_leading_proteins_annotation`, which allows adding protein annotations for the "Leading proteins" column, i.e. multiple annotation per field, one for each protein ID. Uses the same syntax as `reader.add_protein_annotation` to specify the added annotation columns.

- Introduced breaking changes
  - Replaced `reader.add_protein_annotations` with `reader.add_protein_annotation`
  - `reader.add_peptide_positions`, now requires a protein database instead of a fasta path.

## [0.0.4] - 2022-11-18

Errors and Optional arguments

- Analyze module
  - Added several additional arguments to `impute_missing_values()`, which allow specifying a seed for the random number generator, performing imputation column wise or in total, specifying the median downshift and standard deviation width for calculation of the normal distribution parameters.

- Errors and warnings
  - Added the `errors` module, containing msreport specific errors and warning
  - Added warning to `reader.add_protein_annotations()` and  `reader.add_peptide_positions()` when proteins are absent from fasta files.
  - Added specific errors to the `analyze` and `normalize` modules.

- Normalize module
  - Normalizer classes got a `get_fits()` function to retrieve sample fits.

- Qtable module
  - Added indexing to the Qtable, which allows directly accessing and setting columns for qtable.data with [] by calling qtable[column_name].

- Reader module
  - Added arguments to `add_protein_annotations()` for specifying whether "Protein length" and "iBAQ peptides" should be added or not.

## [0.0.3] - 2022-11-02

Multi group limma and small extensions

- Reader module
  - Added function for converting peptide sites from the "Modifications" column to protein sites, and adding them to the "Protein modifications" column.

- Helper module
  - guess_design() now also extracts the replicate from sample names and returns a dataframe with the columns "Sample", "Experiment", "Replicate". If no experiment was extracted the sample name is used as experiment.

- Analyze module
  - Added function that allows calculating multi group differential expression analysis with limma and taking batch effects into account.

- Plot module
  - Specifying a different "pvalue_tag" in volcano_ma() now allows plotting of the "Adjusted p-value" instead of the "P-value".

- Qtable module
  - Added get_data() function to qtable, which returns a copy of qtable.data and allows exclusion of invalid values.

- Fixes
  - Parsing of incomplete or non-standard FASTA headers should be possible now.
  - Fixed inconsistent y-axis labelling of plots generated with plot.expression_comparison().
  - Fixed issue with exported amica tables being incompatible with amica.

## [0.0.2] - 2022-10-03

Extended plotting and import functionality

- Plot module
  - Plot for Comparing expression values between replicates of each experiments.
  - volcano_ma() now requires specifying the experiment pair that will be compared.

- Reader module
  - Added support for importing peptide tables to MQReader and FPReader
  - Added support for importing ion tables to MQReader and FPReader. Importing ion tables adds a "Modifications" column and changes entries in the "Modified sequence" column to comply with the MsReport conventions. 
  - Changed the behaviour of 'drop_decoy' and 'drop_idbysite' when importing files using the MQReader, which now also removes the "Reverse" and "Only identified by site" columns from the table.

- MsReport scripts
  - Added a benchmark plotting script that allows comparing ground truth data sets analyzed with different software, settings or methods.
  - Added a excel protein report script that uses the XlsxReport library to write a formatted excel protein report from a Qtable.

## [0.0.1] - 2022-09-27

initial release

- Initial unstable release of MsReport

- Reader module
  - Fully implemented import of protein tables from MaxQuant and FragPipe.
  - Partially implemented import of peptide and ion tables from FragPipe.
  - Update peptide table with protein start and end positions from a FASTA file.
  - Update protein table with protein annotations from a FASTA file.
  - Update protein table with sequence coverage, using information from a peptide table.
  - Update protein table with iBAQ intensities. 

- Qtable class
  - Allows retrieving information from the experimental design, like sample names associated with an experiment or the experiment associated with a sample name.
  - Allows setting a group of quantification columns to be used as expression columns which are then automatically used for subsequent analysis.
  - Generate a new dataframe, only containing the expression columns.
  - Export data to a tab separated file or to the clipboard.

- Analyze module
  - Analyze missing values and quantified replicates per experiment and in total.
  - Validate proteins according to the number of identified peptides and quantified replicates.
  - Normalize expression values between samples.
  - Impute missing expression values by sampling from a gaussian distribution.
  - Calculate mean experiment expression values.
  - Calculate log fold change and average expression values of two experiments.
  - Analyze differential expression between experiments by using LIMMA.

- Plot module
  - Display relative abundance of all contaminants per sample.
  - Analyze completeness of quantification per experiment.
  - Compare similarity of raw intensities between samples.
  - Compare similarity of expression values between all experiments.
  - Analyze sample similarity with a PCA plot.
  - Compare expression values between two experiments.
  - Compare two experiments with a volcano and MA plot.

- Export module
  - Generate a contaminant table.
  - Export data from a Qtable to the Amica input format. 

- Normalize module
  - Provides several normalizer classes that can be fitted with expression data from multiple samples and then be used to apply the fitting to quantitative data.
  - Fixed value normalizer with median or mode.
  - Value dependent normalizer with LOWESS.

- Rinterface module
  - Provides an interface to call R code from python and automatically install required packages from CRAN and Bioconductor.
  - Two experiment differential expression analysis by using LIMMA.