# Standardized tables

This page documents the columns, types, and naming rules of the pandas DataFrames returned by the readers in `msreport.reader` (`MaxQuantReader`, `FragPipeReader`, and `SpectronautReader`). It describes the output as it is today, including known inconsistencies, and covers only columns that a reader adds, renames, or computes (plus the software columns it relies on). All other columns of the source file are kept with their original names.

The types below are derived from the reader snapshot tests in `tests/testdata/snapshots/`. Note that the Spectronaut test files are synthetic, and the software versions of the MaxQuant and FragPipe test files are not recorded.

## Naming rules

Wide tables store one column per sample and quantity tag, named `"<Tag> <sample>"` when `prefix_column_tags=True` (the default) or `"<sample> <Tag>"` when `prefix_column_tags=False`. Long evidence tables have one row per sample and observation, with a `"Sample"` column.

| Standardized tag | Meaning | MaxQuant source tag | FragPipe source tag | Spectronaut source tag |
| --- | --- | --- | --- | --- |
| `Intensity` | Raw or summed intensity | `Intensity` | `Intensity` | `.PG.Quantity`, `.PEP.Quantity` |
| `LFQ intensity` | Normalized LFQ intensity | `LFQ intensity` | `MaxLFQ Intensity` | — |
| `iBAQ intensity` | iBAQ intensity | `iBAQ` | — | `.PG.IBAQ` |
| `Spectral count` | Spectral (MS/MS) count | `MS/MS count` | `Spectral Count` | — |
| `Unique spectral count` | Unique spectral count | — | `Unique Spectral Count` | — |
| `Total spectral count` | Total spectral count | — | `Total Spectral Count` | — |
| `Sequence coverage` | Sequence coverage (%) | `Sequence coverage` (keeps `[%]`, see Known inconsistencies) | — | — |
| `Ion count` | Number of identified precursors | — | — | `.PG.NrOfPrecursorsIdentified` |
| `Quantified ion count` | Number of precursors used for quantification (from tag mapping; not in snapshots) | — | — | `.PG.NrOfPrecursorsUsedForQuantification` |
| `Total quantified peptides` | Number of stripped sequences used for quantification (from tag mapping; not in snapshots) | — | — | `.PG.NrOfStrippedSequencesUsedForQuantification` |

For `FragPipeReader.import_proteins`, combined columns with the sample name `Combined` are standardized the same way (e.g. `"Spectral count Combined"`).

## Protein tables

ID column: `"Representative protein"`.

| Column | Type | Meaning | Provided by |
| --- | --- | --- | --- |
| `Representative protein` | text | First leading protein ID, extracted from the software protein column | MaxQuant, FragPipe, Spectronaut |
| `Protein reported by software` | text | Original representative/leading protein ID reported by the software | MaxQuant, FragPipe, Spectronaut |
| `Leading proteins` | text | Semicolon-separated list of leading protein IDs | MaxQuant, FragPipe, Spectronaut |
| `Potential contaminant` | true/false | Whether the representative protein matches the contaminant tag | MaxQuant, FragPipe, Spectronaut |
| `Leading potential contaminants` | text | Semicolon-separated true/false flags matching `Leading proteins` | MaxQuant, FragPipe, Spectronaut |
| `Total peptides` | number | Total number of identified peptides | MaxQuant (`Peptides`), FragPipe (`Combined Total Peptides` / `Total Peptides`), Spectronaut (`PG.NrOfStrippedSequencesIdentified (Experiment-wide)`) |
| `Total ions` | number | Total number of identified precursors | Spectronaut (`PG.NrOfPrecursorsIdentified (Experiment-wide)`) |
| `Sequence coverage` | number | Protein sequence coverage (%) | MaxQuant (`Sequence coverage [%]`) |
| `Protein length` | number | Protein sequence length in amino acids | MaxQuant (`Sequence length`), FragPipe (`Protein Length`) |
| `Molecular weight [kDa]` | number | Protein molecular weight in kDa | MaxQuant (`Mol. weight [kDa]`) |
| `Protein entry name` | text | Protein entry name | FragPipe (`Entry Name`) |
| `Gene name` | text | Gene name | FragPipe (`Gene`) |
| `Protein name` | text | Protein description/name | FragPipe (`Description`) |
| `Protein qvalue` | number | Protein group q-value (from `column_mapping`; not in snapshots) | Spectronaut (`PG.Qvalue`) |
| `Protein cscore` | number | Protein group C-score (from `column_mapping`; not in snapshots) | Spectronaut (`PG.Cscore`) |
| `Spectral count Combined` | number | Combined spectral (MS/MS) count | MaxQuant (`MS/MS count` / `MS/MS Count`), FragPipe (`Combined Spectral Count`) |
| `Unique spectral count Combined` | number | Combined unique spectral count | FragPipe |
| `Total spectral count Combined` | number | Combined total spectral count | FragPipe |
| `iBAQ intensity` | number | Combined iBAQ intensity | MaxQuant (`iBAQ`) |
| `<Tag> <sample>` | number | Per-sample quantity columns (see Naming rules) | MaxQuant, FragPipe, Spectronaut |

Further Spectronaut columns are renamed without being listed here; see `SpectronautReader.column_mapping` for the full mapping. `MaxQuantReader.import_proteins` and `FragPipeReader.import_proteins` keep extra protein info columns by default (`drop_protein_info=False`), whereas `SpectronautReader.import_proteins` drops them by default (`drop_protein_info=True`).

## Peptide tables

ID column: `"Peptide sequence"`.

| Column | Type | Meaning | Provided by |
| --- | --- | --- | --- |
| `Peptide sequence` | text | Unmodified amino acid sequence | MaxQuant (`Sequence`), FragPipe (`Peptide Sequence` / `Peptide`), Spectronaut (`PEP.StrippedSequence`) |
| `Representative protein` | text | Representative protein ID | MaxQuant, FragPipe, Spectronaut |
| `Protein reported by software` | text | Protein ID reported by the software | MaxQuant, FragPipe, Spectronaut |
| `Potential contaminant` | true/false (FragPipe, Spectronaut) or text (MaxQuant) | Whether the entry is a potential contaminant | MaxQuant (original `"+"` / `""` column), FragPipe, Spectronaut |
| `Leading proteins` | text | Semicolon-separated list of leading protein IDs | Spectronaut |
| `Leading potential contaminants` | text | Semicolon-separated true/false flags matching `Leading proteins` | Spectronaut |
| `Mapped proteins` | text | For FragPipe, semicolon-separated list of mapped protein IDs, prepended with the representative protein; for Spectronaut, renamed from `PEP.AllOccurringProteinAccessions` with values unchanged | FragPipe (`Mapped Proteins`), Spectronaut (`PEP.AllOccurringProteinAccessions`) |
| `Start position` | number | Start position of the peptide in the protein | MaxQuant (original column), FragPipe (`Start`) |
| `End position` | number | End position of the peptide in the protein | MaxQuant (original column), FragPipe (`End`) |
| `Protein entry name` | text | Protein entry name | FragPipe (`Entry Name`) |
| `Gene name` | text | Gene name | FragPipe (`Gene`) |
| `Spectral count Combined` | number | Combined MS/MS count | MaxQuant (`MS/MS count` / `MS/MS Count`) |
| `<Tag> <sample>` | number | Per-sample quantity columns (see Naming rules) | MaxQuant, FragPipe, Spectronaut |

## Ion tables (wide)

ID column: `"Ion ID"`. Only `FragPipeReader.import_ions` returns a wide ion table; `MaxQuantReader` has no wide ion table method, and `SpectronautReader.import_ions` is not implemented.

| Column | Type | Meaning | Provided by |
| --- | --- | --- | --- |
| `Ion ID` | text | Unique ion identifier (`<Modified sequence>_c<Charge>`, plus `_cv<Compensation voltage>` if present) | FragPipe |
| `Peptide sequence` | text | Unmodified amino acid sequence | FragPipe (`Peptide Sequence`) |
| `Modified sequence` | text | Sequence with modifications in square brackets (when `rewrite_modifications=True`) | FragPipe (`Modified Sequence`) |
| `Modifications` | text | Semicolon-separated `position:modification` entries | FragPipe |
| `Modification localization string <sample>` | text | Localization probabilities per sample (only when `Localization` columns are present; not in snapshots) | FragPipe |
| `Charge` | number | Precursor charge (required for `Ion ID`) | FragPipe |
| `Compensation voltage` | number | FAIMS compensation voltage (only when present; not in snapshots) | FragPipe (`Compensation Voltage`) |
| `Representative protein` | text | Representative protein ID from `"Protein"` | FragPipe |
| `Protein reported by software` | text | Protein ID from `"Protein"` | FragPipe |
| `Potential contaminant` | true/false | Whether `"Protein"` contains the contaminant tag | FragPipe |
| `Mapped proteins` | text | Semicolon-separated list of mapped protein IDs, prepended with the representative protein | FragPipe (`Mapped Proteins`) |
| `Start position` | number | Start position of the peptide in the protein | FragPipe (`Start`) |
| `End position` | number | End position of the peptide in the protein | FragPipe (`End`) |
| `Protein entry name` | text | Protein entry name | FragPipe (`Entry Name`) |
| `Gene name` | text | Gene name | FragPipe (`Gene`) |
| `<Tag> <sample>` | number | Per-sample quantity columns (see Naming rules) | FragPipe |

## Ion evidence tables (long)

| Column | Type | Meaning | Provided by |
| --- | --- | --- | --- |
| `Sample` | text | Sample name for the row (folder name for FragPipe; `Experiment` / `R.Label` for MaxQuant / Spectronaut) | MaxQuant (`Experiment`), FragPipe (subfolder name), Spectronaut (`R.Label`) |
| `Ion ID` | text | Ion identifier (`<modified sequence>_c<Charge>`, plus `_cv<Compensation voltage>` if present; see Known inconsistencies) | MaxQuant, FragPipe, Spectronaut |
| `Peptide sequence` | text | Unmodified amino acid sequence | MaxQuant (`Sequence`), FragPipe (`Peptide`), Spectronaut (`PEP.StrippedSequence`) |
| `Modified sequence` | text | Sequence with modifications in square brackets | MaxQuant, FragPipe (`Modified Sequence`), Spectronaut (`EG.ModifiedSequence`) |
| `Modifications` | text | Semicolon-separated `position:modification` entries (replaces MaxQuant's original column when `rewrite_modifications=True`) | MaxQuant, FragPipe, Spectronaut |
| `Modification localization string` | text | Localization probabilities in `Mod@Site:Prob,...` format (see `msreport.peptidoform.make_localization_string`) | MaxQuant, FragPipe, Spectronaut |
| `Representative protein` | text | Representative protein ID | MaxQuant, FragPipe, Spectronaut |
| `Protein reported by software` | text | Protein ID reported by the software | MaxQuant, FragPipe, Spectronaut |
| `Potential contaminant` | true/false (FragPipe, Spectronaut) or text (MaxQuant) | Whether the entry is a potential contaminant | MaxQuant (original `"+"` / `""` column), FragPipe, Spectronaut |
| `Leading proteins` | text | Leading proteins column | MaxQuant (original column), Spectronaut |
| `Leading potential contaminants` | text | Semicolon-separated true/false flags matching `Leading proteins` | Spectronaut |
| `Mapped proteins` | text | For FragPipe, semicolon-separated list of mapped protein IDs, prepended with the representative protein; for Spectronaut, renamed from `PEP.AllOccurringProteinAccessions` with values unchanged | FragPipe (`Mapped Proteins`), Spectronaut (`PEP.AllOccurringProteinAccessions`) |
| `Start position` | number | Start position of the peptide in the protein | FragPipe (`Start`) |
| `End position` | number | End position of the peptide in the protein | FragPipe (`End`) |
| `Protein entry name` | text | Protein entry name | FragPipe (`Entry Name`) |
| `Gene name` | text | Gene name | FragPipe (`Gene`) |
| `Spectral count` | number | Spectral count for the row | FragPipe (`Spectral Count`) |
| `Spectral count Combined` | number | MS/MS count for the row | MaxQuant (`MS/MS count` / `MS/MS Count`) |
| `Filename` | text | Raw file name | Spectronaut (`R.FileName`) |
| `Charge` | number | Precursor charge (required for `Ion ID`) | MaxQuant, FragPipe, Spectronaut (`FG.Charge`) |
| `Compensation voltage` | number | FAIMS compensation voltage (only when present) | MaxQuant, FragPipe (`Compensation Voltage`), Spectronaut (`EG.CompensationVoltage`) |
| `Qvalue` | number | Precursor q-value | Spectronaut (`EG.Qvalue`) |
| `MS2 intensity` | number | MS2 quantity | Spectronaut (`FG.MS2Quantity`) |

For `FragPipeReader.import_ion_evidence`, rows are always stacked in alphabetical order of the sample folder names.

## PSM evidence tables (long)

Only `FragPipeReader.import_psm_evidence` imports PSM evidence tables.

| Column | Type | Meaning | Provided by |
| --- | --- | --- | --- |
| `Sample` | text | Sample folder name for the row | FragPipe (subfolder name) |
| `Peptide sequence` | text | Unmodified amino acid sequence | FragPipe (`Peptide`) |
| `Modified sequence` | text | Sequence with modifications in square brackets (built from `Assigned Modifications` when `rewrite_modifications=True`) | FragPipe (`Modified Peptide`, `Assigned Modifications`) |
| `Modifications` | text | Semicolon-separated `position:modification` entries | FragPipe |
| `Modification localization string` | text | Localization probabilities in `Mod@Site:Prob,...` format | FragPipe |
| `Representative protein` | text | Representative protein ID from `"Protein"` | FragPipe |
| `Protein reported by software` | text | Protein ID from `"Protein"` | FragPipe |
| `Potential contaminant` | true/false | Whether `"Protein"` contains the contaminant tag | FragPipe |
| `Mapped proteins` | text | Semicolon-separated list of mapped protein IDs, prepended with the representative protein | FragPipe (`Mapped Proteins`) |
| `Probability` | number | PeptideProphet probability | FragPipe (`PeptideProphet Probability`) |
| `Missed cleavage` | number | Number of missed cleavages | FragPipe (`Number of Missed Cleavages`) |
| `Start position` | number | Start position of the peptide in the protein | FragPipe (`Protein Start`) |
| `End position` | number | End position of the peptide in the protein | FragPipe (`Protein End`) |
| `Compensation voltage` | number | FAIMS compensation voltage | FragPipe (`Compensation Voltage`) |
| `Protein entry name` | text | Protein entry name | FragPipe (`Entry Name`) |
| `Gene name` | text | Gene name | FragPipe (`Gene`) |

Rows are always stacked in alphabetical order of the sample folder names.

## Design tables

`MaxQuantReader` has no `import_design` method; see `msreport.helper.guess_design` to derive a design table from sample column names.

| Reader method | Columns | Column matching wide table sample names |
| --- | --- | --- |
| `FragPipeReader.import_design()` (manifest mode, default) | `Sample`, `Experiment`, `Replicate`, `Rawfile` (all text) | `Sample` |
| `FragPipeReader.import_design()` (`isobar=True`, experiment annotation) | `Sample`, `Experiment`, `Replicate` (text); `Channel`, `Plex` (text or number depending on the file) | `Sample` |
| `SpectronautReader.import_design()` (ConditionSetup file) | `Sample`, `Replicate`, `Experiment`, `Filename`, `Run label` (all text) | `Run label` (not `Sample`; see Known inconsistencies) |

## Contaminants

Each reader checks whether a protein entry contains its contaminant tag (`"CON__"` for `MaxQuantReader`, `"contam_"` for `FragPipeReader` and `SpectronautReader`).

- In protein tables (all readers) and Spectronaut peptide and ion evidence tables, `"Potential contaminant"` is a boolean column derived from the representative protein entry. `"Leading potential contaminants"` holds the corresponding semicolon-separated flags for `"Leading proteins"`.
- In FragPipe peptide, ion, and evidence tables, `"Potential contaminant"` is a boolean column derived only from the representative `"Protein"` entry, not from `"Mapped Proteins"`.
- In MaxQuant peptide and evidence tables, `"Potential contaminant"` is MaxQuant's own text column containing `"+"` or `""`.
- Protein ID extraction only strips what the FASTA header format implies: if an entry contains two or more `|` characters, the substring between the first two `|` is kept. For example, `contam_sp|P00761|TRYP_PIG` becomes `P00761` (so the prefix is no longer in the ID and only `"Potential contaminant"` marks it), whereas `sp|contam_P00761|TRYP_PIG` becomes `contam_P00761` and MaxQuant's `CON__Q3MHN5` stays `CON__Q3MHN5`.

## Known inconsistencies

- **Contaminant and leading-protein columns differ across table types.** `"Potential contaminant"` is boolean in protein tables, FragPipe peptide/ion/evidence tables, and Spectronaut peptide/ion evidence tables, but text (`"+"` / `""`) in MaxQuant peptide and evidence tables. FragPipe peptide, ion, and evidence tables (and MaxQuant peptide tables) have no `"Leading proteins"` or `"Leading potential contaminants"` columns.
- **Gene and protein name columns are renamed only for FragPipe.** FragPipe's `Gene` and `Description` become `"Gene name"` and `"Protein name"`, while MaxQuant's `Gene names` and `Protein names` keep their original names.
- **`"Ion ID"` differs between FragPipe wide and long ion tables.** `FragPipeReader.import_ions` builds `"Ion ID"` from the standardized `"Modified sequence"`, whereas `FragPipeReader.import_ion_evidence` builds it from FragPipe's raw `"Modified Sequence"`. For an N-terminally modified peptide the two differ (e.g. `[42.0106]PEPTIDE_c2` vs. `n[42.0106]PEPTIDE_c2`).
- **Evidence spectral count column name differs.** `MaxQuantReader.import_ion_evidence` names the column `"Spectral count Combined"`, whereas `FragPipeReader.import_ion_evidence` names it `"Spectral count"`.
- **`drop_protein_info` has different defaults.** It defaults to `True` for `SpectronautReader.import_proteins` and `False` for `MaxQuantReader.import_proteins` and `FragPipeReader.import_proteins`.
- **Spectronaut design `Sample` can differ from column names.** `SpectronautReader.import_design` builds `"Sample"` as `Condition_Replicate`, whereas the wide table columns and `import_ion_evidence` carry the run label (`"Run label"` in the design table). If run labels differ from `Condition_Replicate`, the design's `"Sample"` values will not match the column names.
- **FragPipe manifest design repeats fractionated samples.** `FragPipeReader.import_design` (manifest mode) returns one row per raw file, so a fractionated sample appears once per fraction with the same `"Sample"`.
- **Contaminant prefixes are not stripped uniformly.** See [Contaminants](#contaminants) above for examples.
- **Annotation functions have mixed return values.** All `add_*` functions modify the table in place; `add_protein_annotation`, `add_leading_proteins_annotation`, and `add_protein_site_annotation` also return the table, while the others return `None`. `sort_leading_proteins` returns a copy.
- **Reserved, tag-containing, and (for FragPipe) colliding-suffix sample names corrupt column names.** Sample names such as `Total` or `Combined`, names containing a column tag (e.g. `Intensity`), or for FragPipe names ending with `Total`, `Unique`, or `MaxLFQ` (e.g. `HeLa_Total` before `Spectral Count`) produce wrong column names when wide tables are imported. `import_design` of `FragPipeReader` and `SpectronautReader` warns about such names (the colliding-ending case applies only to FragPipe); the table imports and `MaxQuantReader` do not.
- **MaxQuant per-sample sequence coverage keeps `[%]`.** `MaxQuantReader.import_proteins` produces columns like `"Sequence coverage SampleA_1 [%]"`, which do not follow the `"<Tag> <sample>"` rule.
- **Spectronaut `"Mapped proteins"` is not prepended with the representative protein.** Unlike FragPipe, `SpectronautReader` only renames `PEP.AllOccurringProteinAccessions` without adding `"Representative protein"`.
- **Per-sample FragPipe `protein.tsv` creates sample-like columns.** Calling `FragPipeReader.import_proteins(filename="SampleA_1/protein.tsv")` produces `"Intensity Total"`, `"Intensity Unique"`, `"Intensity Razor"`, and `"Spectral count Razor"`, plus `"Total spectral count"` and `"Unique spectral count"` without a sample, so `Total`, `Unique`, and `Razor` look like sample names.
- **Protein-specific columns become outdated when the representative protein changes.** After `propagate_representative_protein` or `sort_leading_proteins` changes `"Representative protein"`, other protein-specific columns (such as gene name, protein length, or start/end position) are not updated and still describe the previous protein. `"Potential contaminant"` becomes outdated only after `propagate_representative_protein`; `sort_leading_proteins` updates it whenever `"Leading potential contaminants"` is present.
- **All-empty text columns are read as numbers.** A text column that is empty in every row is inferred by pandas as a float column filled with missing values (for example, `Mapped Genes` in the FragPipe ion table snapshot is `float64`, while it is `object` in `fragpipe_ion_evidence`).
