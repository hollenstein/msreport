# Importing results

The `msreport.reader` package provides three reader classes—`MaxQuantReader`, `FragPipeReader`, and `SpectronautReader`—that import quantitative proteomics result tables from a result folder (or a zip file) and return pandas DataFrames with standardized column names. See [[standardized-tables.md|Standardized tables]] for the column definitions and known inconsistencies.

## Overview

Each reader class is initialized with the path to a result folder (or zip file). Its `import_*` methods return standardized pandas DataFrames:

| Table | `MaxQuantReader` | `FragPipeReader` | `SpectronautReader` |
| --- | --- | --- | --- |
| design | none (see `msreport.helper.guess_design`) | `import_design` (manifest, or experiment annotation with `isobar=True`) | `import_design` (ConditionSetup file) |
| proteins | `import_proteins` | `import_proteins` | `import_proteins` |
| peptides | `import_peptides` | `import_peptides` | `import_peptides` (needs `filename` or `filetag`) |
| ions (wide) | none | `import_ions` | not implemented |
| ion evidence (long) | `import_ion_evidence` | `import_ion_evidence` | `import_ion_evidence` (needs `filename` or `filetag`) |
| PSM evidence (long) | none | `import_psm_evidence` | none |

## Quick examples

Each example below uses neutral paths in the code; the shown output comes from running the exact calls against the repository's test data (`tests/testdata/maxquant`, `tests/testdata/fragpipe`, and `tests/testdata/spectronaut_synthetic`).

### MaxQuant

```python
from msreport.reader import MaxQuantReader

reader = MaxQuantReader("data/maxquant_results")
proteins = reader.import_proteins()
columns = ["Representative protein", "Total peptides", "LFQ intensity SampleA_1", "Potential contaminant"]
proteins[columns].head(3)
```

```text
  Representative protein  Total peptides  LFQ intensity SampleA_1  Potential contaminant
0            CON__Q3MHN5               1                        0                   True
1            CON__P05784               2                        0                   True
2            CON__Q2UVX4               1                        0                   True
```

### FragPipe

```python
from msreport.reader import FragPipeReader

reader = FragPipeReader("data/fragpipe_results")
design = reader.import_design()
proteins = reader.import_proteins()
```

`design`:

```text
      Sample Experiment Replicate                                                         Rawfile
0  SampleA_1    SampleA         1  20220926_E2_RSLC2_FAIMS_PepSep_Q4L_iso_0c4_cgf_4c4_01_CV70.raw
1  SampleB_1    SampleB         1  20220928_E2_RSLC2_FAIMS_PepSep_Q4L_iso_0c4_cgf_4c4_01_CV70.raw
```

First three rows of selected columns from `proteins`:

```text
  Representative protein Gene name  Total peptides  Intensity SampleA_1  Potential contaminant
0                 O00231    PSMD11               1           11751264.0                  False
1                 O43615    TIMM44               3           10058111.0                  False
2                 P00558      PGK1               1           36015552.0                  False
```

### Spectronaut

The repository's Spectronaut test files (`tests/testdata/spectronaut_synthetic`) are synthetic files written from the column names expected by the reader code.

```python
from msreport.reader import SpectronautReader

reader = SpectronautReader("data/spectronaut_results")
design = reader.import_design()
proteins = reader.import_proteins()
```

`design`:

```text
   Sample Replicate Experiment   Filename Run label
0  SynA_1         1       SynA  syn_run01    SynA_1
1  SynA_2         2       SynA  syn_run02    SynA_2
2  SynB_1         1       SynB  syn_run03    SynB_1
3  SynB_2         2       SynB  syn_run04    SynB_2
```

First three rows of selected columns from `proteins`:

```text
  Representative protein  Total peptides  Intensity SynA_1  Potential contaminant
0                 SYN001               3            1001.5                  False
1                 SYN002               2            2001.5                  False
2                 SYN003               4            3001.5                  False
```

## Which files are read

Every `import_*` method except `FragPipeReader.import_design()` accepts a `filename` argument to override the default file name. For FragPipe design files, use `import_manifest(filename=...)` or `import_experiment_annotation(filename=...)`.

- **`MaxQuantReader`**: `default_filenames` are `proteinGroups.txt` (`proteins`), `peptides.txt` (`peptides`), and `evidence.txt` (`ion_evidence`). Passing `isobar=True` has no effect and emits a `UserWarning`.
- **`FragPipeReader`**: `default_filenames` are `combined_protein.tsv` (`proteins`), `combined_peptide.tsv` (`peptides`), `combined_ion.tsv` (`ions`), `ion.tsv` (`ion_evidence`), `psm.tsv` (`psm_evidence`), `fragpipe-files.fp-manifest` (`manifest`), and `experiment_annotation.tsv` (`experiment_annotation`).
    - With `sil=True`, `sil_filenames` are used instead for wide tables: `combined_protein_label_quant.tsv`, `combined_modified_peptide_label_quant.tsv`, and `combined_ion_label_quant.tsv`.
    - With `isobar=True`, `import_design()` reads `experiment_annotation.tsv` instead of `fragpipe-files.fp-manifest`.
    - `import_ion_evidence()` and `import_psm_evidence()` look for `ion.tsv` or `psm.tsv` inside each sample subfolder and stack them in alphabetical order of the folder names.
- **`SpectronautReader`**: files are selected by substring match (`filetag`, not case sensitive) among files ending in `.xls`, `.tsv`, or `.csv`. `default_filetags` are `"report"` (`proteins`) and `"conditionsetup"` (`design`). For `import_peptides()` and `import_ion_evidence()`, there is no default file tag, so you must pass `filename` or `filetag`.

## What the Spectronaut reader expects

- **Report types**: protein pivot report (`import_proteins`), peptide pivot report (`import_peptides`), long precursor report (`import_ion_evidence`), and ConditionSetup table (`import_design`).
- **Columns used**:
    - Protein and peptide tables require `PG.ProteinAccessions` and detect sample columns from the tags listed in [[standardized-tables.md#naming-rules|Standardized tables]].
    - Precursor (long ion evidence) reports require `PG.ProteinAccessions` and, when `rewrite_modifications=True` and `rename_columns=True`, `PEP.StrippedSequence`, `EG.ModifiedSequence`, and `FG.Charge` (or their renamed equivalents). Other columns mapped by the reader include `R.Label`, `R.FileName`, `EG.PTMLocalizationProbabilities`, `EG.Qvalue`, `FG.MS2Quantity`, and `EG.CompensationVoltage`.
    - ConditionSetup requires `Condition`, `Replicate`, `File Name`, and `Run Label`.
- **File format and delimiter limit**: tab-separated text files (`.tsv`, `.xls`, and `.txt` when passed via `filename`; `filetag` only matches `.xls`, `.tsv`, and `.csv`) are supported. For `.csv` files, the reader checks the first line: if it is empty or contains a tab it reads tabs, otherwise it reads commas. **Semicolon-separated `.csv` files and decimal-comma number formats are not supported.**

## Reading from a zip file

All three readers can read results directly from a zip archive without extracting it. You can pass the archive path itself (`"results.zip"`) or a folder path inside the archive at any depth (`"results.zip/project/fragpipe"`). Archives are opened and closed on every call, so the file is not locked between calls.

```python
from msreport.reader import FragPipeReader

reader = FragPipeReader("data/results.zip/project/fragpipe")
proteins = reader.import_proteins()
```

Output against a zip created from `tests/testdata/fragpipe`:

```text
  Representative protein Gene name  Intensity SampleA_1
0                 O00231    PSMD11           11751264.0
1                 O43615    TIMM44           10058111.0
2                 P00558      PGK1           36015552.0
```

Limitations:

- With a zip location, file names are always relative to that location; **absolute paths and `..` are not supported inside a zip**.
- Nested zip files, password-protected archives, unsupported compression methods (such as Deflate64), and other archive formats are not supported.

## Errors and warnings

- **Result path checked at creation**: all readers check the path when the reader object is created. A missing folder or missing folder inside a zip raises `FileNotFoundError`, a path to a regular file raises `NotADirectoryError`, and an invalid zip raises `msreport.errors.ReaderInputError`. Passing `""` stays valid and refers to the current working directory. If you pass absolute file paths to an `import_*` method, the reader's folder must still exist.
- **`ReaderInputError`**: a `ValueError` subclass raised when input does not match what the reader expects—for example, several files match a Spectronaut `filetag`, neither `filename` nor `filetag` is given for `import_peptides` / `import_ion_evidence`, a FragPipe manifest does not have 4 columns, or no sample subfolder contains `ion.tsv` / `psm.tsv`.
- **`MissingColumnsError`**: a subclass of both `ReaderInputError` and `KeyError` raised when a table lacks columns required for the import (for example, a table from the wrong software or report type). Its message names the file, the missing columns, and the first columns found.
- **Warnings**: readers emit a `UserWarning` if no column name contains a recognized quantity tag (note that total columns count too, so a table that lost its per-sample columns but still has total columns with a tag gets no warning), or if `EG.PTMLocalizationProbabilities` is missing from a Spectronaut precursor report. `import_design` of `FragPipeReader` and `SpectronautReader` warns about problematic sample names or run labels (see below); table imports and `MaxQuantReader` do not. Annotation functions emit `ProteinsNotInFastaWarning` when queried proteins are absent from the FASTA database.

## Annotating tables

`msreport.reader` provides functions that annotate imported tables using a `ProteinDatabase` loaded with `msreport.fasta.import_protein_database`:

```python
import msreport.fasta
from msreport.reader import add_protein_annotation

protein_db = msreport.fasta.import_protein_database("data/example.fasta")
add_protein_annotation(proteins, protein_db, molecular_weight=True, database_origin=True)
```

Example output using the first two rows of the FragPipe protein table above (showing selected columns) and a minimal illustrative FASTA (4- and 5-residue sequences with `sp|` headers):

```text
  Representative protein  Intensity SampleA_1  Molecular weight [kDa] Database origin
0                 O00231           11751264.0                    0.39              sp
1                 O43615           10058111.0                    0.55              sp
```

`add_protein_annotation` replaces existing columns of the same name (for example, passing `gene_name=True` or `protein_length=True` overwrites FragPipe's `"Gene name"` or `"Protein length"` column).

Summary of annotation and post-import helpers:

- `add_protein_annotation`: adds FASTA annotations for `"Representative protein"` (modifies in place and returns the table).
- `add_leading_proteins_annotation`: adds semicolon-separated FASTA annotations for `"Leading proteins"` (modifies in place and returns the table).
- `add_protein_site_annotation`: adds protein site sequence windows and residue information from a FASTA database (modifies in place and returns the table).
- `add_protein_site_identifiers`: adds a `"Protein site identifier"` column from a FASTA database (modifies in place, returns `None`).
- `add_peptide_positions`: adds peptide `"Start position"` and `"End position"` from a FASTA database (modifies in place, returns `None`).
- `add_protein_modifications`: adds a `"Protein modifications"` column combining peptide positions and modifications (modifies in place, returns `None`).
- `add_sequence_coverage`: calculates and adds `"Sequence coverage"` to a protein table from a peptide table (modifies in place, returns `None`).
- `add_ibaq_intensities`: calculates and adds iBAQ intensity columns from intensity and iBAQ peptide count columns (modifies in place, returns `None`).
- `sort_leading_proteins`: reorders leading proteins (e.g. penalizing contaminants or prioritizing a database order) and updates `"Representative protein"` (returns a copy).
- `propagate_representative_protein`: copies `"Representative protein"` from a source table (e.g. proteins) to a target table (e.g. peptides or ions) (modifies in place, returns `None`). It does **not** update other protein-specific columns such as gene name, protein length, start/end position, or `"Potential contaminant"`.

## Sample names

Use the convention `Experiment_Replicate` (for example `SampleA_1`, `SampleA_2`). Avoid the reserved names `Total` and `Combined`, and avoid sample names or Spectronaut run labels that contain a quantity tag such as `Intensity` or `MaxLFQ`. For FragPipe, also avoid names that end with `Total`, `Unique`, or `MaxLFQ` (such as `HeLa_Total`), because they collide with multi-word column tags during renaming. These names interfere with column renaming and sample-column detection. `import_design` of `FragPipeReader` and `SpectronautReader` warns about such names (the colliding-ending case applies only to FragPipe); the table imports and `MaxQuantReader` do not.

## Supported software versions

The software versions of the test files are not recorded. The readers are used at the facility with current FragPipe and Spectronaut versions.
