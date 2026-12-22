# Test data

| Folder | Program | Table types | Real or synthetic | Software version | Origin |
| --- | --- | --- | --- | --- | --- |
| `common/` | none (hand-made table for the generic `ResultReader` tests) | generic table (`table.txt`) | synthetic | not recorded | not recorded |
| `fragpipe/` | FragPipe | LFQ DDA protein, peptide, modified peptide, ion, manifest, and per-sample protein, peptide, ion and PSM tables | real or reduced from real output (not recorded) | not recorded | not recorded |
| `maxquant/` | MaxQuant | `proteinGroups.txt`, `peptides.txt`, `evidence.txt` | real or reduced from real output (not recorded) | not recorded | not recorded |
| `spectronaut/` | none (hand-made table for the generic `ResultReader` tests) | `table_spectronaut_style_tag.txt` | synthetic | not recorded | not recorded |
| `spectronaut_synthetic/` | none (hand-written for these tests) | `synthetic_ConditionSetup.tsv`, `synthetic_protein_Report.tsv`, `synthetic_peptide_pivot.tsv`, `synthetic_ion_evidence.tsv` | synthetic | none | written from the column names in the reader code |

`snapshots/` holds the expected reader output written by the snapshot tests. To update them, run `MSREPORT_UPDATE_SNAPSHOTS=1 uv run --locked pytest -q tests/test_reader/test_snapshots.py` (PowerShell: `$env:MSREPORT_UPDATE_SNAPSHOTS = "1"; uv run --locked pytest -q tests/test_reader/test_snapshots.py; Remove-Item Env:MSREPORT_UPDATE_SNAPSHOTS`) and review the diff. An update run reports every snapshot test as skipped so it cannot look like a passing run.
