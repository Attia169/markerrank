# data/

## panel.csv
PGA-87: 87 marker and compound associations, one per row.
79 rows carry at least three cell lines on each side in at least one fold and
are scored; the core set of 22 carries the headline figures, of which 20 are
scored. Columns: the marker rule, the compound, the expected direction, the
evidence grade (A to C) with its citation, DOI and PubMed identifier, and
whether the evidence is specific to one cancer type.

The comparator is not a column. For every row it is the same thing: the
marker-negative cell lines of the same tissue, so recovery is the area under
the curve for marker-positive against marker-negative within each tissue.

## ceiling_sigma1.1698.csv, ceiling_sigma1.3327.csv
The attainable correlation under measurement noise, one file per value of
sigma. SIGMA_PROVENANCE_TO_BE_WRITTEN

## features/
GDSC_609.csv  cell-line feature matrix, 609 rows x 256 columns.

svm_matrix_gdsc2_550.csv, the feature matrix the classical learners read, is
270 MB and is held in the Zenodo archive rather than in this repository, which
GitHub limits to 100 MB a file. Place it in this directory to rerun those
learners.
