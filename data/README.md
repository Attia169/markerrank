# Data

## Shipped here

### panel.csv

The 87 marker-drug associations, 79 of which carry at least three cell lines on
each side under at least one fold and are scored. Inclusion rests on evidence
outside the response data being tested.

| Column | |
|---|---|
| association_id | Stable identifier. A letter suffix means a row split into separate genes. Gaps are expected, since rows were removed. |
| core | yes for the 22 rows carrying the headline figures |
| layer | mutation, copy number, expression or methylation |
| pathway | grouping for reading only, used in no calculation |
| marker, marker_rule | the marker in words, and the rule used to call a cell line positive |
| drug, drug_class | the compound and its class |
| expected_direction | sensitive or resistant. Resistance rows are inverted before scoring. |
| provenance_note | note from panel construction |
| evidence_tier | A, B or C |
| direct_evidence | yes, clinical / yes, preclinical / yes, and negative |
| evidence_scope | drug-specific / class extension / class-wide |
| cancer_type_specific | the cancer type the evidence comes from, or no |
| evidence_citation, evidence_doi, evidence_pmid | the source read on the record for this row |
| evidence_note | what that source shows, including every reservation about it |

Counts: 34 A, 44 B, 9 C. 22 core rows. 68 predict sensitivity, 19 resistance.
63 drug-specific, 23 class extension, 1 class-wide.

Reading marker_rule: `MUT:GENE>0` a mutation; `CNV:GENE>0` a gain and
`CNV:GENE<0` a loss; `EXPR:GENE@TOP50` above the median of the whole screen;
`METH:region@TOP50` above the median for that region; `|` means either condition
satisfies the rule.

Evidence tiers. **A** is evidence in patients where the marker governed
treatment, by selection on the marker in a controlled trial or by comparison
between marker-positive and marker-negative groups, with a result supporting the
pair. **B** is preclinical work, case reports, or clinical evidence suggestive
without establishing the pair. **C** is where the literature tested the pair
adequately and does not support it; the trial is cited in evidence_note.

The tier follows the strength of the source. Where the source tested a different
compound, that gap is carried by evidence_scope and not by the tier.

The panel was settled, with its decision rule, before any model was scored
against it. A cancer biologist reviewed it without sight of any recovery figures.

### ceiling_sigma1.1698.csv, ceiling_sigma1.3327.csv

The lowest and highest of the estimates of assay spread. Measurement error puts a
bound on the correlation any predictor can reach, so each predictor is reported
as a share of that bound rather than against 1.0.

## Not shipped here

The screens are downloaded from their own sources.

| Input | Source | Release |
|---|---|---|
| IC50 values, natural logarithm | GDSC2 | TODO |
| Mutation, copy number, expression | GDSC portal at Sanger | TODO |
| Methylation | CCLE | TODO |
| Second screen, 112,854 pairs over 500 cell lines and 506 compounds | CTRPv2 | TODO |

The GDSC and CCLE tables are joined on the Sanger model identifier, not on
cell-line name.

Expression is normalised by robust multi-array average, methylation taken as CpG
island beta values, mutation coded present or absent, and copy number as loss,
neutral or gain. Concatenated at full width this gives 70,822 features.

CTRPv2 responses are base-2 logarithms of IC50 while GDSC2 are natural
logarithms, so the two are not on a common scale. Correlations can be compared
between the screens; error cannot, so every error figure is given within one
screen.
