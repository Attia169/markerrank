#!/usr/bin/env python3
"""
build_panel_v4.py
=================

Panel v4, carrying the oncology reviewer's corrections of 19 October 2026.

Three principles, all taken from the project's own rules.

  * v3 is never touched. It is read, and v4 is written to a new file. If the
    output already exists the script stops.
  * No row is deleted. A row the reviewer rejects is marked, not removed, so
    both panels can be scored and reported.
  * No existing column is mutated. The review verdict and the layers a rule
    actually tests go into NEW columns, so every value in v3 survives
    unchanged and a diff of the two files shows exactly what the review did.

What it does
------------
Adds two columns:

  review_1019     the verdict from the 19 October clinical review
  layers_tested   the molecular layers a row's rule actually reads, derived
                  from marker_rule rather than from the layer label

Sets review_1019 as follows, and prints every change:

  PANEL-060           excluded_unmeasurable
      VHL loss and axitinib. Axitinib acts through VEGFR inhibition and
      antiangiogenesis, and a cell-line viability assay has no vasculature,
      so the mechanism that makes the association true in patients cannot
      operate in this system. Rejected as a confirmatory row rather than
      disputed as biology.

  PANEL-046, 047      uncertain
      CDKN2A loss and palbociclib or ribociclib. The mechanism is sound but
      the record does not support a universal rule. Uncertain is not
      resistant, so the expected direction is left alone.

  PANEL-057           exploratory
      KIT mutation and dasatinib. Dasatinib inhibits KIT, but its activity
      across a cell-line panel is dominated by SRC-family dependence. The
      objection is to the breadth of 'MUT:KIT>0' rather than to the
      drug-target link.

  PANEL-039, 040      superseded_split
      FGFR1/2/3 gain pooled three genes under one rule and used any gain
      rather than high-level amplification. Replaced by six new rows, one
      gene per drug, appended with new identifiers.

  everything else     confirmed

The six appended rows take identifiers PANEL-088 to PANEL-093 and carry
review_1019 = pending_review, because splitting the rule is a change the
reviewer asked for but the per-gene verdicts are hers to give, not ours to
assume.

It prints a summary and writes nothing else.

Usage
-----
    python3 build_panel_v4.py --in <panel_v3_frozen_2026-10-10.csv> \
                              --out <panel_v4_2026-10-20.csv>
"""

import argparse
import os
import re
import sys

import pandas as pd

EXPECTED_COLS = ["association_id", "core", "layer", "pathway", "marker",
                 "marker_rule", "comparator_rule", "drug", "drug_class",
                 "expected_direction", "provenance_tier", "provenance_note",
                 "status"]

VERDICTS = {
    "PANEL-060": ("excluded_unmeasurable",
                  "19 Oct review: antiangiogenic mechanism cannot operate in "
                  "a cell-line viability assay"),
    "PANEL-046": ("uncertain",
                  "19 Oct review: CDKN2A status has not replicated as a "
                  "CDK4/6 predictor; uncertain, not resistant"),
    "PANEL-047": ("uncertain",
                  "19 Oct review: as PANEL-046"),
    "PANEL-057": ("exploratory",
                  "19 Oct review: dasatinib activity dominated by SRC-family "
                  "dependence; MUT:KIT>0 too broad to serve as a reference"),
    "PANEL-039": ("superseded_split",
                  "19 Oct review: pooled FGFR1/2/3; split into PANEL-088 to "
                  "PANEL-090"),
    "PANEL-040": ("superseded_split",
                  "19 Oct review: pooled FGFR1/2/3; split into PANEL-091 to "
                  "PANEL-093"),
}

SPLIT = [
    ("PANEL-088", "FGFR1", "azd4547", "PANEL-039"),
    ("PANEL-089", "FGFR2", "azd4547", "PANEL-039"),
    ("PANEL-090", "FGFR3", "azd4547", "PANEL-039"),
    ("PANEL-091", "FGFR1", "pd173074", "PANEL-040"),
    ("PANEL-092", "FGFR2", "pd173074", "PANEL-040"),
    ("PANEL-093", "FGFR3", "pd173074", "PANEL-040"),
]


def layers_of(rule):
    kinds = sorted(set(re.findall(r"(MUT|CNV|EXPR|METH):", str(rule))))
    return "+".join(kinds) if kinds else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", dest="dst", required=True)
    a = ap.parse_args()

    if os.path.exists(a.dst):
        print(f"\n  {a.dst} already exists. Nothing written.\n")
        sys.exit(3)

    d = pd.read_csv(a.src, dtype=str).fillna("")
    print(f"[in ] {a.src}")
    print(f"      {len(d)} rows, {len(d.columns)} columns")

    missing = [c for c in EXPECTED_COLS if c not in d.columns]
    if missing:
        print(f"\n  expected columns not found: {missing}")
        print(f"  present: {list(d.columns)}\n")
        sys.exit(2)
    if len(d) != 87:
        print(f"\n  expected 87 rows, found {len(d)}. Stopping rather than "
              f"editing a file that is not panel v3.\n")
        sys.exit(2)
    for pid in list(VERDICTS) + [s[3] for s in SPLIT]:
        if pid not in set(d.association_id):
            print(f"\n  {pid} is not in this file. Stopping.\n")
            sys.exit(2)

    d["layers_tested"] = d.marker_rule.apply(layers_of)
    d["review_1019"] = "confirmed"
    d["review_note_1019"] = ""

    print("\nverdicts applied")
    print("----------------")
    for pid, (verdict, note) in VERDICTS.items():
        m = d.association_id == pid
        old = d.loc[m, "marker"].iloc[0]
        d.loc[m, "review_1019"] = verdict
        d.loc[m, "review_note_1019"] = note
        print(f"  {pid}  {old:<28} -> {verdict}")

    # the six split rows, copying everything from their parent but the rule,
    # the marker name, the drug and the identifier
    new = []
    for pid, gene, drug, parent in SPLIT:
        p = d[d.association_id == parent].iloc[0].to_dict()
        r = dict(p)
        r["association_id"] = pid
        r["marker"] = f"{gene} gain"
        r["marker_rule"] = f"CNV:{gene}>0"
        r["drug"] = drug
        r["layers_tested"] = "CNV"
        r["review_1019"] = "pending_review"
        r["review_note_1019"] = (
            f"19 Oct review: split from {parent}; the reviewer named FGFR2 "
            f"amplification as the supported case and FGFR1 as variable, and "
            f"noted that CNV>0 is any gain rather than high-level "
            f"amplification. Per-gene verdict awaits her confirmation.")
        r["provenance_note"] = f"split from {parent} on 19 Oct review"
        new.append(r)
    d4 = pd.concat([d, pd.DataFrame(new)], ignore_index=True)

    print("\nrows appended")
    print("-------------")
    for pid, gene, drug, parent in SPLIT:
        print(f"  {pid}  {gene} gain / {drug:<10} (from {parent})")

    d4.to_csv(a.dst, index=False)

    print("\nsummary")
    print("-------")
    print(f"  rows: {len(d)} -> {len(d4)}")
    print(f"  no row deleted, no existing column changed")
    print("\n  review_1019:")
    for k, v in d4.review_1019.value_counts().items():
        print(f"    {k:<24} {v}")
    print("\n  layers_tested against the layer label:")
    print(pd.crosstab(d4.layer, d4.layers_tested).to_string())
    mixed = d4[d4.layers_tested.str.contains(r"\+")]
    print(f"\n  {len(mixed)} rows test two layers while labelled as one:")
    for _, r in mixed.iterrows():
        print(f"    {r.association_id}  core={r.core:<4} "
              f"layer={r.layer:<12} {r.marker}")
    print(f"\n[out] {a.dst}")


if __name__ == "__main__":
    main()
