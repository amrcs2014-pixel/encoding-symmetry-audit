"""Stage 3: assemble the coded papers, assign the derived risk class, tabulate, and prepare the
second-coder sheet. With a filled second-coder sheet it also computes the agreement statistics.

usage: python analyse_stage3.py            tables + blank second-coder sheet
       python analyse_stage3.py agree      Cohen's kappa against stage3/second_coder_sheet.csv
"""
import sys, json, glob, os
import numpy as np, pandas as pd

CATEGORICAL = ["family", "representation", "polarity", "initialisation", "fitness_form", "baseline_random_search",
               "baseline_symmetric", "baseline_all_features", "baseline_filter", "encoding_control", "size_reported",
               "size_claim", "size_attribution", "test_on_size", "test_on_accuracy", "code_available"]
FREE = ["bounds", "decode_rule", "alpha_beta"]
PULL = ("GWO", "SCA", "AOA")
DISP = ("WOA", "HHO")
CLEAN = ("PSO", "DE", "GA")


def norm(v):
    return "not stated" if v is None else str(v).strip().lower().replace(" ", "")


def derived(r):
    """Risk class from Stage 1. Hybrids are classed by every family named in base_algorithm."""
    fam = str(r["family"]).upper()
    names = (fam + " " + str(r["base_algorithm"])).upper()
    alias = {"GWO": ("GWO", "GREY WOLF", "GRAY WOLF"), "SCA": ("SCA", "SINE COSINE"), "AOA": ("ARITHMETIC OPTIM",),
             "WOA": ("WOA", "WHALE"), "HHO": ("HHO", "HARRIS HAWK")}
    has = lambda k: any(a in names for a in alias[k])
    rep, b = norm(r["representation"]), norm(r["bounds"])
    # post hoc amendment (after coding): sigmoid(10(x-0.5)) on [0,1] behaves like the 0.5 threshold on [0,1]
    # for GWO, SCA, AOA, WOA and HHO (results/stage3_shifted_sigmoid.csv)
    shifted = rep == "s_transfer" and "10" in norm(r["decode_rule"]) and b.startswith("[0,")
    if any(has(k) for k in PULL) and rep == "threshold" and b.startswith("[0,"):
        return "origin_pull_risk"
    if any(has(k) for k in PULL + DISP) and shifted:
        return "origin_pull_risk"
    if any(has(k) for k in DISP) and rep in ("threshold", "s_transfer", "other_transfer", "several_transfer"):
        return "dispersion_risk"
    if any(has(k) for k in PULL + DISP):
        return "audited_family_other_encoding"       # audited optimiser, encoding not covered or not stated
    if fam in CLEAN:
        return "audited_clean"
    return "unaudited"


def load():
    rows = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob("stage3/coded/*.json"))]
    df = pd.DataFrame(rows)
    df["set"] = np.where(df.key.str.startswith("S"), "Soft Computing", "outside")
    return df


def kappa(a, b):
    a, b = np.array([norm(x) for x in a]), np.array([norm(x) for x in b])
    cats = np.union1d(a, b)
    po = (a == b).mean()
    pe = sum((a == c).mean() * (b == c).mean() for c in cats)
    return po, (po - pe) / (1 - pe) if pe < 1 else np.nan


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    df = load()
    coded = df[df.access != "none"].copy()
    coded["derived_class"] = coded.apply(derived, axis=1)
    coded.to_csv("stage3/coded_first_coder.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 200); pd.set_option("display.max_columns", 40)
    print(f"{len(df)} papers attempted, {len(coded)} coded ({(coded.access == 'published').sum()} published text, "
          f"{(coded.access == 'preprint').sum()} preprint), not accessible: {list(df[df.access == 'none'].key)}")
    n = len(coded)
    rows = []
    for f in ("bounds", "decode_rule", "polarity", "initialisation"):
        k = (coded[f].map(norm) == "notstated").sum(); rows.append((f + " not stated", k, n))
    for f in ("baseline_random_search", "baseline_symmetric", "baseline_all_features", "baseline_filter",
              "encoding_control", "size_reported", "test_on_size", "test_on_accuracy", "code_available"):
        k = (coded[f].map(norm) == "yes").sum(); rows.append((f + " = yes", k, n))
    k = (coded.size_claim == "explicit_fewer").sum(); rows.append(("size_claim = explicit_fewer", k, n))
    tab = pd.DataFrame(rows, columns=["item", "count", "of"]); tab["share"] = (tab["count"] / tab["of"]).round(2)
    tab.to_csv("stage3/summary_counts.csv", index=False); print(tab.to_string(index=False))
    for f in ("family", "representation", "fitness_form", "alpha_beta", "bounds"):
        print("\n", f, dict(coded[f].map(lambda v: str(v)).value_counts()))
    ct = pd.crosstab(coded.derived_class, coded.size_claim, margins=True); ct.to_csv("stage3/claim_by_class.csv"); print("\n", ct)
    ex = coded[coded.size_claim == "explicit_fewer"]
    print("\nattribution among explicit_fewer:", dict(ex.size_attribution.value_counts()))
    print(coded[["key", "set", "access", "family", "representation", "bounds", "decode_rule", "alpha_beta", "size_claim",
                 "size_attribution", "derived_class"]].to_string(index=False))
    sheet = "stage3/second_coder_sheet.csv"
    if not os.path.exists(sheet):
        blank = coded[["key", "doi"]].copy()
        for c in ["access", "base_algorithm"] + CATEGORICAL[:1] + ["representation", "bounds", "decode_rule"] + \
                 [c for c in CATEGORICAL if c not in ("family", "representation")] + ["alpha_beta", "notes"]:
            blank[c] = ""
        blank.to_csv(sheet, index=False); print("\nblank sheet written:", sheet)
    if len(sys.argv) > 1 and sys.argv[1] == "agree":
        s = pd.read_csv(sheet, dtype=str).fillna("").set_index("key"); c = coded.set_index("key").loc[s.index]
        out = []
        for f in CATEGORICAL:
            po, k = kappa(c[f], s[f]); out.append(dict(field=f, percent_agreement=po, kappa=k))
        for f in FREE:
            po = (c[f].map(norm) == s[f].map(norm)).mean(); out.append(dict(field=f, percent_agreement=po, kappa=np.nan))
        ag = pd.DataFrame(out); ag.to_csv("stage3/agreement.csv", index=False); print(ag.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
