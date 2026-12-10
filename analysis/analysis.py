"""TapFix study analysis.

Usage:
    pip install pandas scipy statsmodels
    python analysis.py data/            # folder holding the tapfix_trials_*.csv, tapfix_ratings_*.csv, tapfix_full_*.json exports

What it does (matches what Lectures 17 to 20 teach):
  * drops practice trials and pilot participants (pid >= 90)
  * per participant x condition: mean time per record, wrong-acceptance rate, catch rate, errors introduced
  * one-way repeated-measures ANOVA across the 3 conditions (Baseline, Large-touch, TapFix)
  * post hoc paired t-tests with Holm correction, plus Friedman/Wilcoxon as a non-parametric check
  * Keystroke-Level Model: predicted vs observed time per record type, and the measured speech operator
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
from scipy import stats

COND = {"B": "Baseline", "L": "Large-touch", "T": "TapFix"}
FIELDS = ["category", "product", "action"]

# ---------------- KLM (operator values from Lecture 8) ----------------
OP = {"M": 1.2, "P": 1.1, "B": 0.1, "K": 0.2}
S_SPEECH = 1.5          # placeholder until measured: utterance + recognizer latency (replaced below by the measured median)
AVG_PRODUCT_CHARS = np.mean([len(p) for p in ["Headphones", "Earbuds", "Laptop", "Tablet", "Phone", "Smartwatch"]])


def klm(mode="all", s_speech=S_SPEECH):
    M, P, B, K = OP["M"], OP["P"], OP["B"], OP["K"]
    tap = P + B
    verify = 3 * M                                     # check each of the 3 fields against the message
    pred = {}
    # Baseline: standard form, one Submit tap
    pred[("B", "none")] = verify + tap
    pred[("B", "category")] = pred[("B", "action")] = verify + tap + M + tap + tap        # open dropdown, find, pick, submit
    pred[("B", "product")] = verify + tap + AVG_PRODUCT_CHARS * K + M + AVG_PRODUCT_CHARS * K + tap  # focus, delete, think, type, submit
    if mode == "all":
        for c in "LT":
            pred[(c, "none")] = verify + tap                                              # Confirm all
        for f in FIELDS:
            pred[("L", f)] = verify + tap + M + tap + tap                                  # tap field, find chip, tap chip, confirm all
            pred[("T", f)] = verify + tap + s_speech + M + tap                             # tap field, speak, check what was heard, confirm all
    else:  # confirm each field separately
        for c in "LT":
            pred[(c, "none")] = 3 * (M + tap) + tap
        for f in FIELDS:
            pred[("L", f)] = 2 * (M + tap) + M + tap + M + tap + tap
            pred[("T", f)] = 2 * (M + tap) + M + tap + s_speech + M + tap
    return pred


def load(folder):
    """Reads tapfix_trials_*.csv / tapfix_ratings_*.csv (researcher exports) and tapfix_full_*.json / .txt.
    Self-run participants send only the JSON, so trials and ratings are also rebuilt from it."""
    sessions = []
    # Self-run phones share the same JSON as tapfix_full_*.txt (Android Chrome cannot share .json files).
    for f in sorted(glob.glob(os.path.join(folder, "tapfix_full_*.json")) + glob.glob(os.path.join(folder, "tapfix_full_*.txt"))):
        sessions += json.load(open(f))
    tcsv = [pd.read_csv(f) for f in glob.glob(os.path.join(folder, "tapfix_trials_*.csv"))]
    rcsv = [pd.read_csv(f) for f in glob.glob(os.path.join(folder, "tapfix_ratings_*.csv"))]
    tjson = [pd.DataFrame(s.get("trials", [])) for s in sessions if s.get("trials")]
    rjson = [pd.DataFrame(s.get("ratings", [])) for s in sessions if s.get("ratings")]
    trials = pd.concat(tcsv + tjson, ignore_index=True).drop_duplicates(subset=["pid", "rec", "t_start"])
    ratings = pd.concat(rcsv + rjson, ignore_index=True).drop_duplicates() if (rcsv or rjson) else pd.DataFrame()
    events = [e for s in sessions for e in s.get("events", [])]
    # One session per participant: if someone ran the study twice, keep the first finished session.
    first = {}
    for s in sorted(sessions, key=lambda s: s.get("started", "")):
        if s.get("finished") and s["pid"] not in first:
            first[s["pid"]] = s
    for pid, g in trials.groupby("pid"):
        if pid in first and g.t_start.min() < min(t["t_start"] for t in first[pid]["trials"]):
            print(f"WARNING: P{pid} has trials from more than one session; keeping the first finished one.")
    keep = {(s["pid"], t["t_start"]) for s in first.values() for t in s["trials"]}
    if keep:
        trials = trials[[(p, t) in keep or p not in first for p, t in zip(trials.pid, trials.t_start)]]
    demo = pd.DataFrame([dict(pid=s["pid"], **s["demo"], ua=s.get("ua", ""), coarse=s.get("coarse_pointer")) for s in first.values() if s.get("demo")])
    return trials, ratings, pd.DataFrame(events), demo


def rm_anova(df, dv):
    from statsmodels.stats.anova import AnovaRM
    res = AnovaRM(df, dv, "pid", within=["cond"]).fit()
    row = res.anova_table.iloc[0]
    return f"F({row['Num DF']:.0f},{row['Den DF']:.0f}) = {row['F Value']:.2f}, p = {row['Pr > F']:.4f}"


def posthoc(df, dv):
    from statsmodels.stats.multitest import multipletests
    wide = df.pivot(index="pid", columns="cond", values=dv)
    pairs, ps, lines = [("B", "L"), ("L", "T"), ("B", "T")], [], []
    for a, b in pairs:
        t, p = stats.ttest_rel(wide[a], wide[b])
        d = (wide[a] - wide[b]).mean() / (wide[a] - wide[b]).std(ddof=1) if (wide[a] - wide[b]).std(ddof=1) > 0 else float("nan")
        ps.append(p); lines.append((a, b, t, d))
    adj = multipletests(ps, method="holm")[1]
    out = []
    for (a, b, t, d), p in zip(lines, adj):
        try:
            w = stats.wilcoxon(wide[a], wide[b]).pvalue
        except ValueError:
            w = float("nan")
        out.append(f"  {COND[a]} vs {COND[b]}: t({len(wide)-1}) = {t:.2f}, Holm p = {p:.4f}, dz = {d:.2f}, Wilcoxon p = {w:.4f}")
    try:
        fr = stats.friedmanchisquare(wide["B"], wide["L"], wide["T"])
        out.append(f"  Friedman chi2(2) = {fr.statistic:.2f}, p = {fr.pvalue:.4f}")
    except ValueError:
        pass
    return "\n".join(out)


def main(folder):
    trials, ratings, events, demo = load(folder)
    main_ = trials[(trials.practice == 0) & (trials.pid < 90)].copy()
    n = main_.pid.nunique()
    mode = main_["mode"].dropna().iloc[0] if "mode" in main_ and main_["mode"].notna().any() else "each"
    print(f"Participants: {n}   main trials: {len(main_)}   confirmation mode: {mode}")
    if n < 12:
        print(f"WARNING: {n} participants. Orders are only fully counterbalanced with a multiple of 6.")

    if len(demo):
        d = demo[demo.pid < 90]
        print("\n=== Participants ===")
        for col in ["age", "voice_use", "english_first"]:
            print(f"  {col}: {dict(d[col].value_counts())}")
        ios = d.ua.str.contains("iPhone|iPad").sum()
        print(f"  devices: {ios} iOS, {len(d) - ios} other;  not a touch device: {int((d.coarse == False).sum())}")

    main_["s"] = main_.ms / 1000
    # Time is only meaningful while the page was on screen: trials where the participant left the app are dropped
    # from the time analysis (they still count for accuracy).
    if "hidden_ms" in main_:
        main_["hidden_ms"] = main_.hidden_ms.fillna(0)
        nint = int((main_.hidden_ms > 0).sum())
        print(f"Trials interrupted by leaving the page: {nint} of {len(main_)} (dropped from time measures only)")
        main_.loc[main_.hidden_ms > 0, "s"] = np.nan
    per = main_.groupby(["pid", "cond"]).agg(
        time_s=("s", "mean"),
        wrong_acc=("wrong_accepted", "sum"),
        caught=("caught", "sum"),
        introduced=("introduced", "sum"),
        errors=("has_error", "sum")).reset_index()
    per["wrong_acc_rate"] = per.wrong_acc / per.errors
    per["catch_rate"] = per.caught / per.errors

    print("\n=== Descriptives (mean [SD] across participants) ===")
    for c in "BLT":
        d = per[per.cond == c]
        print(f"{COND[c]:12s} time/record {d.time_s.mean():5.2f}s [{d.time_s.std():.2f}]   "
              f"wrong-accept {100*d.wrong_acc_rate.mean():5.1f}% [{100*d.wrong_acc_rate.std():.1f}]   "
              f"catch {100*d.catch_rate.mean():5.1f}%   introduced {d.introduced.mean():.2f}")

    for dv, label in [("time_s", "Time per record"), ("wrong_acc_rate", "Wrong-acceptance rate"), ("catch_rate", "Correction accuracy")]:
        print(f"\n=== {label}: one-way RM-ANOVA ===")
        try:
            print("  " + rm_anova(per, dv))
            print(posthoc(per, dv))
        except Exception as e:
            print("  could not run:", e)

    if (per.wrong_acc_rate[per.cond == "B"] == 0).mean() > 0.5:
        print("\nNOTE: most participants accepted zero wrong values in the Baseline. That is a floor effect: the task was too easy "
              "to show over-acceptance, and the wrong-acceptance comparison cannot support the hypothesis either way.")

    if len(ratings):
        print("\n=== Ease rating (1 very hard to 7 very easy) ===")
        r = ratings[ratings.pid < 90]
        for c in "BLT":
            print(f"  {COND[c]:12s} median {r[r.cond == c].seq.median():.1f}")
        try:
            wide = r.pivot_table(index="pid", columns="cond", values="seq")
            fr = stats.friedmanchisquare(wide["B"], wide["L"], wide["T"])
            print(f"  Friedman chi2(2) = {fr.statistic:.2f}, p = {fr.pvalue:.4f}")
        except Exception:
            pass

    # ---- Voice ----
    tf = main_[main_.cond == "T"]
    vn = sum(tf[f + "_voice_n"].sum() for f in FIELDS)
    vw = sum(tf[f + "_voice_wrong"].sum() for f in FIELDS)
    meth = pd.Series([m for f in FIELDS for m in tf[f + "_method"]]).value_counts()
    print(f"\n=== Voice (TapFix condition) ===\n  recognitions: {vn}, fixed afterwards by a tap: {vw}, repair methods: {dict(meth)}")
    s_meas = S_SPEECH
    if len(events) and "latency" in events:
        lat = events[(events.type == "voice_result") & (events.pid < 90)].latency.dropna() / 1000
        if len(lat):
            s_meas = float(lat.median())
            print(f"  measured speech operator S (start listening to result): median {s_meas:.2f}s, IQR {lat.quantile(.25):.2f} to {lat.quantile(.75):.2f}s")

    # ---- KLM predicted vs observed ----
    print(f"\n=== KLM: predicted vs observed (mode '{mode}', S = {s_meas:.2f}s) ===")
    pred = klm(mode, s_meas)
    main_["rtype"] = main_.err_field.fillna("").replace("", "none")
    ok = main_[main_.wrong_accepted == 0]     # only trials where the person did what the model assumes
    rows = []
    for (c, rt), g in ok.groupby(["cond", "rtype"]):
        p_ = pred.get((c, rt))
        if p_ is None:
            continue
        rows.append((c, rt, p_, g.s.mean(), len(g)))
    for c, rt, p_, o, k in rows:
        print(f"  {COND[c]:12s} {rt:9s} predicted {p_:5.2f}s  observed {o:5.2f}s  error {100*(p_-o)/o:+6.1f}%  (n={k})")
    if rows:
        pr = np.array([r[2] for r in rows]); ob = np.array([r[3] for r in rows])
        print(f"  correlation predicted vs observed r = {np.corrcoef(pr, ob)[0,1]:.2f}, mean absolute % error = {np.mean(np.abs(pr-ob)/ob)*100:.1f}%")

    out = os.path.join(folder, "per_participant_summary.csv")
    per.to_csv(out, index=False)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data")
