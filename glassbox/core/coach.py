"""The coach: for each step, why it matters, what the user's own results say, and what they cannot establish.

Every sentence is built from numbers the app computed, so the guidance works without an AI key.
Each function returns the keyword arguments for ui.coach().
"""
from __future__ import annotations

import pandas as pd


def _cols(cols) -> str:
    return ", ".join(f"`{c}`" for c in cols)


def money(v: float) -> str:
    return f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"


def gain(v: float) -> str:
    """'a gain of $4,954' / 'a loss of $31,716': easier to read than a negative dollar amount."""
    return f"a gain of ${v:,.0f}" if v >= 0 else f"a loss of ${-v:,.0f}"


def n_(n: int, word: str, plural: str | None = None) -> str:
    """'1 detail' / '5 details'."""
    return f"{n:,} {word if n == 1 else (plural or word + 's')}"


# ------------------------------------------------------------------------------------------------ Data check
def data_check(report: dict, timing: dict | None, target: str, positive) -> dict:
    rate = report["positive_rate"]
    ev = []
    if report["leakage"]:
        ev.append(f"{_cols(report['leakage'])} give the answer away: they are filled in after the outcome. "
                  "They are left out.")
    if timing:
        n = len(timing.get("unavailable") or {})
        point = (timing.get("point") or "").strip()
        when = f"You will use the prediction **{point[0].lower() + point[1:]}**. " if point else ""
        ev.append(when + (f"{n_(n, 'detail')} {'isn' if n == 1 else 'aren'}'t known yet at that moment and will be "
                          f"left out: {_cols(timing['unavailable'])}." if n else
                          "No details are left out for timing."))
    ev.append(f"{rate:.0%} of cases have {target} = {positive}. Always guessing the more common answer would already be "
              f"right {max(rate, 1 - rate):.0%} of the time, so “percent correct” alone would flatter any model. "
              "Glassbox uses a ranking score instead.")
    for col, msg in report.get("timing_suspects", {}).items():
        if not timing or col not in (timing.get("unavailable") or {}):
            ev.append(f"`{col}`: {msg}")
    dup = report["duplicates"]
    if dup:
        ev.append(f"{dup:,} rows ({dup / report['rows']:.0%}) are exact copies of another row. Glassbox removes them "
                  "before setting aside the final exam, so no exam question is one the model has already seen.")
    return {
        "why": "A model can only use what is known at the moment you ask it. Details filled in later, and copies of "
               "the same case in both the learning data and the exam, make a model look better than it will be in "
               "real use.",
        "evidence": ev,
        "limits": "These checks flag columns that *look* suspicious. Only someone who knows how the data is recorded "
                  "can confirm when each detail becomes available, so look over the columns that are kept, too.",
    }


# ------------------------------------------------------------------------------------------------ Model lab
def model_lab(lab: dict, yes) -> dict:
    res, chosen = lab["results"], lab["chosen"]
    ranked = sorted(res, key=lambda n: -res[n]["cv_auc"])
    top = ranked[0]
    r = res[chosen]
    info = lab["split_info"]
    ev = [f"**{top}** has the best practice ranking score: {res[top]['cv_auc']:.3f} (it wobbled by "
          f"± {res[top]['cv_std']:.3f} between rounds)."]
    if len(ranked) > 1:
        second = ranked[1]
        gap = res[top]["cv_auc"] - res[second]["cv_auc"]
        noise = max(res[top]["cv_std"], res[second]["cv_std"])
        if gap <= noise:
            ev.append(f"{second} is only {gap:.3f} behind, less than the wobble between rounds. The two are "
                      "effectively tied, so either is a fine choice.")
        else:
            ev.append(f"Its lead over {second} ({gap:.3f}) is bigger than the wobble between rounds ({noise:.3f}), "
                      "so it is a real difference.")
    lr = "Logistic regression"
    if lr in res and top != lr:
        gap = res[top]["cv_auc"] - res[lr]["cv_auc"]
        if gap < 0.01:
            ev.append(f"Logistic regression, the simplest and easiest to explain, is only {gap:.3f} behind. If you "
                      "need to justify every prediction, it may be the better pick.")
        else:
            ev.append(f"Logistic regression, the simplest model, trails by {gap:.3f}. The tree-based models can "
                      "learn combinations (one detail only mattering together with another) that a simple "
                      "weighted sum can't.")
    if r["curve"] is not None:
        c = r["curve"]
        i = int(c["validation AUC"].idxmax())
        over = float(c["train AUC"].iloc[i] - c["validation AUC"].iloc[i])
        if over > 0.05:
            ev.append(f"{chosen} scores {over:.2f} higher on cases it learned from than on cases it didn't, so it "
                      "partly memorises (overfitting). Only the score on unseen cases counts, and that is what is "
                      "shown.")
    exam_at = len(ev)  # the final-exam result is moved up to third place below
    t, cv = r["test"]["ROC AUC"], r["cv_auc"]
    diff = t - cv
    where = (f"on the most recent cases ({info['test_period'][0]} to {info['test_period'][1]})"
             if info["split"] == "time" else "on the set-aside cases")
    if abs(diff) < 0.015:
        ev.append(f"Final exam: {chosen} scores {t:.3f} {where}, in line with practice ({cv:.3f}). The practice "
                  "rounds were a trustworthy guide.")
    elif diff < 0:
        ev.append(f"Final exam: {chosen} scores {t:.3f} {where}, {-diff:.3f} lower than in practice ({cv:.3f}). "
                  + ("Patterns changed over time, so a model that learned from the past does a bit worse on the "
                     "future. Expect that in real use, and retrain the model from time to time."
                     if info["split"] == "time" else
                     "Part of that is luck of the draw. Treat the exam score as the realistic one."))
    else:
        ev.append(f"Final exam: {chosen} scores {t:.3f} {where}, a little above practice ({cv:.3f}). The exam cases "
                  "happened to be slightly easier; the practice score is the safer estimate.")
    ev.insert(min(2, exam_at), ev.pop())  # final exam right after the winner (and the tie note)
    if info["duplicates_removed"]:
        k = info["test_rows_matching_train"]
        ev.append(f"{info['duplicates_removed']:,} duplicate rows were removed first, so the exam isn't inflated by "
                  "copies." + (f" {k:,} exam cases still look identical to a learning case (different cases that "
                               "happen to match)." if k else ""))
    elif info["test_rows_matching_train"]:
        ev.append(f"{info['test_rows_matching_train']:,} of {info['n_test']:,} exam cases look identical to a learning "
                  "case. If that number is large, the exam score is optimistic.")
    ev.append(f"Raising an alert at a 50% chance, {chosen} catches {r['test']['Recall']:.0%} of the real “{yes}” "
              "cases. 50% is an arbitrary line; step 5 picks a better one from what mistakes cost you.")
    return {
        "why": "To compare models fairly, each one is judged on cases it didn't learn from. Glassbox makes every choice "
               "in the practice rounds and opens the final exam only once at the end. If you peeked at the exam to "
               "choose, its score would no longer be an honest preview.",
        "evidence": ev,
        "limits": "The ranking score says how well the model *orders* cases, not whether acting on it pays off. "
                  "That is step 5. The exam is one sample" + (" from one period" if info["split"] == "time" else "")
                  + ", so a different sample would give a slightly different score.",
    }


# ------------------------------------------------------------------------------------------------ Explain
def explain(imp: pd.DataFrame, name: str) -> dict:
    pos = imp[imp["AUC drop"] > 0]
    total = float(pos["AUC drop"].sum())
    ev = []
    if len(pos):
        first = pos.iloc[0]
        share = float(first["AUC drop"]) / total if total else 0
        ev.append(f"The {name.lower()} model relies most on `{first['feature']}` ({share:.0%} of the total)"
                  + (f", then `{pos.iloc[1]['feature']}`" if len(pos) > 1 else "")
                  + (f" and `{pos.iloc[2]['feature']}`." if len(pos) > 2 else "."))
        if share > 0.4:
            ev.append(f"That is a heavy reliance on one detail. If `{first['feature']}` is recorded differently in "
                      "future, the model will get worse, so make sure it stays reliable.")
    weak = imp[imp["AUC drop"] < 0.001]["feature"].tolist()
    if weak:
        ev.append(f"{len(weak)} of {len(imp)} details barely {'matters' if len(weak) == 1 else 'matter'}: "
                  f"{_cols(weak[:6])}" + (" and others" if len(weak) > 6 else "")
                  + f". Leaving {'it' if len(weak) == 1 else 'them'} out in step 2 would make the model simpler at "
                    "almost no cost.")
    return {
        "why": "Knowing what a model pays attention to is how you sanity-check it. A model that leans on something "
               "that shouldn't matter, or won't be available in practice, is a warning sign, however good its score.",
        "evidence": ev,
        "limits": "This shows what the model *uses*, not what *causes* the outcome. Related details share the credit, "
                  "and a detail can matter because it stands in for something that wasn't recorded.",
    }


# ------------------------------------------------------------------------------------------------ Decide
def decide(chosen_t: float, be: float | None, test_best: pd.Series, test_50: pd.Series, nobody: float,
           sens: pd.DataFrame, yes, demo: bool) -> dict:
    ev = []
    if be is not None:
        close = abs(chosen_t - be) <= 0.05
        ev.append(f"With your numbers, acting is worth it whenever the chance is above **{be:.0%}**: the cost of a false "
                  f"alarm divided by the total of all three amounts. Glassbox's threshold, found by trying every "
                  f"option in the practice rounds, is {chosen_t:.0%}"
                  + (". The two agree, a sign the model's chances are realistic." if close else
                     ". The gap means the model's chances are somewhat off, which is why Glassbox tests every "
                     "threshold instead of trusting the formula."))
    ev.append(f"On the final-exam cases, a {chosen_t:.0%} threshold means {gain(test_best['value per 1,000'])} per "
              f"1,000 cases, compared with {gain(test_50['value per 1,000'])} at 50% and {gain(nobody)} if you do "
              "nothing.")
    lo, hi = sens["best cutoff"].min(), sens["best cutoff"].max()
    ev.append(f"Halving or doubling any one of your amounts moves the best threshold between {lo:.0%} and {hi:.0%}"
              + (", so the advice holds up even if your estimates are a bit off." if hi - lo <= 0.15 else
                 ". The advice depends a lot on your estimates, so pin those down before acting."))
    action = "asking for a deposit or overbooking" if demo else "acting on these predictions"
    return {
        "why": f"A chance is not a decision. A low threshold catches more “{yes}” cases but raises more false alarms; "
               "a high one does the opposite. The right balance depends on what each kind of mistake costs you.",
        "evidence": ev,
        "limits": "The dollar figures are what-if scenarios built from the amounts you typed, applied to past cases. "
                  f"They don't prove that {action} would earn this much: people can react to the action itself "
                  + ("(a guest asked for a deposit may book elsewhere)" if demo else
                     "(someone you contact may behave differently because of it)")
                  + ", and the amounts are estimates.",
    }


# ------------------------------------------------------------------------------------------------ Decision memo
def memo(dataset: str, target: str, positive, yes: str, timing: dict | None, lab: dict, decision: dict, sens_range,
         action: str) -> str:
    """A one-page memo built only from computed numbers, ready to download or hand to the AI to polish."""
    r = lab["results"][lab["chosen"]]
    info = lab["split_info"]
    when = timing["point"].lower() if timing else "at prediction time"
    period = (f"the most recent bookings ({info['test_period'][0]} to {info['test_period'][1]})"
              if info["split"] == "time" else "a random hold-out")
    lo, hi = sens_range
    return f"""# Decision memo: when to act on predicted “{yes}” cases

**Data:** {dataset}. **Question:** which cases will have {target} = {positive}, predicted {when}.

## Recommendation
Act on cases the {lab['chosen'].lower()} model gives a **{decision['threshold']:.0%} or higher** chance
({action}). On {period}, which played no part in any choice, this would flag {decision['test_flagged_share']:.0%} of
cases and catch {decision['test_recall']:.0%} of the real “{yes}” cases.

## Why this threshold
- Assumed value per case: catching a real case {money(decision['gain_tp'])}, a false alarm costs
  {money(decision['cost_fp'])}, a missed case costs {money(decision['cost_fn'])}.
- Under those assumptions this threshold means {gain(decision['test_value_per_1000'])} per 1,000 cases, versus
  {gain(decision['test_value_per_1000_at_50pct'])} with a 50% threshold and {gain(decision['do_nothing_per_1000'])}
  doing nothing.
- Halving or doubling any one assumption moves the best threshold between {lo:.0%} and {hi:.0%}.

## How reliable is the model
- Chosen in practice rounds on {info['n_train']:,} past cases: ranking score (AUC) {r['cv_auc']:.3f} (± {r['cv_std']:.3f}).
- Final exam on {info['n_test']:,} cases it had never seen: {r['test']['ROC AUC']:.3f} (0.5 = coin flip, 1.0 = perfect).
- {info['duplicates_removed']:,} duplicate rows were removed, and details not known {when} were left out.

## What this does not show
The dollar figures are scenarios built from the assumptions above and past data. They do not prove that
{action} would earn this much: people can react to the action itself, and the costs are estimates.
A small pilot (act on a random half of flagged cases) would measure the real effect.
"""
