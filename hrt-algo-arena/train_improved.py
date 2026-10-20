"""Evaluate the frozen development-selected candidate and prepare a submission.

Run after research.py; this command never selects parameters on holdout labels.
The original model.py and predictions.csv are preserved.
"""

import hashlib
import json
from pathlib import Path
import platform

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn

import model
from research import construct, sharpe
import sessions

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports" / "research"


def bootstrap_comparison(baseline, improved, returns, n_boot=5000):
    rng = np.random.default_rng(20261020)
    pnl = np.column_stack((baseline, improved)) * returns[:, None]
    values = []
    for _ in range(n_boot):
        sample = pnl[rng.integers(0,len(pnl),len(pnl))]
        s = np.sqrt(252) * sample.mean(axis=0) / sample.std(axis=0,ddof=1)
        values.append((s[0],s[1],s[1]-s[0]))
    a = np.asarray(values)
    lo,hi = np.quantile(a,[.025,.975],axis=0)
    return {"resamples":n_boot,"seed":20261020,"method":"IID paired session bootstrap; not adjusted for prior model selection",
            "baseline_sharpe_95pct":[float(lo[0]),float(hi[0])],
            "improved_sharpe_95pct":[float(lo[1]),float(hi[1])],
            "sharpe_difference_95pct":[float(lo[2]),float(hi[2])]}


def main():
    frozen = json.loads((REPORTS / "selected_config.json").read_text())
    for filename, expected in frozen["data_sha256"].items():
        if hashlib.sha256((ROOT / filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Dataset changed since selection: {filename}")
    ins = sessions.get_ins_data()
    development, holdout = ins.iloc[:8000], ins.iloc[8000:]
    baseline = model.FinalModel().fit(development.index)
    candidate = construct(frozen["selected_config"]).fit(development)
    bp = holdout.apply(baseline.predict,axis=1).to_numpy()
    cp = candidate.predict(holdout)
    if not np.isfinite(cp).all():
        raise ValueError("Nonfinite holdout positions")
    frame = pd.DataFrame({"session":holdout.index,"returns":holdout.returns.to_numpy(),"baseline_pred":bp,"improved_pred":cp})
    frame.to_csv(REPORTS / "holdout_predictions.csv",index=False)
    artifacts = ROOT / "artifacts"
    (artifacts / "validation").mkdir(parents=True,exist_ok=True)
    joblib.dump(baseline,artifacts / "validation" / "baseline.joblib")
    joblib.dump(candidate,artifacts / "validation" / "improved.joblib")
    baseline_score, candidate_score = sharpe(bp,holdout.returns),sharpe(cp,holdout.returns)
    metrics = {"baseline_holdout_sharpe":baseline_score,"improved_holdout_sharpe":candidate_score,
        "sharpe_difference":candidate_score-baseline_score,
        "relative_improvement_pct":100*(candidate_score/baseline_score-1),
        "development_sessions":8000,"holdout_sessions":2000,"selected_config":frozen["selected_config"],
        "selected_config_sha256":hashlib.sha256((REPORTS / "selected_config.json").read_bytes()).hexdigest(),
        "bootstrap":bootstrap_comparison(bp,cp,holdout.returns.to_numpy()),
        "limitations":["The same holdout has been reported in earlier experiments; it is not a newly untouched test set.",
                        "Development CV was used for selection and is not a nested unbiased estimate.",
                        "Bootstrap intervals do not adjust for multiple trials or earlier use of this dataset.",
                        "Hidden OOS labels are unavailable; no leaderboard Sharpe is established."],
        "environment":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"sklearn":sklearn.__version__}}
    (REPORTS / "holdout_metrics.json").write_text(json.dumps(metrics,indent=2)+'\n')
    print(json.dumps(metrics,indent=2),flush=True)

    fig,axes=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    for p,label,color in ((bp,"Original repository model","#667085"),(cp,"Pooled headline model","#027a64")):
        pnl = p * holdout.returns.to_numpy() / np.mean(np.abs(p))
        axes[0].plot(np.cumsum(pnl),label=label,color=color)
    axes[0].set(title="Existing 2,000-session holdout",xlabel="Sessions in ID order",ylabel="Cumulative PnL / mean absolute position")
    axes[0].legend(frameon=False)
    scores=[baseline_score,candidate_score]
    axes[1].bar(["Original","Pooled"],scores,color=["#667085","#027a64"])
    axes[1].set(title="Holdout Sharpe",ylabel="Annualized Sharpe")
    for i,s in enumerate(scores): axes[1].text(i,s+.025,f"{s:.3f}",ha="center")
    axes[1].set_ylim(0,max(scores)*1.15)
    fig.savefig(REPORTS / "holdout_comparison.png",dpi=160)
    plt.close(fig)

    # Refit only after the fixed candidate has been scored. This checkpoint
    # must never be used to claim holdout performance.
    final=construct(frozen["selected_config"]).fit(ins)
    oos=sessions.get_oos_data()
    p=final.predict(oos)
    if len(p)!=10000 or not np.isfinite(p).all():
        raise ValueError("Invalid submission positions")
    joblib.dump(final,artifacts / "improved.joblib")
    sessions.write_submission(prediction_df=oos.assign(pred=p),path=ROOT / "predictions_improved.csv")
    print("Saved development-only checkpoints and all-data submission separately.",flush=True)


if __name__ == "__main__":
    main()
