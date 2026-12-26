"""Regenerate diagnostics from the same fit used by the app."""
import json
from pathlib import Path
import hashlib
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from train import train_model, DATA_PATH


def write(out=Path("outputs/corrected")):
    out.mkdir(parents=True, exist_ok=True)
    m, actual, estimates = train_model(diagnostics=True)
    result = {k: m[k] for k in ["metrics", "train_count", "test_count", "bedroom_median",
                                 "test_unknown_categories", "feature_names", "ocean_categories"]}
    result.update(seed=42, sha256=hashlib.sha256(Path(DATA_PATH).read_bytes()).hexdigest(),
                  numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                  beta=m["beta"].tolist(), mean=m["scaler_mean"].tolist(), scale=m["scaler_scale"].tolist())
    (out/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax.scatter(actual, estimates, s=4, alpha=.22)
    ax.plot([actual.min(), actual.max()], [actual.min(), actual.max()], "k--")
    ax.set(xlabel="Observed ($)", ylabel="Predicted ($)", title="Held-out block groups")
    bx.scatter(estimates, actual-estimates, s=4, alpha=.22)
    bx.axhline(0, color="black", ls="--")
    bx.set(xlabel="Predicted ($)", ylabel="Observed minus predicted ($)", title="Residuals")
    fig.tight_layout()
    fig.savefig(out/"diagnostics.png", dpi=150)
    plt.close(fig)
    return result["metrics"]


if __name__ == "__main__":
    print(write())
