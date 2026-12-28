"""Integration check for an injected unit error using the bundled Wine dataset."""
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def main():
    features, labels = load_wine(as_frame=True, return_X_y=True)
    train, test, train_labels, truth = train_test_split(
        features, labels, train_size=78, random_state=42, stratify=labels,
    )
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(train, train_labels)
    with TemporaryDirectory() as directory:
        files = []
        for period in ("baseline", "current"):
            batch = test.copy()
            if period == "current":
                batch["alcohol"] *= 100
            batch["predicted"] = model.predict(batch)
            batch["actual"] = truth
            path = Path(directory) / f"{period}.csv"
            batch.to_csv(path, index=False)
            files.append(path)
        cli = Path(__file__).resolve().parents[2] / "frontend" / "compare.mjs"
        run = subprocess.run(
            ["node", cli, *files, "predicted", "actual"], capture_output=True, text=True, check=False
        )
        assert run.returncode == 2, (run.returncode, run.stderr)
        report = json.loads(run.stdout)
        top = report["fields"][0]
        assert report["regression"] and report["flagged"] == 1
        assert top["name"] == "alcohol" and top["scale"]["factor"] == 100
        assert top["scale"]["residual"] < 0.05
        print(report["performance"], top["name"], top["scale"])


if __name__ == "__main__":
    main()
