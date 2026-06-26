from rich.console import Console
from rich.table import Table
from rich.progress import track
import argparse
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
import joblib

from mining import mine_repo
from features_temporal import build_temporal_features

FEATURES = ["total_commits", "churn", "n_authors", "bugfix_ratio", "commit_density"]
MODEL_PATH = "debtsense_model_temporal.pkl"


console = Console()

def run_pipeline(repo_path, split_fraction=0.7, top_n=10):
    console.print(f"\n[bold cyan]DebtSense[/bold cyan] — analyzing [yellow]{repo_path}[/yellow]\n")

    with console.status("[bold green]Mining git history...[/bold green]"):
        raw_df = mine_repo(repo_path)
        raw_df.to_csv("raw_commits.csv", index=False)
    console.print(f"[green]✓[/green] Mined {len(raw_df)} commit-file rows")

    with console.status("[bold green]Building temporal features...[/bold green]"):
        feats = build_temporal_features("raw_commits.csv", split_fraction)
        feats.to_csv("file_features_temporal.csv", index=False)
    console.print(f"[green]✓[/green] {len(feats)} files with usable history")

    with console.status("[bold green]Training model...[/bold green]"):
        model, auc = train_model(feats)
    console.print(f"[green]✓[/green] Model trained — [bold]AUC: {round(auc, 3)}[/bold]\n")

    feats["risk_score"] = model.predict_proba(feats[FEATURES])[:, 1]
    report = feats.sort_values("risk_score", ascending=False).head(top_n)

    table = Table(title=f"Top {top_n} Riskiest Files", show_lines=False)
    table.add_column("File", style="white")
    table.add_column("Risk Score", justify="right")
    table.add_column("Commits", justify="right", style="dim")
    table.add_column("Authors", justify="right", style="dim")
    table.add_column("Bugfix Ratio", justify="right", style="dim")

    for _, row in report.iterrows():
        score = row["risk_score"]
        # Color-code risk: red = high, yellow = medium, green = low
        if score >= 0.8:
            score_str = f"[bold red]{score:.3f}[/bold red]"
        elif score >= 0.5:
            score_str = f"[yellow]{score:.3f}[/yellow]"
        else:
            score_str = f"[green]{score:.3f}[/green]"

        table.add_row(
            row["file"],
            score_str,
            str(row["total_commits"]),
            str(row["n_authors"]),
            f"{row['bugfix_ratio']:.3f}",
        )

    console.print(table)
    report.to_csv("risk_report.csv", index=False)
    console.print(f"\n[dim]Full report saved to risk_report.csv[/dim]")


def train_model(feats):
    X = feats[FEATURES]
    y = feats["future_bugfix"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200, max_depth=5, class_weight="balanced", random_state=42
    )
    model.fit(X_train, y_train)

    auc = roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])

    joblib.dump(model, MODEL_PATH)
    return model, auc


def main():
    parser = argparse.ArgumentParser(
        description="DebtSense: predict bug-prone files from git history"
    )
    parser.add_argument("repo_path", help="Path to a local git repository")
    parser.add_argument("--split", type=float, default=0.7,
                         help="Past/future split fraction (default 0.7)")
    parser.add_argument("--top", type=int, default=10,
                         help="Number of top risky files to show (default 10)")
    args = parser.parse_args()

    run_pipeline(args.repo_path, args.split, args.top)


if __name__ == "__main__":
    main()