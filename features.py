import pandas as pd

def build_features(raw_commits_path="raw_commits.csv"):
    df = pd.read_csv(raw_commits_path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date")

    grouped = df.groupby("file").agg(
        total_commits=("commit_hash", "nunique"),
        total_added=("added", "sum"),
        total_removed=("removed", "sum"),
        n_authors=("author", "nunique"),
        n_bugfixes=("is_bugfix", "sum"),
        first_seen=("date", "min"),
        last_seen=("date", "max"),
    ).reset_index()

    grouped["churn"] = grouped["total_added"] + grouped["total_removed"]
    grouped["bugfix_ratio"] = grouped["n_bugfixes"] / grouped["total_commits"]
    grouped["lifespan_days"] = (grouped["last_seen"] - grouped["first_seen"]).dt.days + 1
    grouped["commit_density"] = grouped["total_commits"] / grouped["lifespan_days"]

    return grouped

if __name__ == "__main__":
    feats = build_features()
    feats.to_csv("file_features.csv", index=False)
    print(feats.head(10))
    print(f"\nTotal files: {len(feats)}")