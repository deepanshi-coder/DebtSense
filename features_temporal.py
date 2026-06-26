import pandas as pd

def load_commits(path="raw_commits.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.sort_values("date")

def build_temporal_features(path="raw_commits.csv", split_fraction=0.7):
    df = load_commits(path)

    # Cutoff date dhoondo: timeline ka 70% point
    cutoff_date = df["date"].quantile(split_fraction)
    print(f"Cutoff date: {cutoff_date}")

    past_df = df[df["date"] <= cutoff_date]
    future_df = df[df["date"] > cutoff_date]

    print(f"Past commits: {len(past_df)}, Future commits: {len(future_df)}")

    # --- Features sirf PAST data se ---
    past_features = past_df.groupby("file").agg(
        total_commits=("commit_hash", "nunique"),
        total_added=("added", "sum"),
        total_removed=("removed", "sum"),
        n_authors=("author", "nunique"),
        n_bugfixes=("is_bugfix", "sum"),
        first_seen=("date", "min"),
        last_seen=("date", "max"),
    ).reset_index()

    past_features["churn"] = past_features["total_added"] + past_features["total_removed"]
    past_features["bugfix_ratio"] = past_features["n_bugfixes"] / past_features["total_commits"]
    past_features["lifespan_days"] = (past_features["last_seen"] - past_features["first_seen"]).dt.days + 1
    past_features["commit_density"] = past_features["total_commits"] / past_features["lifespan_days"]

    # --- Label FUTURE data se: kya file mein future bug-fix aaya? ---
    future_bugfix_files = set(
        future_df[future_df["is_bugfix"] == True]["file"].unique()
    )
    past_features["future_bugfix"] = past_features["file"].isin(future_bugfix_files).astype(int)

    # Sirf reliable files rakho (kam se kam 3 commits past mein)
    past_features = past_features[past_features["total_commits"] >= 3].copy()

    return past_features

if __name__ == "__main__":
    feats = build_temporal_features()
    feats.to_csv("file_features_temporal.csv", index=False)
    print(feats[["file", "total_commits", "bugfix_ratio", "future_bugfix"]].head(10))
    print(f"\nTotal files: {len(feats)}")
    print("\nLabel distribution:")
    print(feats["future_bugfix"].value_counts())