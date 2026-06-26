from pydriller import Repository
import pandas as pd
import re

BUG_KEYWORDS = re.compile(r"\b(fix|bug|error|issue|crash|defect|patch)\b", re.IGNORECASE)

def mine_repo(repo_path):
    rows = []
    for commit in Repository(repo_path).traverse_commits():
        is_bugfix = bool(BUG_KEYWORDS.search(commit.msg))
        for mod in commit.modified_files:
            if not mod.new_path or not mod.new_path.endswith(".py"):
                continue
            rows.append({
                "commit_hash": commit.hash,
                "date": commit.committer_date,
                "file": mod.new_path,
                "added": mod.added_lines,
                "removed": mod.deleted_lines,
                "author": commit.author.email,
                "is_bugfix": is_bugfix,
            })
    return pd.DataFrame(rows)

if __name__ == "__main__":
    df = mine_repo("requests")
    df.to_csv("raw_commits.csv", index=False)
    print(df.head())
    print(f"\nTotal rows: {len(df)}")