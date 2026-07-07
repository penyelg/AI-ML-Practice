import argparse
from pathlib import Path

import pandas as pd

from google_fact_check import flatten_claims, search_fact_checks


OUTPUT_PATH = Path("dataset/google_fact_checks.csv")


def collect_queries(queries, language_code, max_age_days, page_size):
    rows = []
    for query in queries:
        print(f"Searching fact checks for: {query}")
        claims = search_fact_checks(
            query=query,
            language_code=language_code,
            max_age_days=max_age_days,
            page_size=page_size,
        )
        rows.extend(flatten_claims(claims))
    return rows


def main():
    parser = argparse.ArgumentParser(
        description="Collect recent fact-check claims from Google Fact Check Tools API."
    )
    parser.add_argument("queries", nargs="+", help="Search terms or claims to collect.")
    parser.add_argument("--language", default="en", help="Language code, such as en or tl.")
    parser.add_argument("--max-age-days", type=int, default=365)
    parser.add_argument("--page-size", type=int, default=10)
    parser.add_argument("--output", default=str(OUTPUT_PATH))
    args = parser.parse_args()

    rows = collect_queries(
        queries=args.queries,
        language_code=args.language,
        max_age_days=args.max_age_days,
        page_size=args.page_size,
    )

    if not rows:
        print("No fact-check results found.")
        return

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    new_data = pd.DataFrame(rows)
    if output.exists():
        existing = pd.read_csv(output)
        data = pd.concat([existing, new_data], ignore_index=True)
    else:
        data = new_data

    data = data.drop_duplicates(subset=["text", "url"]).reset_index(drop=True)
    data.to_csv(output, index=False)

    usable = data[data["label"].isin(["Fake", "Real"])]
    print(f"Saved {len(data)} total fact-check rows to {output}")
    print(f"Usable for training: {len(usable)} rows labeled Fake or Real")


if __name__ == "__main__":
    main()
