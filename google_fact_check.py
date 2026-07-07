import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen


API_URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
FALSE_WORDS = (
    "false",
    "fake",
    "misleading",
    "incorrect",
    "wrong",
    "hoax",
    "pants on fire",
    "scam",
)
TRUE_WORDS = (
    "true",
    "correct",
    "accurate",
)


def get_api_key():
    return os.environ.get("GOOGLE_FACT_CHECK_API_KEY", "").strip()


def rating_to_label(rating):
    normalized = str(rating or "").strip().lower()
    if not normalized:
        return "Unclear"

    if any(word in normalized for word in FALSE_WORDS):
        return "Fake"

    if any(word in normalized for word in TRUE_WORDS):
        return "Real"

    return "Unclear"


def search_fact_checks(
    query,
    api_key=None,
    language_code="en",
    max_age_days=365,
    page_size=5,
):
    api_key = api_key or get_api_key()
    if not api_key:
        raise ValueError("Missing GOOGLE_FACT_CHECK_API_KEY environment variable.")

    params = {
        "key": api_key,
        "query": query,
        "languageCode": language_code,
        "maxAgeDays": max_age_days,
        "pageSize": page_size,
    }
    url = f"{API_URL}?{urlencode(params)}"

    try:
        with urlopen(url, timeout=20) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        message = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Google Fact Check API error {error.code}: {message}") from error
    except URLError as error:
        raise RuntimeError(f"Could not reach Google Fact Check API: {error.reason}") from error

    return payload.get("claims", [])


def flatten_claims(claims):
    rows = []
    for claim in claims:
        reviews = claim.get("claimReview") or [{}]
        for review in reviews:
            publisher = review.get("publisher") or {}
            rating = review.get("textualRating", "")
            rows.append(
                {
                    "text": claim.get("text", ""),
                    "label": rating_to_label(rating),
                    "rating": rating,
                    "claimant": claim.get("claimant", ""),
                    "claimDate": claim.get("claimDate", ""),
                    "reviewDate": review.get("reviewDate", ""),
                    "publisher": publisher.get("name", ""),
                    "publisherSite": publisher.get("site", ""),
                    "title": review.get("title", ""),
                    "url": review.get("url", ""),
                }
            )
    return rows
