import joblib

from google_fact_check import flatten_claims, get_api_key, search_fact_checks

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

text = input("Enter news/post text: ")

if not text.strip():
    raise SystemExit("Please enter some text to classify.")

text_vector = vectorizer.transform([text])

prediction = model.predict(text_vector)[0]
confidence = model.predict_proba(text_vector).max() * 100

print("Prediction:", prediction)
print("Confidence:", round(confidence, 2), "%")

api_key = get_api_key()
if api_key:
    try:
        claims = search_fact_checks(text, api_key=api_key, page_size=3)
        fact_checks = flatten_claims(claims)
    except RuntimeError as error:
        print("Fact check lookup failed:", error)
    else:
        if fact_checks:
            print("\nRelated fact checks:")
            for item in fact_checks[:3]:
                print("-", item["label"], "|", item["rating"], "|", item["publisher"])
                print(" ", item["title"] or item["text"])
                print(" ", item["url"])
        else:
            print("\nNo related Google fact-check results found.")
else:
    print("\nSet GOOGLE_FACT_CHECK_API_KEY to enable Google fact-check lookup.")
