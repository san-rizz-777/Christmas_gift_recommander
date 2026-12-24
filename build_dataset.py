"""
Generate gifts.csv with an LLM.
"""
import json
import os
from google import genai
from google.genai import types, errors
import pandas as pd
from dotenv import load_dotenv

# Load the env variables
load_dotenv()

MODEL = "gemini-3.5-flash-lite"
CATEGORIES = [
    "gardening", "cooking", "tech", "books", "fitness", "art and craft",
    "travel", "music", "games", "home decor", "kids", "self-care",
]
PER_CATEGORY = 15
CHECKPOINT = "gifts_checkpoint.jsonl"  # one JSON object per line, appended per category

client = genai.Client()
sys_prompt = f"""
You create data for a Christmas gift recommender used by shoppers in India.
Each record will be turned into an embedding and matched against a description
of a person, so say clearly who would enjoy the gift and why.

For each request, return only a JSON array. Each item has:
- "name": a short, specific product type, without brand names
- "description": 1-2 sentences covering what it is, plus the interests,
  personality or situation it suits
- "price": a realistic typical price in Indian rupees, as a number
- "age_group": "child", "teen", "adult", "senior" or "any"
- "tags": 3-5 lowercase keywords in one comma-separated string

Vary the price range, age group and type of gift, including experiences and
handmade ideas. Each item must be clearly different from the others.
Avoid vague phrases such as "perfect for anyone".
"""


def generate(category: str) -> list[dict]:
    prompt = f"""List {PER_CATEGORY} different Christmas gift ideas for the category "{category}".
Return only a JSON array. Each item has:
  "name": short gift name
  "description": one or two sentences on what it is and who would enjoy it
  "price": typical price in Indian rupees, as a number
  "tags": 3 to 5 keywords in one comma-separated string
Mix cheap and expensive items, and include some less obvious ideas."""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=sys_prompt,
            thinking_config=types.ThinkingConfig(
                thinking_level=types.ThinkingLevel.MEDIUM,
            ),
            max_output_tokens=4000,
        ),
    )
    text = response.text
    items = json.loads(text[text.find("["): text.rfind("]") + 1])
    for item in items:
        item["category"] = category
    return items


def load_checkpoint() -> list[dict]:
    """Read items already generated in earlier runs (survives crashes)."""
    if not os.path.exists(CHECKPOINT):
        return []
    rows = []
    with open(CHECKPOINT) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def save_checkpoint(rows: list[dict]) -> None:
    """Persist all rows so a crash loses at most the current category."""
    with open(CHECKPOINT, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_csv(rows: list[dict]) -> pd.DataFrame:
    """Filter, dedupe and (re)write gifts.csv; called after every category."""
    os.makedirs('data', exist_ok=True)
    df = pd.DataFrame(rows)
    df = df[df["name"].notna() & df["description"].notna()]
    df = df[~df["name"].str.lower().str.strip().duplicated()]
    df.to_csv("gifts.csv", index=False)
    return df


# Resume from checkpoint: categories already present are skipped
rows = load_checkpoint()
done_categories = {r.get("category") for r in rows}
print(f"Checkpoint has {len(rows)} items across {len(done_categories)} categories")

for category in CATEGORIES:
    if category in done_categories:
        print(f"skip (checkpoint): {category}")
        continue
    try:
        new_items = generate(category)
        rows += new_items
        done_categories.add(category)
        save_checkpoint(rows)   # durable per category
        df = write_csv(rows)    # gifts.csv stays valid even if a later call fails
        print(f"done: {category} (total {len(df)} gifts)")
    except (errors.APIError, json.JSONDecodeError) as error:
        print(f"skipped {category}: {error}")

if not rows:
    raise SystemExit("Nothing was generated. Check the API key and the errors above.")

# Build the dataframe
df = write_csv(rows)

print(f"\nSaved {len(df)} gifts to gifts.csv")
print(df.groupby("category")["price"].describe())