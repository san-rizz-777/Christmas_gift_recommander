"""Clean the gift data and add features. Run: python preprocess.py
Reads data/gifts_backup.csv (your untouched copy), writes data/gifts_clean.csv.
"""
import html
import os
import re
import unicodedata

import pandas as pd

SOURCE = "data/gifts_backup.csv" if os.path.exists("data/gifts_backup.csv") else "data/gifts_amazon.csv"
JUNK = (r"\b(?:refills?|replacement|spare parts?|adapter|charger|screws?|fertilizer|cat litter|poop|"
        r"cleaner|toner|staples|pest|insect killer|weed killer|trash bags?|disinfectant)\b")
MARKETING = r"\b(?:best seller|100% satisfaction|money back|guaranteed?|warranty|free shipping|hot sale|upgraded)\b"
INTERESTS = {
    "gardening": r"garden|plant|seeds?\b|planter", "cooking": r"cook|bak(?:e|ing)|kitchen|recipe|spice",
    "gaming": r"gam(?:e|ing)|playstation|xbox|nintendo", "music": r"music|guitar|piano|ukulele|drum",
    "art and craft": r"paint|craft|draw|sketch|knit|crochet", "fitness": r"fitness|gym|yoga|exercise|workout",
    "outdoors": r"camp|hik(?:e|ing)|fishing|outdoor", "pets": r"\b(?:dogs?|cats?|pets?)\b",
    "tea and coffee": r"\b(?:tea|coffee)\b", "stationery": r"journal|notebook|\bpens?\b|planner",
    "science": r"science|\bstem\b|robot|space|telescope", "building": r"building|blocks|construction set",
    "home decor": r"decor|candle|ornament|lamp", "travel": r"travel|luggage|backpack",
}

# strips HTML, links, emojis, marketing phrases
def clean_text(value) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(str(value)))
    text = re.sub(r"<[^>]+>|https?://\S+", " ", text)          # HTML and links
    text = re.sub(r"[\U00010000-\U0010ffff★☆✅✔●•■◆【】]", " ", text)  # emojis, symbols
    text = re.sub(MARKETING, " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()

# shortens long product names and descriptions
def short_name(name: str) -> str:
    name = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", clean_text(name))  # drop bracketed details
    name = re.split(r"\s[-|]\s|[,;|]", name)[0]                    # keep the main part
    return " ".join(name.split()[:10])

# Extracting age_group from some keyword in product description
def age_group(text: str) -> str:
    if re.search(r"\b(?:kids?|child(?:ren)?|toddlers?|baby|boys|girls|ages? [2-9]\b)", text):
        return "child"
    if re.search(r"\bteen(?:s|ager)?\b", text):
        return "teen"
    if re.search(r"\b(?:adults?|men|women|dad|mom)\b", text):
        return "adult"
    return "any"


def report(step: str, frame: pd.DataFrame):
    print(f"{step:<28}{len(frame):>6} rows")


df = pd.read_csv(SOURCE).dropna(subset=["name", "price"]).fillna("")
report("loaded", df)

#  cleaning
df = df[~df["name"].str.contains(JUNK, case=False, regex=True)]
report("junk removed", df)

df["name"] = df["name"].map(short_name)
df["description"] = df["description"].map(clean_text).map(lambda t: " ".join(t.split()[:60]))
df = df[(df["name"].str.len() > 3) & (df["description"].str.split().str.len() >= 8)]
report("weak text removed", df)

key = df["name"].str.lower().str.replace(r"[^a-z ]", "", regex=True).str.split().str[:5].str.join(" ")
df = df[~key.duplicated()]
report("near-duplicates removed", df)

df["price"] = pd.to_numeric(df["price"], errors="coerce")
df = df[df["price"].between(100, 15000)].copy()
report("odd prices removed", df)

# feature engineering
text = (df["name"] + " " + df["description"] + " " + df["tags"]).str.lower()
df["age_group"] = text.map(age_group)
df["interests"] = text.map(lambda t: ", ".join(k for k, p in INTERESTS.items() if re.search(p, t)))
df["category"] = df["interests"].str.split(", ").str[0].replace("", "other")
df["price_band"] = pd.cut(df["price"], [0, 700, 2500, 1e9], labels=["budget", "mid-range", "premium"])

# Keep the most specific tags, then add the new signals so search can use them
tags = df["tags"].str.lower().str.split(", ").str[-3:].str.join(", ")
extra = df["age_group"].replace("any", "")
df["tags"] = [", ".join(p for p in parts if p) for parts in zip(tags, df["interests"], extra)]

df = df.drop_duplicates("name")
df.to_csv("data/gifts_clean.csv", index=False)
report("saved to gifts_clean.csv", df)
print(df["category"].value_counts().to_string())