"""Mark good gifts for each query with an LLM. Run: python label_gifts.py
Needs gifts.csv and GEMINI_API_KEY. Saves tests.json.
"""
import json
import time
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
import pandas as pd

# Load the env variables
load_dotenv()

QUERIES = [
    "dad who loves gardening",
    "mom who enjoys cooking new dishes",
    "teenager who plays video games",
    "friend who reads mystery novels",
    "brother who goes to the gym daily",
    "sister who likes painting and crafts",
    "colleague who travels often for work",
    "child who loves building things",
    "grandmother who likes a cosy evening at home",
    "friend who is always listening to music",
    "wife who needs to relax after stressful days",
    "husband who loves gadgets",
    "college student moving into a hostel",
    "neighbour who likes decorating the house",
    "kid who is curious about science and space",
    "uncle who loves making tea and coffee",
    "someone who wants to start journaling",
    "cousin who enjoys board games with family",
    "dad who loves gardening but hates gadgets",
    "friend who does not like reading but loves the outdoors",
]

gifts = pd.read_csv("data/gifts.csv").fillna("")
catalog = "\n".join(
    f"{i}. {name}: {desc}"
    for i, (name, desc) in enumerate(zip(gifts["name"], gifts["description"]))
)
client = genai.Client()
tests = {}

for query in QUERIES:
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=(
            f"Gifts:\n{catalog}\n\nPerson: {query}\n"
            "Return only a JSON array of the numbers of all gifts that clearly suit this person."
        ),
        config=types.GenerateContentConfig(response_mime_type = "application/json")
    )
    text = response.text
    picks = json.loads(text[text.find("["): text.rfind("]") + 1])
    tests[query] = [gifts["name"].iloc[i] for i in picks if 0 <= i < len(gifts)]
    print(f"{len(tests[query]):3d}  {query}")
    time.sleep(10)  # stay within free-tier rate limits

with open("tests.json", "w") as f:
    json.dump(tests, f, indent=2)