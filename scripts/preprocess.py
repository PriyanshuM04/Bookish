"""One-time preprocessing: data/raw/books_raw.csv -> data/processed/books_features.csv"""

import json
import os
import re
import time
import unicodedata
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from langdetect import detect, DetectorFactory

DetectorFactory.seed = 0

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/books_raw.csv"
MANUAL_THEMES = ROOT / "data/lists/manual_themes.csv"
CACHE = ROOT / "data/processed/llm_cache.json"
OUTPUT = ROOT / "data/processed/books_features.csv"

load_dotenv(ROOT / ".env")
KEY = os.getenv("GOOGLE_BOOKS_KEY")
GEMINI_KEY = os.getenv("GEMINI_API_KEY")

df = pd.read_csv(RAW)
print("Raw rows:", len(df))


# ---------- Remove collections and foreign editions ----------

def mismatch(desc):
    letters = [c for c in desc if c.isalpha()]
    if len(letters) < 50:
        return False
    deva = sum("\u0900" <= c <= "\u097F" for c in letters) / len(letters)
    return deva > 0.3 or detect(desc) != "en"


bad = (df["language"] == "en") & df["description"].fillna("").map(mismatch)

# English titles to keep even though their description is in another language
keep = ["Atomic Habits", "Sapiens", "The Intelligent Investor", "Do Epic Shit",
        "Homo Deus", "Steve Jobs", "The Brethren", "Origin",
        "The Da Vinci Code (Republish)", "The man with the golden gun",
        "Operation Rainbow", "Next", "Demian", "Eclipse"]

collections = df["title"].str.contains(
    r"(?i)gift set|boxed set|box set|collection$|trilogy|omnibus|\(pack\)|shrinkwrapped")
foreign = (bad & ~df["title"].isin(keep)) | df["title"].str.contains(
    r"^Harry Potter (?:y|e|und|et|og|och) |^El Hobbit")

df["needs_refetch"] = bad & df["title"].isin(keep)
df.loc[df["needs_refetch"], ["description", "cover_url"]] = None

print("Collections removed:", collections.sum())
print("Foreign editions removed:", (foreign & ~collections).sum())
df = df[~(collections | foreign)].copy()


# ---------- Clean titles ----------

FIX_TITLE = {
    "William Shakespeare Much Ado About Nothing Illustrated": "Much Ado About Nothing",
    "Macbeth by William Shakespeare (Amazon Classics Annotated Original Edition)": "Macbeth",
    "Through the Looking Glass by Lewis Carroll Illustrated Edition": "Through the Looking Glass",
    "The Death of Ivan Ilych by Leo Tolstoy Illustrated Edition": "The Death of Ivan Ilych",
    "Tarzan of the Apes Edgar Rice Burroughs (Illustrated)": "Tarzan of the Apes",
    "The Gods of Mars By Edgar Rice Burroughs (Illustrated)": "The Gods of Mars",
    "Twilight Tenth Anniversary/Life and Death Dual Edition": "Twilight",
    "Harry Potter and the Philosopher's Stone - Hufflepuff Edition":
        "Harry Potter and the Sorcerer's Stone",
}
BRACKET = r"(?i)\s*[\(\[][^\)\]]*(?:edition|illustrated|republish)[^\)\]]*[\)\]]"
SUFFIX = (r"(?i)\s*[-:]?\s*(?:\b(?:special|deluxe|illustrated|enhanced|and|collector's|"
          r"slytherin|read & listen)\s+)*\b(?:edition|illustrated(?: by the author)?)$")

df["title"] = (df["title"].replace(FIX_TITLE)
               .str.replace(BRACKET, "", regex=True)
               .str.replace(SUFFIX, "", regex=True).str.strip())


# ---------- Normalize authors ----------

FIX_AUTHOR = {
    "J. R. R. TOLKIEN": "J. R. R. Tolkien",
    "Sidney Sheldon, Bagshawe": "Sidney Sheldon, Tilly Bagshawe",
    "नरेन्द्र कोहली": "नरेंद्र कोहली",
    "भगवती चरण वर्मा": "भगवतीचरण वर्मा",
    "रवीन्द्रनाथ टैगोर": "रवींद्रनाथ टैगोर",
    "रामधारी सिंह ‘दिनकर’": "रामधारी सिंह दिनकर",
}


def fix_author(name):
    name = unicodedata.normalize("NFC", str(name)).strip()
    # C S Lewis, C.S. Lewis -> C. S. Lewis
    name = re.sub(r"\b([A-Za-z])(?:\.\s*|\s+|$)",
                  lambda m: m[1].upper() + ". ", name).strip()
    return FIX_AUTHOR.get(name, name)


df["authors"] = df["authors"].fillna("").map(fix_author)


# ---------- Remove duplicates, keeping the most complete copy ----------

df["filled"] = df[["description", "cover_url", "genres"]].notna().sum(axis=1)
df["key"] = df["title"].str.casefold()

before = len(df)
df = (df.sort_values("filled", ascending=False, kind="stable")
        .drop_duplicates(["key", "language"])
        .sort_index()
        .drop(columns=["filled", "key"]))
print("Duplicates removed:", before - len(df))


# ---------- Refetch bad or missing books ----------

def base(title):
    return re.split(r"[:(\[\-–|]", title)[0].strip().casefold()


def fetch_english(title, author):
    time.sleep(1)
    surname = author.split(",")[0].split()[-1]
    r = requests.get("https://www.googleapis.com/books/v1/volumes", timeout=30,
                     params={"q": f'intitle:"{title}" inauthor:"{surname}"',
                             "langRestrict": "en", "maxResults": 40, "key": KEY})
    if r.status_code != 200:
        print("Request failed:", r.status_code)
        return None
    for item in r.json().get("items", []):
        v = item["volumeInfo"]
        desc = v.get("description", "")
        cover = v.get("imageLinks", {}).get("thumbnail")
        if (base(v.get("title", "")) == base(title) and cover
                and len(desc) > 100 and detect(desc) == "en"):
            return {"description": desc,
                    "cover_url": cover.replace("http://", "https://"),
                    "genres": ", ".join(v.get("categories", [])) or None}


for i, row in df[df["needs_refetch"]].iterrows():
    found = fetch_english(row["title"], row["authors"])
    if found:
        df.loc[i, ["description", "cover_url"]] = [found["description"], found["cover_url"]]
        df.loc[i, "needs_refetch"] = False
    else:
        print("Not found:", row["title"])

new_rows = []
for title in ["Harry Potter and the Chamber of Secrets",
              "Harry Potter and the Prisoner of Azkaban",
              "Harry Potter and the Order of the Phoenix"]:
    if title in df["title"].values:
        continue
    found = fetch_english(title, "J. K. Rowling")
    if found:
        new_rows.append({"title": title, "authors": "J. K. Rowling",
                         "language": "en", "needs_refetch": False, **found})
    else:
        print("Not found:", title)

if new_rows:
    df = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)

MANUAL_DESC = {
    "The Intelligent Investor": "A guide to value investing that covers long-term strategy, "
        "margin of safety, market behaviour and the discipline an investor needs.",
    "Do Epic Shit": "A collection of short reflections on money, work, success, failure "
        "and relationships.",
}
for title, desc in MANUAL_DESC.items():
    df.loc[df["title"] == title, ["description", "needs_refetch"]] = [desc, False]


# ---------- Genres and manual themes ----------

# First match wins
RULES = [
    ("Unknown", r"young adult nonfiction|antiques"),
    ("Children", r"juvenile|children"),
    ("Young Adult", r"young adult"),
    ("Mystery & Thriller", r"detective|mystery|suspense"),
    ("Fiction", r"\bfiction|stories|upanyas|novels\b|satire|humor|fantasy|horror|tales"),
    ("Poetry", r"poetry|ghazal"),
    ("Drama", r"drama|plays|theater"),
    ("Biography", r"biograph|^authors"),
    ("Self-help", r"self-help|body, mind|family & relationships"),
    ("Business", r"business & economics"),
    ("Religion & Philosophy", r"religion|philosophy$|hindu|jainism|buddhist|vaishnav|deity"),
    ("History & Society", r"history|politic|social science|^law$|true crime"),
    ("Science", r"^science$|psychology|genetics"),
    ("Language & Education", r"language|education|reference|philology|study aids"),
    ("Literature", r"literature|literary"),
]


def map_genre(raw):
    if pd.isna(raw):
        return "Unknown"
    return next((name for name, p in RULES if re.search(p, raw.lower())), "Other")


df["genre_clean"] = df["genres"].map(map_genre)

manual = pd.read_csv(MANUAL_THEMES).set_index("title")
hit = df["title"].isin(manual.index) & (df["language"] == "hi")
df.loc[hit, "themes"] = df.loc[hit, "title"].map(manual["themes"])
df.loc[hit, "genre_clean"] = df.loc[hit, "title"].map(manual["genre"])
print("Manual themes added:", hit.sum())


# ---------- LLM enrichment (cached) ----------

URL = ("https://generativelanguage.googleapis.com/v1beta/models/"
       "gemini-3.1-flash-lite:generateContent")

PROMPT = """For each book, return a JSON array of objects with these keys:
id: same as the input
themes: 5-8 short English tags, comma separated
genre: one of Romance, Thriller, Mystery, Fantasy, Sci-Fi, Horror, Historical,
Social, Children, Poetry, Drama, Non-fiction
title_roman: a non-English-script title written in English letters, else ""
If you do not reliably know the book and the description is not enough,
set themes and genre to "unknown". Never invent a plot.
Books:
"""


def ask_gemini(books):
    body = {"contents": [{"parts": [{"text": PROMPT + json.dumps(books, ensure_ascii=False)}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0}}
    r = requests.post(URL, json=body, headers={"x-goog-api-key": GEMINI_KEY}, timeout=120)
    r.raise_for_status()
    return json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])


def key_of(row):
    return f"{row['title']}|{row['language']}"


cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
todo = [row for _, row in df.iterrows() if key_of(row) not in cache]
print("Books to send to Gemini:", len(todo))

for start in range(0, len(todo), 20):
    batch = todo[start:start + 20]
    books = [{"id": i, "title": r["title"], "author": r["authors"],
              "description": str(r["description"])[:500] if pd.notna(r["description"]) else ""}
             for i, r in enumerate(batch)]
    try:
        for item in ask_gemini(books):
            cache[key_of(batch[int(item["id"])])] = item
    except (requests.RequestException, KeyError, ValueError, IndexError) as e:
        print("Stopped:", e)
        break
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Cached books:", len(cache))
    time.sleep(10)

missing = sum(key_of(r) not in cache for _, r in df.iterrows())
if missing > 20:
    raise SystemExit(f"{missing} books not processed. Run again later.")

res = pd.DataFrame([cache.get(key_of(r), {}) for _, r in df.iterrows()], index=df.index)
res = res.reindex(columns=["themes", "genre", "title_roman"]).replace({"unknown": None, "": None})

df["themes"] = df["themes"].fillna(res["themes"])
df["title_roman"] = res["title_roman"]

# Replace only uninformative genres with the LLM's genre
weak = df["genre_clean"].isin(["Fiction", "Other", "Unknown", "Literature"]) & res["genre"].notna()
df.loc[weak, "genre_clean"] = res.loc[weak, "genre"]


# ---------- Book type ----------

TYPES = {
    "Fiction": ["Fiction", "Children", "Young Adult", "Mystery & Thriller", "Social",
                "Historical", "Romance", "Thriller", "Mystery", "Fantasy", "Sci-Fi", "Horror"],
    "Non-fiction": ["Non-fiction", "Biography", "Self-help", "Business", "Science",
                    "Religion & Philosophy", "History & Society", "Language & Education"],
    "Poetry & Drama": ["Poetry", "Drama"],
}
lookup = {genre: kind for kind, genres in TYPES.items() for genre in genres}
df["type"] = df["genre_clean"].map(lookup).fillna("Unknown")


# ---------- Final filters and save ----------

# Exam-preparation books
EXAM = r"(?i)MPPSC|UPSC|prelims|solved papers|YCT|परीक्षा|प्रश्न ?पत्र"
exam = df["title"].str.contains(EXAM) | df["authors"].str.contains(EXAM)

# Foreign editions still labelled as English
FOREIGN = r"^(?:El retorno del rey|El Ultimo Heroe|La Noche Del|Cinquante Nuances|Liberado)"
df = df[~(exam | df["title"].str.contains(FOREIGN))].copy()

# Romanized titles are only needed for Devanagari or Arabic script titles
non_latin = df["title"].str.contains(r"[\u0900-\u097F\u0600-\u06FF]")
df.loc[~non_latin, "title_roman"] = None

df.to_csv(OUTPUT, index=False)
print("Saved:", df.shape)
print(df["type"].value_counts())