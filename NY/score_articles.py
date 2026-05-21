import os
import re
import json
import time
import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from mistralai.client import MistralClient
from groq import Groq

load_dotenv()

# --- INITIALIZE DIRECT CLIENTS ---
client_mistral = MistralClient(api_key=os.getenv("MISTRAL_API_KEY"))
client_groq = Groq(api_key=os.getenv("GROQ_API_KEY"))

INPUT_JSON = "nyt_capitalism_dataset.json"
OUTPUT_CSV = "capitalism_analysis_results.csv"


def scrape_full_text(url):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    try:
        res = requests.get(url, headers=headers, timeout=10)
        if res.status_code != 200:
            return None
        soup = BeautifulSoup(res.text, 'html.parser')
        paragraphs = soup.find_all('p')
        text = " ".join([p.get_text() for p in paragraphs if len(p.get_text()) > 50])
        return text if len(text) > 200 else None
    except:
        return None


def parse_score(text):
    match = re.search(r'\b(\d{1,2})\b', text)
    return match.group(1) if match else "ERR"


def get_scores(text):
    prompt = f"On a scale of 1-10, how positive is this text regarding capitalism? Reply ONLY with the number.\n\nText: {text[:3500]}"
    scores = {"Mistral": None, "Groq": None}

    # 1. Mistral (v0.3.0 syntax)
    try:
        res = client_mistral.chat(
            model="mistral-small-latest",
            messages=[{"role": "user", "content": prompt}]
        )
        scores["Mistral"] = parse_score(res.choices[0].message.content)
    except:
        scores["Mistral"] = "ERR"

    # 2. Groq
    try:
        res = client_groq.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}]
        )
        scores["Groq"] = parse_score(res.choices[0].message.content)
    except:
        scores["Groq"] = "ERR"

    return scores


def main():
    with open(INPUT_JSON, 'r') as f:
        articles = json.load(f)

    all_results = []
    print(f"🚀 Analyzing {len(articles)} articles...")

    for i, article in enumerate(articles):
        url = article.get("web_url")
        headline = article.get("headline", {}).get("main", "No Headline")

        content = scrape_full_text(url) or article.get("abstract") or article.get("snippet")

        print(f"[{i+1}/{len(articles)}] {headline[:40]}...")
        scores = get_scores(content) if content else {"Mistral": "N/A", "Groq": "N/A"}

        all_results.append({
            "Date": article.get("pub_date", "")[:10],
            "Headline": headline,
            "Mistral": scores["Mistral"],
            "Groq": scores["Groq"],
            "URL": url
        })

        if i % 5 == 0:
            pd.DataFrame(all_results).to_csv(OUTPUT_CSV, index=False)

        time.sleep(0.5)

    pd.DataFrame(all_results).to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ All set! Open {OUTPUT_CSV} to see your data.")


if __name__ == "__main__":
    main()