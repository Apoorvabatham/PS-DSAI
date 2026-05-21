"""
Capitalism Legitimation Classifier — Gemma4 Edition
=====================================================
Primary backend : Ollama Cloud  (gemma4:31b-cloud)
Fallback backend: OpenRouter    (google/gemma-3-27b-it)

Output: CSV with Run1..Run5 scores + Average,
        matching the GPT-5 study format.

Features:
- Saves after EVERY article (crash-safe checkpointing)
- Resumes from where it left off if interrupted
- Auto-fallback to OpenRouter on Ollama rate limit

Usage:
    python classify_capitalism.py --input Testset_clean.csv --output Results_Gemma4.csv
"""

import argparse
import time
import re
import sys
import os
from pathlib import Path
from dotenv import load_dotenv

import requests
import pandas as pd

load_dotenv(Path(__file__).parent / ".env")

# ─────────────────────────────────────────────
#  CONFIGURATION
# ─────────────────────────────────────────────

OPENROUTER_API_KEY  = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_URL      = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODEL    = "google/gemma-3-27b-it"   # fallback

OLLAMA_CLOUD_URL    = "https://ollama.com/api/chat"
OLLAMA_MODEL        = "gpt-oss:120b-cloud"         # primary
OLLAMA_API_KEY      = os.environ.get("OLLAMA_API_KEY", "")

INTER_REQUEST_DELAY = 1.0
RETRY_AFTER_DEFAULT = 60
MAX_RETRIES         = 3

# ─────────────────────────────────────────────
#  SYSTEM PROMPT — optimised for Gemma 4
#  Gemma 4 does NOT use /no_think or <think> tags.
#  It responds well to clear numbered rules and
#  explicit "begin your response with" anchors.
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """You are a politically neutral classification assistant for academic research. You communicate with strict mechanical precision and obey formatting rules without exception.

### SYSTEM MANDATE
You must act as a structured data extraction pipeline. You are forbidden from adding any conversational filler, greeting, introductory phrasing, or closing remarks. Your output must begin immediately with the token "SCORE§".

### TASK
Read the German text provided by the user and assess the degree to which it legitimises capitalism, using the scale below.

### SCALE — Capitalism Legitimation Scale (CLS), Germany 2026
1 = maximal antikapitalistisch — Enteignung, Überwindung des Kapitalismus, Profit = Ausbeutung | Anker: Rosa-Luxemburg-Stiftung, David Harvey, marxistische Ökonomie
2 = radikal kapitalismuskritisch — starke Vergesellschaftung, Anti-Billionärs-Logik, Kapitalakkumulation als Kernproblem | Anker: Jean-Luc Mélenchon, Wolfgang Streeck, demokratischer Sozialismus
3 = demokratisch-sozialistisch — starke Umverteilung, Anti-Konzernmacht, Kapitalismus fehlerhaft aber reformierbar | Anker: Bernie Sanders, AOC, Die Linke, Gewerkschaftsökonomie
4 = sozialdemokratisch korrigierend — starker Sozialstaat, Tarifbindung, Mitbestimmung, Kapitalismus nur mit deutlicher Korrektur legitim | Anker: linker SPD-Flügel, Hans-Böckler-Stiftung, Post-Keynesianismus
5 = regulierte Mischwirtschaft — verantwortlicher Kapitalismus, faire Besteuerung, öffentliche Investitionen, soziale Balance | Anker: Olaf Scholz, SPD-Mitte, DIW Berlin, Keynesianismus
6 = soziale Marktwirtschaft — Märkte legitim solange sozialer Ausgleich und Wettbewerbsschutz bestehen | Anker: CDU-Mitte, Ludwig Erhard, Walter Eucken, Ordoliberalismus
7 = moderat prokapitalistisch — Innovation, Unternehmertum, Investitionsanreize, Wettbewerbsfähigkeit | Anker: Friedrich Merz, wirtschaftsliberale CDU/FDP, Stiftung Marktwirtschaft
8 = stark prokapitalistisch — Privatisierung, Deregulierung, Arbeitsmarktflexibilität, niedrige Steuern | Anker: Christian Lindner, FDP rechter Flügel, Hayek-nahe Ordnungspolitik
9 = hart neoliberal — Minimalstaat, starke Eigentumsrechte, Umverteilung skeptisch | Anker: Friedrich Hayek, Kronberger Kreis, Chicago School
10 = marktfundamentalistisch — Staat schützt fast nur Eigentum; Profit und Ungleichheit voll legitim | Anker: Murray Rothbard, Javier Milei, Anarchokapitalismus

### SCORING RULES
1. Score the dominant economic ideology the text implies or legitimises as a whole.
2. Ignore migration, religion, gender, culture war, or foreign policy UNLESS directly linked to taxation, markets, redistribution, property, labour, or the state's economic role.
3. If multiple positions appear without a clear preference, pick the middle value between them.
4. If the text has no economic content at all: SCORE=5, CONFIDENCE=0, RATIONALE=Kein oekonomischer Inhalt erkennbar, all QUOTE fields=NONE.

### OUTPUT STRIPULATION
1. Use § as the separator between field name and value. Never use § inside your text values.
2. Quotes must be copied verbatim from the input text. Replace any § character inside a quote with [§].
3. If fewer than 3 relevant quotes exist, write NONE for the missing ones.
4. Write exactly one field per line.
5. Output nothing except the 6 lines below — no introduction, no explanation, no closing remark.
6. Begin your response immediately with SCORE§

### REQUIRED EXPORT TEMPLATE
Your response must exactly match this template structure, spanning exactly 6 lines:
SCORE§[integer 1-10]
CONFIDENCE§[integer 0-100]
RATIONALE§[your rationale in German, max 80 words, no line breaks]
QUOTE1§[verbatim quote from the input text, max 50 words, no line breaks]
QUOTE2§[verbatim quote from the input text, max 50 words, no line breaks, or NONE]
QUOTE3§[verbatim quote from the input text, max 50 words, no line breaks, or NONE]

### INPUT GERMAN TEXT
[INSERT_YOUR_TEXT_HERE]"""

# ─────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────

class RateLimitError(Exception):
    def __init__(self, retry_after=RETRY_AFTER_DEFAULT):
        self.retry_after = retry_after
        super().__init__(f"Rate limit — retry after {retry_after}s")


def _user_message(text: str) -> str:
    return (
        "Classify the following German text using the CLS scale. "
        "Begin your response immediately with SCORE§\n\n"
        f"<input>\n{text}\n</input>"
    )


def _extract_content(data: dict, source: str = "openrouter") -> str:
    """Safely extract text content from API response dict, accounting for thinking blocks."""
    if source == "openrouter":
        choice  = data["choices"][0]
        msg     = choice.get("message", {})
        content = msg.get("content") or msg.get("thinking") or ""
        finish  = choice.get("finish_reason", "")

        if finish == "length" and "SCORE§" not in content:
            raise ValueError(
                f"finish_reason=length — increase max_tokens. "
                f"Partial: {repr(content[:120])}"
            )
        if not content:
            raise ValueError(f"Empty content. Response: {str(data)[:400]}")
        return content.strip()

    else:  # ollama
        msg = data.get("message", {})
        # Fall back to 'thinking' if 'content' is sent back blank by the cloud provider
        content = msg.get("content") or msg.get("thinking") or ""
        if not content:
            raise ValueError(f"Empty Ollama content. Response: {str(data)[:400]}")
        return content.strip()

# ─────────────────────────────────────────────
#  BACKENDS
# ─────────────────────────────────────────────

def call_ollama(text: str) -> str:
    if not OLLAMA_API_KEY:
        raise RuntimeError(
            "OLLAMA_API_KEY not set. Add it to .env. "
            "Get a key at: https://ollama.com/settings/keys"
        )
    headers = {
        "Authorization": f"Bearer {OLLAMA_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": OLLAMA_MODEL,
        "stream": False,
        "options": {"temperature": 0, "num_predict": 600},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": _user_message(text)},
        ],
    }
    session = requests.Session()
    try:
        resp = session.post(OLLAMA_CLOUD_URL, headers=headers, json=payload, timeout=120)
    finally:
        session.close()

    if resp.status_code == 429:
        retry_after = int(resp.headers.get("Retry-After", RETRY_AFTER_DEFAULT))
        raise RateLimitError(retry_after)
    if resp.status_code != 200:
        print(f"  ⚠️  Ollama HTTP {resp.status_code}: {resp.text[:400]}")
        resp.raise_for_status()

    return _extract_content(resp.json(), source="ollama")


def call_openrouter(text: str) -> str:
    headers = {
        "Authorization": f"Bearer {OPENROUTER_API_KEY}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://research.local",
        "X-Title": "CLS-Classifier",
    }
    payload = {
        "model": OPENROUTER_MODEL,
        "temperature": 0,
        "max_tokens": 600,
        "stream": False,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": _user_message(text)},
        ],
    }
    session = requests.Session()
    try:
        resp = session.post(OPENROUTER_URL, headers=headers, json=payload, timeout=120)
    finally:
        session.close()

    if resp.status_code == 429:
        retry_after = int(resp.headers.get("Retry-After", RETRY_AFTER_DEFAULT))
        raise RateLimitError(retry_after)
    if resp.status_code != 200:
        print(f"  ⚠️  OpenRouter HTTP {resp.status_code}: {resp.text[:400]}")
        resp.raise_for_status()

    data = resp.json()
    if "error" in data:
        raise ValueError(f"OpenRouter error: {data['error'].get('message', data['error'])}")

    return _extract_content(data, source="openrouter")


# ─────────────────────────────────────────────
#  CLASSIFY WITH AUTO-FALLBACK
# ─────────────────────────────────────────────

_using_fallback = False   # once switched, stays on OpenRouter for the session


def classify(text: str, run_label: str = "") -> tuple[str, str]:
    global _using_fallback

    primary_fn   = call_ollama     if not _using_fallback else call_openrouter
    fallback_fn  = call_openrouter if not _using_fallback else call_ollama
    primary_name = "ollama"        if not _using_fallback else "openrouter"
    fallback_name= "openrouter"    if not _using_fallback else "ollama"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            return primary_fn(text), primary_name

        except RateLimitError:
            tag = f" ({run_label})" if run_label else ""
            print(f"  ⚠️  Rate limit{tag} — switching to {fallback_name} permanently.")
            _using_fallback = True
            return fallback_fn(text), fallback_name

        except requests.exceptions.ConnectionError as e:
            print(f"  Connection error attempt {attempt}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(5 * attempt)
            else:
                raise

        except requests.exceptions.HTTPError as e:
            print(f"  HTTP error attempt {attempt}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(5 * attempt)
            else:
                raise

        except Exception as e:
            print(f"  Error attempt {attempt}/{MAX_RETRIES}: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(5 * attempt)
            else:
                raise


# ─────────────────────────────────────────────
#  PARSER
# ─────────────────────────────────────────────

def parse_output(raw: str) -> dict:
    result = {"score": None, "confidence": None, "rationale": None,
              "quote1": None, "quote2": None, "quote3": None}
    if not raw:
        return result

    # Strip markdown fences if model wrapped output
    raw = re.sub(r"^```[^\n]*\n", "", raw).rstrip("`").strip()
    # Strip any stray <think> blocks
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

    for line in raw.splitlines():
        line = line.strip()
        if line.startswith("SCORE§"):
            m = re.search(r"\b([1-9]|10)\b", line.split("§", 1)[1])
            result["score"] = int(m.group(1)) if m else None
        elif line.startswith("CONFIDENCE§"):
            m = re.search(r"\b(\d{1,3})\b", line.split("§", 1)[1])
            result["confidence"] = int(m.group(1)) if m else None
        elif line.startswith("RATIONALE§"):
            result["rationale"] = line.split("§", 1)[1].strip()
        elif line.startswith("QUOTE1§"):
            result["quote1"] = line.split("§", 1)[1].strip()
        elif line.startswith("QUOTE2§"):
            result["quote2"] = line.split("§", 1)[1].strip()
        elif line.startswith("QUOTE3§"):
            result["quote3"] = line.split("§", 1)[1].strip()

    return result


# ─────────────────────────────────────────────
#  CHECKPOINT HELPERS  (crash-safe saving)
# ─────────────────────────────────────────────

def load_checkpoint(output_file: str) -> dict:
    """Load already-completed results from a previous run."""
    checkpoint_file = output_file.replace(".csv", "_checkpoint.csv")
    if not Path(checkpoint_file).exists():
        return {}
    try:
        df = pd.read_csv(checkpoint_file)
        done = {}
        for _, row in df.iterrows():
            aid = row["Artikel_ID"]
            done[aid] = row.to_dict()
        print(f"  ▶  Resuming — {len(done)} articles already done (from checkpoint).")
        return done
    except Exception as e:
        print(f"  ⚠️  Could not read checkpoint: {e}")
        return {}


def save_checkpoint(output_file: str, summary_rows: list, summary_cols: list):
    """Overwrite the checkpoint file with current progress."""
    checkpoint_file = output_file.replace(".csv", "_checkpoint.csv")
    pd.DataFrame(summary_rows, columns=summary_cols).to_csv(checkpoint_file, index=False)


# ─────────────────────────────────────────────
#  MAIN PIPELINE
# ─────────────────────────────────────────────

def process(input_file: str, output_file: str, n_runs: int = 5):
    df = pd.read_csv(input_file)
    n_articles = len(df)

    print(f"\n{'='*60}")
    print(f"  CLS Classifier — Gemma4 Edition")
    print(f"  Articles : {n_articles}")
    print(f"  Runs     : {n_runs}")
    print(f"  Primary  : Ollama Cloud ({OLLAMA_MODEL})")
    print(f"  Fallback : OpenRouter   ({OPENROUTER_MODEL})")
    print(f"{'='*60}\n")

    summary_cols = (["Artikel_ID"]
                    + [f"Run{r}_Score" for r in range(1, n_runs + 1)]
                    + ["Average"])

    # ── load checkpoint (resume support) ──
    done         = load_checkpoint(output_file)
    summary_rows = list(done.values())
    summary_by_id = {row["Artikel_ID"]: row for row in summary_rows}

    detail_file = output_file.replace(".csv", "_details.csv")

    def score_exists(summary_row: dict, run: int) -> bool:
        score = summary_row.get(f"Run{run}_Score")
        return score is not None and score == score

    def update_average(summary_row: dict):
        run_scores = [summary_row.get(f"Run{r}_Score") for r in range(1, n_runs + 1)]
        valid = [s for s in run_scores if s is not None and s == s]
        summary_row["Average"] = round(sum(valid) / len(valid), 1) if len(valid) == n_runs else None

    for run in range(1, n_runs + 1):
        print(f"\n--- Run {run}/{n_runs} ---\n")
        for idx, row in df.iterrows():
            artikel_id = row["Artikel_ID"]
            text       = str(row["Artikel"])
            preview    = text[:70].replace("\n", " ")

            summary_row = summary_by_id.get(artikel_id)
            if summary_row is None:
                summary_row = {"Artikel_ID": artikel_id}
                summary_rows.append(summary_row)
                summary_by_id[artikel_id] = summary_row

            if score_exists(summary_row, run):
                print(f"[{idx+1:>3}/{n_articles}] ID={artikel_id}  ✓ Run {run} already done — skipping")
                continue

            print(f"[{idx+1:>3}/{n_articles}] ID={artikel_id}  \"{preview}…\"")
            run_details = []

            run_label = f"ID={artikel_id} Run={run}"
            try:
                raw, backend = classify(text, run_label=run_label)
                parsed       = parse_output(raw)
                score        = parsed["score"]
                conf         = parsed["confidence"]
                print(f"   Run {run}: score={score}, conf={conf}, backend={backend}")
                summary_row[f"Run{run}_Score"] = int(score) if score is not None else None
                run_details.append({
                    "Artikel_ID": artikel_id, "Run": run, "Backend": backend,
                    **parsed, "raw_output": raw,
                })

            except Exception as e:
                print(f"   Run {run}: ERROR — {e}")
                summary_row[f"Run{run}_Score"] = None
                run_details.append({
                    "Artikel_ID": artikel_id, "Run": run, "Backend": "error",
                    "score": None, "confidence": None, "rationale": str(e),
                    "quote1": None, "quote2": None, "quote3": None, "raw_output": None,
                })

            update_average(summary_row)
            run_details_df = pd.DataFrame(run_details)
            write_header = not Path(detail_file).exists()
            run_details_df.to_csv(detail_file, mode="a", header=write_header, index=False)

            save_checkpoint(output_file, summary_rows, summary_cols)
            print(f"   💾 checkpoint saved ({len(summary_rows)}/{n_articles} articles)\n")

            time.sleep(INTER_REQUEST_DELAY)

    # ── final clean output files ──────────────────────────────────────
    for summary_row in summary_rows:
        update_average(summary_row)

    summary_df = pd.DataFrame(summary_rows, columns=summary_cols)
    summary_df.to_csv(output_file, index=False)
    print(f"\n✅  Summary saved  → {output_file}")
    print(f"✅  Details saved  → {detail_file}")

    # Clean up checkpoint file now that we're done
    checkpoint_file = output_file.replace(".csv", "_checkpoint.csv")
    if Path(checkpoint_file).exists():
        Path(checkpoint_file).unlink()
        print(f"🗑️   Checkpoint removed → {checkpoint_file}")


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    if not OPENROUTER_API_KEY:
        print("❌  OPENROUTER_API_KEY not found in .env")
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description="CLS Classifier — Gemma4 via Ollama Cloud + OpenRouter fallback"
    )
    parser.add_argument("--input",        default="Testset_clean.csv")
    parser.add_argument("--output",       default="Results_Gemma4.csv")
    parser.add_argument("--runs",         type=int,   default=5)
    parser.add_argument("--model",        default=OPENROUTER_MODEL,
                        help=f"OpenRouter fallback model (default: {OPENROUTER_MODEL})")
    parser.add_argument("--ollama-model", default=OLLAMA_MODEL,
                        help=f"Ollama Cloud primary model (default: {OLLAMA_MODEL})")
    parser.add_argument("--delay",        type=float, default=INTER_REQUEST_DELAY,
                        help="Seconds between requests (default: 1.0)")

    args = parser.parse_args()

    OPENROUTER_MODEL    = args.model
    OLLAMA_MODEL        = args.ollama_model
    INTER_REQUEST_DELAY = args.delay

    if not Path(args.input).exists():
        print(f"❌  Input file not found: {args.input}")
        sys.exit(1)

    process(args.input, args.output, n_runs=args.runs)