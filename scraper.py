import json
import os
import time
import random
from pathlib import Path
from typing import List, Optional

import pandas as pd
import requests
from bs4 import BeautifulSoup
from playwright.sync_api import sync_playwright
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

# 1. Define strict schema for extraction
class RaceEvent(BaseModel):
    event_name: str = Field(description="Official name of the race or walking event")
    organiser: str = Field(description="Organising body or company name")
    date_iso: Optional[str] = Field(description="Event start date in YYYY-MM-DD format")
    location: str = Field(description="Start town/region in the UK")
    terrain: str = Field(description="e.g., Trail, Fell, Road, Coastal, Moorland")
    distance_label: str = Field(description="Human-readable distance, e.g., '50k' or '100 Mile'")
    distance_km: Optional[float] = Field(description="Numeric distance in kilometres")
    distance_miles: Optional[float] = Field(description="Numeric distance in miles")
    price_gbp: Optional[float] = Field(description="Baseline unaffiliated entry price in GBP")
    cutoff_hours: Optional[float] = Field(description="Cut-off time converted to total decimal hours")
    cutoff_label: Optional[str] = Field(description="Original cut-off text, e.g., '10 hrs 30 mins'")
    entries_open: Optional[bool] = Field(description="True if entries are currently open")
    entry_url: str = Field(description="Direct URL to the event or entry page")

class RaceList(BaseModel):
    events: List[RaceEvent]


# 2. Fetch HTML (static first, Playwright fallback for JS-heavy sites)
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
}

def fetch_clean_text(url: str, use_playwright: bool = False) -> str:
    """Downloads a page and returns cleaned visible text."""
    html = ""
    if not use_playwright:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            html = resp.text
        except Exception:
            use_playwright = True

    if use_playwright:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page(extra_http_headers=HEADERS)
            # Abort heavy assets to speed up scraping
            page.route("**/*", lambda route: route.abort()
                       if route.request.resource_type in ["image", "media", "font", "stylesheet"]
                       else route.continue_())
            page.goto(url, wait_until="networkidle", timeout=30000)
            html = page.content()
            browser.close()

    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "footer", "noscript"]):
        tag.decompose()
    text = " ".join(soup.get_text(separator=" ").split())
    return text[:25000]  # Cap token size safely


# 3. Extract structured rows via Gemini
def extract_events_with_ai(client: genai.Client, url: str, page_text: str) -> List[dict]:
    prompt = f"""
    Extract all UK running or walking race events found on this page.
    If an event has multiple distance options (e.g., 25k, 50k, 100k), create a separate entry for each distance.
    Convert miles to km (1 mile = 1.60934 km) and km to miles where missing.
    Convert cut-off times into decimal hours (e.g., '10 hrs 30 mins' -> 10.5).
    If a field is not stated on the page, set it to null.
    Source URL: {url}

    Page content:
    {page_text}
    """
    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=RaceList,
            temperature=0.1,
        ),
    )
    parsed = RaceList.model_validate_json(response.text)
    return [ev.model_dump() for ev in parsed.events]


# 4. Main pipeline
def main():
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Set the GEMINI_API_KEY environment variable first.")

    client = genai.Client(api_key=api_key)
    sources = json.loads(Path("sources.json").read_text(encoding="utf-8"))
    all_rows = []

    for url in sources.get("independent_urls", []) + sources.get("sientries_listing_urls", []):
        print(f"Fetching: {url}")
        try:
            text = fetch_clean_text(url)
            extracted = extract_events_with_ai(client, url, text)
            all_rows.extend(extracted)
            print(f"  -> Extracted {len(extracted)} event option(s)")
        except Exception as e:
            print(f"  -> Error on {url}: {e}")
        # Polite delay between requests
        time.sleep(random.uniform(2, 4))

    if all_rows:
        df = pd.DataFrame(all_rows)
        df.drop_duplicates(subset=["event_name", "date_iso", "distance_label"], inplace=True)
        df.sort_values(by=["date_iso", "distance_km"], na_position="last", inplace=True)
        df.to_csv("uk_races.csv", index=False, encoding="utf-8-sig")
        print(f"Saved {len(df)} unique races to uk_races.csv")


if __name__ == "__main__":
    main()
