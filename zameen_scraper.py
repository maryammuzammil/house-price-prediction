"""
zameen_scraper.py
=================
Web scraper for Zameen.com property listings in Islamabad.

Usage:
    python scraper/zameen_scraper.py --pages 20 --output data/zameen_islamabad.csv

If Zameen.com blocks scraping (Cloudflare 403), fall back to:
    python scraper/synthetic_generator.py

"""

import argparse
import csv
import os
import random
import re
import sys
import time
from typing import Dict, List, Optional

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.zameen.com/Homes/Islamabad-3-{page}.html"

HEADERS_POOL = [
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/124.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    },
    {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                      "AppleWebKit/605.1.15 (KHTML, like Gecko) "
                      "Version/17.4 Safari/605.1.15",
        "Accept-Language": "en-US,en;q=0.9",
    },
    {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/123.0.0.0 Safari/537.36",
        "Accept-Language": "en-US,en;q=0.9",
    },
]


                                                                               
         
                                                                               
def parse_price(text: str) -> Optional[float]:
    """Convert '1.5 Crore', '85 Lakh', 'PKR 2.3 Crore' to a PKR float."""
    if not text:
        return None
    t = text.replace(",", "").strip().lower()
    m = re.search(r"([\d.]+)", t)
    if not m:
        return None
    v = float(m.group(1))
    if "crore" in t or "cr" in t:
        return v * 10_000_000
    if "lakh" in t or "lac" in t:
        return v * 100_000
    if "thousand" in t:
        return v * 1_000
    return v


def parse_area(text: str) -> Optional[float]:
    """Convert '10 Marla', '1 Kanal', '5400 Sq. Ft.' to square feet."""
    if not text:
        return None
    t = text.replace(",", "").strip().lower()
    m = re.search(r"([\d.]+)", t)
    if not m:
        return None
    v = float(m.group(1))
    if "kanal" in t:
        return v * 5445
    if "marla" in t:
        return v * 272.25
    return v                       


def parse_int(text: str) -> Optional[int]:
    if not text:
        return None
    m = re.search(r"\d+", str(text))
    return int(m.group()) if m else None


def safe_text(el) -> str:
    return el.get_text(strip=True) if el else ""


                                                                               
                
                                                                               
def fetch_page(session: requests.Session, url: str, retries: int = 3) -> Optional[str]:
    """Fetch a URL with retries and User-Agent rotation."""
    for attempt in range(retries):
        try:
            session.headers.update(random.choice(HEADERS_POOL))
            resp = session.get(url, timeout=20)
            if resp.status_code == 200:
                return resp.text
            print(f"  [HTTP {resp.status_code}] {url}")
            if resp.status_code in (403, 429):
                                                    
                time.sleep(5 + attempt * 5)
        except requests.RequestException as e:
            print(f"  [request error] {e}")
            time.sleep(2 + attempt * 2)
    return None


def extract_listing(card) -> Optional[Dict]:
    """Parse a single listing card from a search-results page."""
    try:
        price_el = (card.select_one("span[aria-label='Price']") or
                    card.select_one("[class*='price']"))
        loc_el = (card.select_one("div[aria-label='Location']") or
                  card.select_one("[class*='location']"))
        title_el = card.select_one("h2") or card.select_one("div[aria-label='Title']")
        area_el = card.select_one("span[aria-label='Area']")
        beds_el = card.select_one("span[aria-label='Beds']")
        baths_el = card.select_one("span[aria-label='Baths']")
        link_el = card.select_one("a[href*='/Property/']")

        price = parse_price(safe_text(price_el))
        area = parse_area(safe_text(area_el))
        if price is None or area is None:
            return None

        title = safe_text(title_el).lower()
        prop_type = "House"
        for kw in ("flat", "apartment", "penthouse",
                   "upper portion", "lower portion", "farm house", "house"):
            if kw in title:
                prop_type = kw.title()
                break

        url = None
        if link_el and link_el.get("href"):
            href = link_el["href"]
            url = href if href.startswith("http") else "https://www.zameen.com" + href

        return {
            "Price": price,
            "Area_sqft": round(area, 2),
            "City": "Islamabad",
            "Bedrooms": parse_int(safe_text(beds_el)),
            "Bathrooms": parse_int(safe_text(baths_el)),
            "Location": safe_text(loc_el),
            "Property_Type": prop_type,
            "Listing_URL": url,
        }
    except Exception as e:
        print(f"  [card parse error] {e}")
        return None


def scrape_detail_features(session: requests.Session, url: str) -> Dict:
    """
    Optional second pass — fetch a listing's detail page for richer features:
    Built_Year, Parking, Servant_Quarters, Store_Rooms, Kitchens, Drawing_Rooms.
    Falls back to None if anything fails.
    """
    out = {
        "Built_Year": None,
        "Parking_Spaces": None,
        "Servant_Quarters": None,
        "Store_Rooms": None,
        "Kitchens": None,
        "Drawing_Rooms": None,
    }
    if not url:
        return out

    html = fetch_page(session, url, retries=2)
    if not html:
        return out

    soup = BeautifulSoup(html, "html.parser")
    text = soup.get_text(" ", strip=True).lower()

                
    m = re.search(r"built[-\s]*in[-\s]*year[:\s]*([12]\d{3})", text)
    if not m:
        m = re.search(r"year built[:\s]*([12]\d{3})", text)
    if m:
        out["Built_Year"] = int(m.group(1))

                                              
    patterns = {
        "Parking_Spaces": r"parking spaces?[:\s]*(\d+)",
        "Servant_Quarters": r"servant quarters?[:\s]*(\d+)",
        "Store_Rooms": r"store rooms?[:\s]*(\d+)",
        "Kitchens": r"kitchens?[:\s]*(\d+)",
        "Drawing_Rooms": r"drawing rooms?[:\s]*(\d+)",
    }
    for key, pat in patterns.items():
        m = re.search(pat, text)
        if m:
            out[key] = int(m.group(1))

    return out


def scrape(pages: int, output: str, enrich: bool = True, delay: float = 1.5) -> int:
    """Main scraping loop. Returns number of rows written."""
    session = requests.Session()
    session.headers.update(random.choice(HEADERS_POOL))

    rows: List[Dict] = []
    for page in range(1, pages + 1):
        url = BASE_URL.format(page=page)
        print(f"[page {page}/{pages}] {url}")
        html = fetch_page(session, url)
        if not html:
            print(f"  -> skip page {page} (no HTML)")
            continue

        soup = BeautifulSoup(html, "html.parser")
        cards = soup.select("li[role='article']") or soup.select("article") \
                or soup.select("div._357a9937")
        print(f"  found {len(cards)} cards")

        for card in cards:
            row = extract_listing(card)
            if row:
                rows.append(row)

        time.sleep(delay + random.random())

    print(f"\nListing-page scrape complete: {len(rows)} rows.")

                                      
    if enrich and rows:
        print("Enriching with detail-page features (this is slow)...")
        for i, row in enumerate(rows, 1):
            if i % 25 == 0:
                print(f"  enriched {i}/{len(rows)}")
            extra = scrape_detail_features(session, row.get("Listing_URL"))
            row.update(extra)
            time.sleep(delay + random.random())

                                                                   
    expected_cols = [
        "Price", "Area_sqft", "City", "Bedrooms", "Bathrooms",
        "Location", "Property_Type", "Built_Year", "Parking_Spaces",
        "Servant_Quarters", "Store_Rooms", "Kitchens", "Drawing_Rooms",
        "Listing_URL",
    ]
    for row in rows:
        for col in expected_cols:
            row.setdefault(col, None)

               
    os.makedirs(os.path.dirname(output) or ".", exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=expected_cols)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n✓ Wrote {len(rows)} rows to {output}")
    return len(rows)


                                                                               
     
                                                                               
def main():
    ap = argparse.ArgumentParser(description="Scrape Zameen.com Islamabad listings.")
    ap.add_argument("--pages", type=int, default=20,
                    help="Number of search-result pages (each ~25 listings).")
    ap.add_argument("--output", type=str, default="data/zameen_islamabad.csv")
    ap.add_argument("--no-enrich", action="store_true",
                    help="Skip detail-page scraping (faster but fewer features).")
    ap.add_argument("--delay", type=float, default=1.5,
                    help="Delay between requests (seconds).")
    args = ap.parse_args()

    n = scrape(args.pages, args.output,
               enrich=not args.no_enrich, delay=args.delay)

    if n < 50:
        print("\n⚠ Scraper returned very few rows. Likely causes:")
        print("   - Cloudflare is blocking (try VPN / Selenium / longer delays)")
        print("   - Zameen changed their HTML selectors")
        print("   - Network/DNS issue")
        print("Run the synthetic generator as a fallback so the ML pipeline still works:")
        print("   python scraper/synthetic_generator.py")
        sys.exit(1)


if __name__ == "__main__":
    main()
