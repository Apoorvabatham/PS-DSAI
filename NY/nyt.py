import requests
import time
import json
import os

# --- CONFIGURATION ---
API_KEY = "0VDrz1OKwAGjdxPDlwu9bCxkyHR0Sw3vEmO9ICtDNjE8yTGH"  # Replace with your actual key
QUERY = '"capitalism"'             # Using double quotes for exact match
START_YEAR = 1966
END_YEAR = 2026
OUTPUT_FILE = "nyt_capitalism_dataset.json"

def fetch_year(year):
    articles_this_year = []
    page = 0
    begin_date = f"{year}0101"
    end_date = f"{year}1231"
    
    while page < 100:
        url = (
            f"https://api.nytimes.com/svc/search/v2/articlesearch.json?"
            f"q={QUERY}&begin_date={begin_date}&end_date={end_date}"
            f"&page={page}&api-key={API_KEY}"
        )
        
        try:
            response = requests.get(url)
            data = response.json()

            if response.status_code == 200:
                # The data is in data['response']['docs']
                docs = data.get('response', {}).get('docs', [])
                meta = data.get('response', {}).get('meta', {})
                hits = meta.get('hits', 0)

                if not docs:
                    break
                
                articles_this_year.extend(docs)
                print(f"Year {year} | Page {page}: Grabbed {len(docs)} articles. (Total hits for year: {hits})")
                
                # Check if we have collected all available hits
                if len(articles_this_year) >= hits or (page + 1) * 10 >= hits:
                    break
                    
                page += 1
                time.sleep(6) # Stay under the 10-requests-per-minute limit
            
            elif response.status_code == 429:
                print("Rate limit reached. Waiting 30 seconds...")
                time.sleep(30)
            else:
                print(f"Failed with status {response.status_code}")
                break
                
        except Exception as e:
            print(f"An error occurred: {e}")
            break
            
    return articles_this_year

def main():
    all_data = []
    
    for year in range(START_YEAR, END_YEAR + 1):
        print(f"\n--- Processing Year: {year} ---")
        year_data = fetch_year(year)
        all_data.extend(year_data)
        
        # Save progress after every year so you don't lose data if it crashes
        with open(OUTPUT_FILE, 'w') as f:
            json.dump(all_data, f, indent=4)

    print(f"\nDONE! Saved {len(all_data)} articles to {OUTPUT_FILE}")

if __name__ == "__main__":
    main()