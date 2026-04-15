import urllib.request
import urllib.parse
import xml.etree.ElementTree as ET

TRUSTED_DOMAINS = [
    "bbc.co", "reuters.com", "apnews.com", "cnn.com", 
    "nytimes.com", "npr.org", "wsj.com", "The Guardian", 
    "washingtonpost.com", "nbcnews.com", "cbsnews.com",
    "Reuters", "Associated Press", "BBC News", "CNN", "NBC News"
]

FACT_CHECKERS = [
    "snopes.com", "politifact.com", "factcheck.org", 
    "fullfact.org", "leadstories.com", "Snopes", "PolitiFact"
]

def check_live_news(headline):
    """
    Searches Google News RSS for the headline and checks if reputable sources 
    or fact-checking sites are reporting on it.
    """
    try:
        # Properly encode the search query for the URL
        query = urllib.parse.quote(headline)
        url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
        
        # Google News blocks basic python user agents sometimes, so we spoof a standard browser
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'})
        
        with urllib.request.urlopen(req, timeout=10) as response:
            xml_data = response.read()
            
        root = ET.fromstring(xml_data)
        items = root.findall('.//item')
        
        found_trusted = []
        found_factcheckers = []

        if not items:
             return {
                "success": True,
                "trusted_results": [],
                "factcheck_results": [],
                "total_results": 0
            }

        # Scan the topmost 30 results
        for item in items[:30]: 
            title = item.find('title')
            link = item.find('link')
            source = item.find('source')
            
            title_text = title.text if title is not None else ""
            link_text = link.text if link is not None else ""
            source_text = source.text if source is not None else ""
            
            combined_text = f"{title_text} {link_text} {source_text}".lower()
            
            res_dict = {
                "title": title_text,
                "href": link_text
            }
            
            # Check for trusted domains
            for domain in TRUSTED_DOMAINS:
                if domain.lower() in combined_text:
                    if res_dict not in found_trusted:
                        found_trusted.append(res_dict)
                    break
            
            # Check for fact checker domains
            for fc in FACT_CHECKERS:
                if fc.lower() in combined_text:
                    if res_dict not in found_factcheckers:
                        found_factcheckers.append(res_dict)
                    break

        return {
            "success": True,
            "trusted_results": found_trusted,
            "factcheck_results": found_factcheckers,
            "total_results": len(items)
        }
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }

if __name__ == "__main__":
    # Test the search script
    query = "Elon Musk buys Twitter"
    print(f"Testing Live Search for: '{query}'")
    test_results = check_live_news(query)
    
    if test_results["success"]:
        print(f"Found {test_results['total_results']} total results.")
        print(f"Found {len(test_results['trusted_results'])} trusted results.")
        print(f"Found {len(test_results['factcheck_results'])} fact-check results.")
        for t in test_results['trusted_results'][:3]:
            print(f"- Trusted: {t['title']} | {t['href']}")
    else:
        print("Search failed:", test_results["error"])
