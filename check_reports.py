import urllib.request, ssl, re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

for section in ['disaster-reports', 'annual-reports', 'monsoon-2018', 'monsoon-2019']:
    url = f"https://sdma.kerala.gov.in/{section}/"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, context=ctx, timeout=15) as resp:
            html = resp.read().decode('utf-8', errors='ignore')
            print(f"=== {section} ===")
            matches = re.findall(r'<a\s+[^>]*href=[\'"]([^\'"]+)[\'"][^>]*>(.*?)</a>', html, re.DOTALL | re.IGNORECASE)
            for href, text in matches:
                clean = re.sub(r'<[^>]+>', '', text).strip()
                if '.pdf' in href.lower() or any(k in (href+clean).lower() for k in ['2018', '2019', 'flood', 'monsoon']):
                    print(f"  [{clean}] -> {href}")
    except Exception as e:
        print(f"{section} error: {e}")
