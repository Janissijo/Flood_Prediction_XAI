import urllib.request, ssl, re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

url = 'https://www.cwc.gov.in/en/hydrological-observation-stations-india-01012025-8th-edition'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
try:
    with urllib.request.urlopen(req, context=ctx, timeout=15) as r:
        html = r.read().decode('utf-8', errors='ignore')
        print('Status:', r.status)
        print('Page length:', len(html))
        pdf_links = re.findall(r'href=[\'"]([^\'"]+\.pdf)[\'"]', html, re.I)
        print('PDF links found:', pdf_links)
except Exception as e:
    print('Error:', e)
