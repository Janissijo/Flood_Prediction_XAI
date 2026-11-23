import urllib.request, ssl, re

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

for yr in ['2018', '2019']:
    url = f"https://sdma.kerala.gov.in/events-{yr}/"
    try:
        req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req, context=ctx, timeout=15) as resp:
            html = resp.read().decode('utf-8', errors='ignore')
            print(f"=== events-{yr} ===")
            for line in html.splitlines():
                if '.pdf' in line.lower() or 'flood' in line.lower() or 'monsoon' in line.lower():
                    # extract href
                    matches = re.findall(r'href=[\'"]([^\'"]+)[\'"]', line)
                    text = re.sub(r'<[^>]+>', '', line).strip()
                    if matches and text:
                        print(f"  {text} -> {matches[0]}")
    except Exception as e:
        print(f"events-{yr} error: {e}")
