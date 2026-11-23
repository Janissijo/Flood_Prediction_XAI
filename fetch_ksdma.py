import urllib.request, ssl, re, os

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE

out_dir = r"D:\FLOOD\audit_downloads\ksdma"
for yr, url in [('2018', 'https://sdma.kerala.gov.in/floods_2018/'), ('2019', 'https://sdma.kerala.gov.in/floods-2019/')]:
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
        html = resp.read().decode('utf-8', errors='ignore')
    with open(os.path.join(out_dir, f"floods_{yr}.html"), 'w', encoding='utf-8') as f:
        f.write(html)
    print(f"Saved floods_{yr}.html, len={len(html)}")
    
    tables = re.findall(r'<table.*?>.*?</table>', html, re.DOTALL | re.IGNORECASE)
    print(f"  Year {yr} tables found in HTML: {len(tables)}")
    pdf_links = re.findall(r'href=[\'"]([^\'"]+\.pdf)[\'"]', html, re.IGNORECASE)
    print(f"  Year {yr} PDF links found: {len(pdf_links)}")
    for pl in pdf_links[:5]:
        print(f"    {pl}")
