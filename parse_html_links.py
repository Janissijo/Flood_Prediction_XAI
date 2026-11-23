import os, re

for yr in ['2018', '2019']:
    p = rf"D:\FLOOD\audit_downloads\ksdma\floods_{yr}.html"
    content = open(p, encoding='utf-8').read()
    links = re.findall(r'<a\s+[^>]*href=[\'"]([^\'"]+)[\'"][^>]*>(.*?)</a>', content, re.DOTALL | re.IGNORECASE)
    print(f"=== KSDMA Floods {yr} Page ===")
    for href, text in links:
        clean_text = re.sub(r'<[^>]+>', '', text).strip()
        combined = (href + " " + clean_text).lower()
        if any(k in combined for k in ['memorandum', 'report', 'loss', 'damage', 'camp', 'death', 'casualt', 'monsoon', 'event', 'post']):
            print(f"  [{clean_text}] -> {href}")
