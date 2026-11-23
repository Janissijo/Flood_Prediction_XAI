import pdfplumber, re, glob, os
import pandas as pd

pdf_path = r"D:\FLOOD\audit_downloads\ho-metadata-book-2025final-publishedsigned.pdf"

files = glob.glob(r"D:\FLOOD\audit_downloads\nwdp\*.csv")
nwdp_stations = set()
for f in files:
    df = pd.read_csv(f, usecols=['Station', 'District', 'State'], nrows=5000)
    for s in df['Station'].dropna().unique():
        nwdp_stations.add(str(s).strip().upper())

print(f"Total target stations from Task 2 sample: {len(nwdp_stations)}")

# Let's inspect the exact CWC stations in Kerala from the Station Book
cwc_kerala_stations = []
with pdfplumber.open(pdf_path) as pdf:
    for page_num in range(len(pdf.pages)):
        page = pdf.pages[page_num]
        tables = page.extract_tables()
        for t in tables:
            for row in t:
                if len(row) >= 10 and any(row):
                    # Check if State is Kerala
                    row_clean = [re.sub(r'\s+', ' ', str(c or '')).strip() for c in row]
                    # Row columns: Sl.No, Site, State, District, River, Site Type, Date of Start, Lat, Long, Catchment, Purpose, SITE CODE
                    # Check if any cell is Kerala
                    if any('kerala' in c.lower() for c in row_clean):
                        cwc_kerala_stations.append((page_num + 1, row_clean))

print(f"Total CWC Kerala stations found in Station Book: {len(cwc_kerala_stations)}")
for p, r in cwc_kerala_stations:
    print(f"Page {p}: {r}")
