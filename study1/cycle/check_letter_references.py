"""Check every bibliography entry's volume, issue, pages and year against CrossRef.

Reads the entries out of the letter, queries CrossRef's bibliographic search for each title, and
prints what CrossRef says next to what the letter says.

Two things this does NOT do, and they are the ones that matter:

1. It checks the *entry*, never the content claim attached to it. r18's entry was correct in an
   earlier draft while the letter was attributing to it a finding it does not contain. Only reading
   the paper catches that.
2. CrossRef's `issued` date is usually the online-first date, not the issue date. IEEE style cites
   the issue, so compare against `published-print` where it exists. r3, r4, r12 and r13 all differ
   between the two by a year, and in every case the letter's year is the issue year and right.
   r6 was the exception: it said 2020 from the DOI's own prefix while Measurement vol. 168 is
   January 2021.

Run: python3 -m study1.cycle.check_letter_references
"""
import json, re, sys, urllib.parse, urllib.request

TEX = "/Users/ojaswisingh/Desktop/All/Final Gait/output/pdf/FMG_Sensors_Letter_Three_Models_DRAFT.tex"
s = open(TEX).read()
body = s[s.index(r"\begin{thebibliography}"):s.index(r"\end{thebibliography}")]
entries = re.findall(r"\\bibitem\{(r\d+)\}\s*(.*?)(?=\\bibitem|\Z)", body, re.S)

def clean(t):
    t = re.sub(r"\\emph\{([^}]*)\}", r"\1", t)
    t = t.replace("``", '"').replace("''", '"').replace("--", "-").replace(r"\,", "")
    return " ".join(t.split())

def fetch(title):
    q = urllib.parse.urlencode({"query.bibliographic": title, "rows": 1,
                                "select": "title,container-title,volume,issue,page,issued,DOI"})
    req = urllib.request.Request("https://api.crossref.org/works?" + q,
                                 headers={"User-Agent": "biblio-check/1.0"})
    with urllib.request.urlopen(req, timeout=30) as r:
        items = json.load(r)["message"]["items"]
    return items[0] if items else None

for key, raw in entries:
    txt = clean(raw)
    m = re.search(r'"([^"]+)"', txt)
    if not m:
        continue
    title = m.group(1)
    try:
        it = fetch(title)
    except Exception as e:
        print(f"{key}: QUERY FAILED {e}")
        continue
    if not it:
        print(f"{key}: no CrossRef match for {title[:60]!r}")
        continue
    got_title = (it.get("title") or [""])[0]
    year = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
    print(f"\n{key}  letter: {txt[:150]}")
    print(f"{'':5s} crossref: {got_title[:90]}")
    print(f"{'':5s}           {(it.get('container-title') or [''])[0][:50]} | "
          f"vol {it.get('volume')} no {it.get('issue')} pp {it.get('page')} | {year} | {it.get('DOI')}")
