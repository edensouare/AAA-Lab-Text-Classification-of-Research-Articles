from collections import Counter
import csv,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
def read(name):
    with open(name,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
old={r['ID']:r['original'] for r in read('baseline.csv')}
rows=read('AAA_opus_v2_results.csv')
assert len(rows)==len(old)==1522 and {r['ID'] for r in rows}==set(old)
for r in rows:r['original']=old[r['ID']]
print(Counter((r['original'],r['opus_decision']) for r in rows))
with open('changed.csv','w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(r for r in rows if r['original']!=r['opus_decision'])
