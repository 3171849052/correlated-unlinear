# Continue the CPU reproducibility check with full iteration accounting.
import matrix as m
from pathlib import Path
m.init(633)
old=m.out
m.out=Path('check_cpu');m.out.mkdir(exist_ok=True)
m.produce('C0.01',m.C0)
import json
for root in [old,m.out]:
 r=json.load(open(root/'C0.01.meta'))
 print(root,r['key'],r['raw'],r['kkt'],r['iterations'])
