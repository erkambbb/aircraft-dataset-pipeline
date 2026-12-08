import json,sys,os,collections
sys.path.insert(0,os.path.dirname(__file__)); from common import *
import numpy as np
def load(s): return [json.loads(l) for l in open(f'{WORK}/cand_{s}.jsonl')]
v3=[r for r in load('v3core') if r['dh'] is not None]
V=np.array([r['dh'] for r in v3],dtype=np.uint64)
def popcnt(x):
    x=x.view(np.uint8); return np.unpackbits(x.reshape(-1,8),axis=1).sum(1)
for s in ['rf_talontespit','rf_harun','rf_savas']:
    R=[r for r in load(s) if r['dh'] is not None]; hit=collections.Counter(); n=0
    for r in R:
        d=popcnt(V^np.uint64(r['dh']))
        j=int(d.argmin())
        if d[j]<=4: n+=1; hit[v3[j]['tags']['source_id']]+=1
    print(s,len(R),'overlap v3core:',n,hit.most_common(5))
# rf_savas vs rf_harun
H=np.array([r['dh'] for r in load('rf_harun') if r['dh'] is not None],dtype=np.uint64)
S=[r for r in load('rf_savas') if r['dh'] is not None]
print('savas~harun',sum(popcnt(H^np.uint64(r['dh'])).min()<=4 for r in S))
T=np.array([r['dh'] for r in load('rf_talontespit') if r['dh'] is not None],dtype=np.uint64)
print('savas~talon',sum(popcnt(T^np.uint64(r['dh'])).min()<=4 for r in S))
