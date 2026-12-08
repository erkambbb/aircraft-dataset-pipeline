"""v5 aday havuzu -> work/pool_v5.jsonl (hepsi yerel görselli).
Negatif: yeni COCO (sym/mine), AID örneklemi, ul_14k/v4/diğer kullanılmamış negatifler.
Pozitif: kullanılmamış gerçek pozitif örneklemi (M3 + zor pozitif için). Değerlendirme split'lerindeki grup -> hariç."""
import os, re, sys, json, random, collections
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from common import RAW, WORK, fetch

rng = random.Random(11)
sel = [json.loads(l) for l in open(f'{WORK}/selection.jsonl')]
used = {s['uid'] for s in sel}
eval_groups = {s['group'] for s in sel if s.get('split') != 'train'}
POS_N = {'ul_14k': 1500, 'rf_savas': 1000, 'rf_harun': 499, 'rf_talontespit': 265, 'ul_pose': 148, 'v3core': 137}
NEG_N = {'aid': 2500, 'ul_14k': 1070, 'v4': 760, 'coco': 170}
by = collections.defaultdict(list)
for src in ['aid', 'coco', 'rf_harun', 'rf_savas', 'rf_talontespit', 'ul_14k', 'ul_pose', 'v3core', 'v4']:
    for l in open(f'{WORK}/cand_{src}.jsonl'):
        r = json.loads(l)
        if r['uid'] in used or r['group'] in eval_groups:
            continue
        if r['src'] == 'v4' and r['boxes']:
            continue  # sentetik pozitif zaten yeterli
        by[(src, 'pos' if r['boxes'] else 'neg')].append(r)
pick = []
for (src, k), rows in by.items():
    n = (POS_N if k == 'pos' else NEG_N).get(src, 0)
    rng.shuffle(rows)
    for r in rows[:n]:
        r['pool'] = f'{src}_{k}'
        pick.append(r)
for l in open(f'{WORK}/pool_coco_v5.jsonl'):
    r = json.loads(l)
    r.update(boxes=[], group=f"coco:{r['uid']}", pool=f"coco5_{r['kind']}")
    pick.append(r)


def get(r):
    if not r.get('img'):
        r['img'] = fetch(r['url'], f"{RAW}/{r['src']}/orig/{re.sub(r'[^A-Za-z0-9_.-]', '_', r['uid'])[:120]}.jpg")
    return r if r.get('img') else None


for s in {r['src'] for r in pick}:
    os.makedirs(f'{RAW}/{s}/orig', exist_ok=True)
with ThreadPoolExecutor(16) as ex:
    rows = [r for r in ex.map(get, pick) if r]
with open(f'{WORK}/pool_v5.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
print(len(rows), collections.Counter(r['pool'] for r in rows))
