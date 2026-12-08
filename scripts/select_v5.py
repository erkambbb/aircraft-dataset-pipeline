"""v5 seçim: M1 (madencilik negatifi), M2 (simetrik şekil negatifi + pist kırpıntısı), M3 (çeldiricili/zor pozitif),
M4 arka plan listesi. Girdi: pool_v5.jsonl, score_v5_{yolo,rfdetr}.jsonl, sig_pool.npy/_zs.csv, sig_v4.npy + siglip_v4.txt
Çıktı: work/selection_v5.jsonl, work/v5_bg_list.txt, work/v5_select_report.txt
"""
import os, sys, json, csv, collections, random
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import WORK, dhash_path, ham

N = dict(M1=350, M2=300, M3=150)
SYM_Q = dict(kite_bird=60, sign=50, runway=35, helipad=15, cross_shape=25, turbine=40, buildings_oblique=45, other=30)
LEAK_COS, TRAIN_COS = 0.94, 0.96
rng = random.Random(3)

pool = [json.loads(l) for l in open(f'{WORK}/pool_v5.jsonl')]
sc = {}
for k in ('yolo', 'rfdetr'):
    for l in open(f'{WORK}/score_v5_{k}.jsonl'):
        r = json.loads(l)
        sc.setdefault(r['uid'], {})[k] = r
E = np.load(f'{WORK}/sig_pool.npy').astype(np.float32)
ZS = list(csv.DictReader(open(f'{WORK}/sig_pool_zs.csv')))
assert len(E) == len(pool) == len(ZS)
V = np.load(f'{WORK}/sig_v4.npy').astype(np.float32)
vpaths = [l.strip() for l in open(f'{WORK}/siglip_v4.txt') if l.strip()]
vsplit = np.array([p.split('/aircraft_1cls_v4_mix/')[1].split('/')[0] for p in vpaths])
ev, tr = V[vsplit != 'train'], V[vsplit == 'train']
cos_eval = np.concatenate([(E[i:i + 2000] @ ev.T).max(1) for i in range(0, len(E), 2000)])
cos_train = np.concatenate([(E[i:i + 2000] @ tr.T).max(1) for i in range(0, len(E), 2000)])
eval_dh = [h for h in (dhash_path(p) for p, s in zip(vpaths, vsplit) if s != 'train') if h is not None]

rep = collections.Counter()
info = []
for i, r in enumerate(pool):
    z = {k: float(v) for k, v in ZS[i].items() if k != 'path'}
    s = sc.get(r['uid'], {})
    if len(s) < 2:
        rep['skor_yok'] += 1; continue
    if cos_eval[i] >= LEAK_COS:
        rep['eval_cos_sizinti'] += 1; continue
    if cos_train[i] >= TRAIN_COS:
        rep['train_ile_ayni'] += 1; continue
    labels = ' '.join(r.get('tags', {}).get('labels', []) or []).lower()
    if 'diagram' in labels:
        continue
    neg = not r['boxes']
    if neg and (z['airplane'] >= 0.1 or z['airplane_far'] >= 0.1 or z['drone'] >= 0.3):
        rep['negatifte_ucak_suphesi'] += 1; continue
    fp = max(s['yolo']['max_fp'], s['rfdetr']['max_fp'])
    miss = max(s['yolo']['miss'], s['rfdetr']['miss'])
    symk = max(['runway', 'helipad', 'sign', 'kite_bird', 'turbine', 'buildings_oblique', 'cross_shape'], key=lambda k: z[k])
    ob = set(r.get('objs', []))
    if ob & {'kite', 'bird'}:
        symk = 'kite_bird'
    elif ob & {'stop sign', 'traffic light', 'parking meter'}:
        symk = 'sign'
    elif z[symk] < 1e-4:
        symk = 'other'
    info.append(dict(i=i, r=r, z=z, fp=fp, miss=miss, symk=symk, neg=neg))


def fps(cands, n):
    """cosine embedding üzerinde farthest-point sampling (çeşitlilik)."""
    if len(cands) <= n:
        return cands
    X = E[[c['i'] for c in cands]]
    pick = [0]
    d = 1 - X @ X[0]
    for _ in range(n - 1):
        j = int(d.argmax()); pick.append(j)
        d = np.minimum(d, 1 - X @ X[j])
    return [cands[j] for j in pick]


def not_leak_dh(c):
    h = dhash_path(c['r']['img'])
    return h is not None and all(ham(h, e) > 5 for e in eval_dh)


sel = []
# M2: simetrik şekiller (COCO sym havuzu), model kandırılanlar önce
symc = [c for c in info if c['neg'] and c['r']['pool'] == 'coco5_sym']
by = collections.defaultdict(list)
for c in symc:
    by[c['symk']].append(c)
for k, q in SYM_Q.items():
    cs = sorted(by[k], key=lambda c: (-(c['fp'] >= 0.2), -c['z'].get(k, 0), -c['fp']))[:q * 3]
    for c in fps(cs, q):
        if not_leak_dh(c):
            c['M'] = 'M2'; sel.append(c)
# pist kırpıntıları (M2 içinde): pist skoru yüksek pozitiflerden uçaksız bölge
runway_pos = sorted([c for c in info if not c['neg'] and c['z']['runway'] >= 0.0002], key=lambda c: -c['z']['runway'])
crops = 0
for c in runway_pos:
    if crops >= 35:
        break
    W, H = c['r']['w'], c['r']['h']
    bx = [(cx - bw / 2 - 0.05, cy - bh / 2 - 0.05, cx + bw / 2 + 0.05, cy + bh / 2 + 0.05) for cx, cy, bw, bh in c['r']['boxes']]
    best = None
    for (x1, y1, x2, y2) in [(0, 0, 1, min(b[1] for b in bx)), (0, max(b[3] for b in bx), 1, 1),
                             (0, 0, min(b[0] for b in bx), 1), (max(b[2] for b in bx), 0, 1, 1)]:
        a = max(0, x2 - x1) * max(0, y2 - y1)
        if a >= 0.22 and (best is None or a > best[0]):
            best = (a, [max(0, x1), max(0, y1), min(1, x2), min(1, y2)])
    if best and not_leak_dh(c):
        sel.append(dict(c, M='M2', crop=best[1], symk='runway_crop')); crops += 1
# M1: madencilik — model >=0.3 ile kandırılan diğer negatifler
taken = {c['r']['uid'] for c in sel if 'crop' not in c}
cap = collections.Counter(v4_neg=60, aid_neg=110)
m1 = sorted([c for c in info if c['neg'] and c['fp'] >= 0.3 and c['r']['uid'] not in taken], key=lambda c: -c['fp'])
m1f, cnt = [], collections.Counter()
for c in m1:
    p = c['r']['pool']
    if p in cap and cnt[p] >= cap[p]:
        continue
    cnt[p] += 1; m1f.append(c)
for c in fps(m1f[:N['M1'] * 2], N['M1'] + 20):
    if len([x for x in sel if x['M'] == 'M1']) >= N['M1']:
        break
    if not_leak_dh(c):
        c['M'] = 'M1'; sel.append(c)
# M3: çeldiricili bağlam (pist/yapı/işaret) + zor pozitif (modelin kaçırdığı)
BAD_PREFIX = ('pol', 'kuy', 'misc', 'talon_707')  # şehir/sokak multikopter dizileri ve karışık kaynaklar: etiket güveni düşük
pos = [c for c in info if not c['neg'] and c['r']['src'] != 'rf_harun' and not str((c['r'].get('tags') or {}).get('prefix', '')).startswith(BAD_PREFIX)]
ctx = sorted([c for c in pos if max(c['z']['runway'], c['z']['buildings_oblique'], c['z']['sign']) >= 0.001],
             key=lambda c: -max(c['z']['runway'], c['z']['buildings_oblique'], c['z']['sign']))
hard = sorted([c for c in pos if c['miss'] >= 1], key=lambda c: -c['miss'])
for c in fps(ctx[:200], 70) + fps([h for h in hard if h not in ctx[:200]][:300], 79):
    if not_leak_dh(c):
        c['M'] = 'M3'; sel.append(c)

# --- tamamlama: hedef sayılara ulaş ---
AID_SYM = {'Square', 'Parking', 'Playground', 'StorageTanks', 'Center', 'Church', 'Viaduct', 'Bridge', 'RailwayStation', 'School', 'Commercial', 'Industrial'}
def nsel(M):
    return sum(1 for x in sel if x['M'] == M)
taken = {c['r']['uid'] for c in sel if 'crop' not in c}
m2x = [c for c in info if c['neg'] and c['r']['uid'] not in taken and (
       (c['r']['pool'] == 'aid_neg' and c['r'].get('tags', {}).get('cls') in AID_SYM) or
       c['r']['pool'] in ('coco5_sym', 'ul_14k_neg'))]
m2x.sort(key=lambda c: -c['fp'])
for c in fps(m2x[:900], 300 - nsel('M2') + 30):
    if nsel('M2') >= 300:
        break
    if not_leak_dh(c):
        c['M'] = 'M2'
        c['symk'] = 'aerial_sym' if c['r']['pool'] == 'aid_neg' else ('fpv_neg' if c['r']['pool'] == 'ul_14k_neg' else c['symk'])
        sel.append(c); taken.add(c['r']['uid'])
m1x = sorted([c for c in info if c['neg'] and c['fp'] >= 0.15 and c['r']['uid'] not in taken], key=lambda c: -c['fp'])
for c in fps(m1x[:800], N['M1'] - nsel('M1') + 30):
    if nsel('M1') >= N['M1']:
        break
    if not_leak_dh(c):
        c['M'] = 'M1'; sel.append(c); taken.add(c['r']['uid'])
m3x = [c for c in pos if c['r']['uid'] not in taken and (c['miss'] >= 1 or c['fp'] >= 0.3)]
for c in fps(m3x, N['M3'] - nsel('M3') + 20):
    if nsel('M3') >= N['M3']:
        break
    if not_leak_dh(c):
        c['M'] = 'M3'; sel.append(c); taken.add(c['r']['uid'])

used = {c['r']['uid'] for c in sel}
bg = [c['r']['img'] for c in info if c['neg'] and c['fp'] < 0.1 and c['z']['airplane_far'] < 0.02 and c['r']['uid'] not in used
      and c['r']['pool'] in ('ul_14k_neg', 'coco5_mine', 'coco5_sym', 'coco_neg', 'aid_neg')]
rng.shuffle(bg)
open(f'{WORK}/v5_bg_list.txt', 'w').write('\n'.join(bg[:600]))
with open(f'{WORK}/selection_v5.jsonl', 'w') as f:
    for c in sel:
        r = dict(c['r']); r.update(M=c['M'], symk=c.get('symk'), fp=round(c['fp'], 3), miss=c['miss'])
        if 'crop' in c:
            r['crop'] = c['crop']; r['boxes'] = []; r['uid'] += '_rwcrop'
        f.write(json.dumps(r) + '\n')
rep.update({f'seçilen_{k}': v for k, v in collections.Counter(c['M'] for c in sel).items()})
rep.update({f'M2_{k}': v for k, v in collections.Counter(c.get('symk') for c in sel if c['M'] == 'M2').items()})
rep.update({f'M1_{k}': v for k, v in collections.Counter(c['r']['pool'] for c in sel if c['M'] == 'M1').items()})
rep['bg_listesi'] = min(600, len(bg))
open(f'{WORK}/v5_select_report.txt', 'w').write('\n'.join(f'{k}: {v}' for k, v in sorted(rep.items())))
print(open(f'{WORK}/v5_select_report.txt').read())
