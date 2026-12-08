"""Aday tablolarından seçim + split ataması -> work/selection.jsonl

Kurallar DESIGN.md'den:
  - valid/test sadece gerçek; sentetik + yeni negatifler sadece train/hard_test
  - grup (video/sekans bloğu) tek split'e
  - kaynaklar arası ve v3core'a karşı dHash dedup (ham <= DUP)
  - valid/test'te train'e ham <= LEAK yakın kare atılır (grup bölünmez)
"""
import sys, os, json, re, random, collections, urllib.request, concurrent.futures as cf
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from PIL import Image, ImageFilter, ImageStat

random.seed(42)
DUP, LEAK, NEAR = 4, 5, 6


def load(s):
    return [json.loads(l) for l in open(f'{WORK}/cand_{s}.jsonl')]


def popcnt(a):
    return np.unpackbits(a.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


class HashBank:
    def __init__(self):
        self.h = np.zeros(0, dtype=np.uint64)

    def add(self, hs):
        hs = [h for h in hs if h is not None]
        if hs:
            self.h = np.concatenate([self.h, np.array(hs, dtype=np.uint64)])

    def mind(self, h):
        if h is None or not len(self.h):
            return 64
        return int(popcnt(self.h ^ np.uint64(h)).min())


def dedup_greedy(rows, thr=NEAR, bank=None):
    """Sırayla gez; kendi içinde ve bank'ta thr'den yakını olanı at."""
    keep, kb = [], HashBank()
    for r in rows:
        h = r.get('dh')
        if h is not None and (kb.mind(h) <= thr or (bank is not None and bank.mind(h) <= DUP)):
            continue
        keep.append(r)
        kb.add([h])
    return keep


def white_border(path):
    """Kenar şeridi neredeyse beyazsa (CAD/diyagram/ürün fotoğrafı) True."""
    try:
        im = Image.open(path).convert('L').resize((64, 36))
        px = np.asarray(im, dtype=np.float32)
        border = np.concatenate([px[:3].ravel(), px[-3:].ravel(), px[:, :3].ravel(), px[:, -3:].ravel()])
        return (border > 235).mean() > 0.6
    except Exception:
        return True


def complexity(path):
    try:
        im = Image.open(path).convert('L').resize((160, 90))
        return ImageStat.Stat(im.filter(ImageFilter.FIND_EDGES)).mean[0]
    except Exception:
        return 0.0


def fetch_hash(rows, d):
    os.makedirs(d, exist_ok=True)

    def f(r):
        p = fetch(r['url'], f"{d}/{r['uid']}.jpg")
        r['img'] = p
        r['dh'] = dhash_path(p) if p else None
        return r
    with cf.ThreadPoolExecutor(12) as ex:
        return [r for r in ex.map(f, rows) if r['img']]


def take_groups(rows, quota, by_group=True):
    """Grupları karıştırıp kota dolana kadar al (grup bütün kalır)."""
    g = collections.defaultdict(list)
    for r in rows:
        g[r['group']].append(r)
    keys = list(g)
    random.shuffle(keys)
    out = []
    for k in keys:
        if len(out) >= quota:
            break
        out += g[k]
    return out


def spread(rows, n, key):
    """key'e göre round-robin: çeşitlilik için."""
    g = collections.defaultdict(list)
    for r in rows:
        g[key(r)].append(r)
    for v in g.values():
        random.shuffle(v)
    keys = list(g)
    random.shuffle(keys)
    out = []
    while len(out) < n and any(g.values()):
        for k in keys:
            if g[k] and len(out) < n:
                out.append(g[k].pop())
    return out


sel = []


def put(rows, split, role):
    for r in rows:
        r = dict(r)
        r['split'] = split
        r['role'] = role
        sel.append(r)


# ---------------------------------------------------------------- v3core (gerçek)
v3 = load('v3core')


def v3_group(r):
    t = r['tags']['source_id']
    n = r['uid'][3:]
    m = re.match(r'(.*?)(\d+)$', n)
    if t in ('src_a', 'src_b', 'src_c', 'fwuav', 'fwuava', 'ratio1', 'solarsky') and m:
        return f'v3:{m.group(1)}{int(m.group(2)) // 40}'
    return 'v3:' + n


for r in v3:
    r['group'] = v3_group(r)
# val_internal grup gözetmeden ayrılmıştı -> tüm v3 tek havuz, grup bazlı yeniden bölünür
by_src = collections.defaultdict(list)
for r in v3:
    by_src[r['tags']['source_id']].append(r)
test_ids, val_ids = set(), set()
for s_, rows in by_src.items():
    t = take_groups(rows, round(len(rows) * 0.08))
    test_ids |= {r['uid'] for r in t}
    rest = [r for r in rows if r['uid'] not in test_ids]
    v = take_groups(rest, round(len(rows) * 0.07))
    val_ids |= {r['uid'] for r in v}
put([r for r in v3 if r['uid'] in test_ids], 'test', 'v3_real')
put([r for r in v3 if r['uid'] in val_ids], 'valid', 'v3_real')
put([r for r in v3 if r['uid'] not in test_ids | val_ids], 'train', 'v3_real')

v3bank = HashBank()
v3bank.add([r['dh'] for r in v3])

# ---------------------------------------------------------------- Roboflow
def rf_prep(name):
    rows = [r for r in load(name) if r['kind'] == 'pos' and r['max_px'] >= 10]
    rows = [r for r in rows if v3bank.mind(r['dh']) > DUP and not white_border(r['thumb'])]
    for r in rows:
        r['cx'] = complexity(r['thumb'])
    return rows


talon = rf_prep('rf_talontespit')
talon = dedup_greedy(sorted(talon, key=lambda r: r['tags']['name']))
T_TEST = {'rf_talontespit:talon8', 'rf_talontespit:talon9', 'rf_talontespit:IMG_9112_MOV'}
T_VAL = {'rf_talontespit:talon2', 'rf_talontespit:talon5', 'rf_talontespit:talon11'}
put([r for r in talon if r['group'] in T_TEST], 'test', 'talon_real')
put([r for r in talon if r['group'] in T_VAL], 'valid', 'talon_real')
put(spread([r for r in talon if r['group'] not in T_TEST | T_VAL], 560, lambda r: r['group']), 'train', 'talon_real')
rfbank = HashBank()
rfbank.add([r['dh'] for r in talon])

harun = rf_prep('rf_harun')
harun = dedup_greedy(sorted(harun, key=lambda r: -r['cx']))
put(sorted(harun, key=lambda r: -r['cx'])[:160], 'train', 'harun_complex')
rfbank.add([r['dh'] for r in harun])

savas = [r for r in rf_prep('rf_savas') if 'UAV aircraft diagram' not in r['tags']['labels']]
savas = dedup_greedy(sorted(savas, key=lambda r: r['tags']['name']), bank=rfbank)
wide = [r for r in savas if r['w'] != r['h']]
square = [r for r in savas if r['w'] == r['h']]
for r in savas:  # büyük ad grupları (iha(N)) -> 40'lık kare blokları
    m = re.search(r'(\d+)', r['tags']['name'])
    if m:
        r['group'] = f"{r['group']}#{int(m.group(1)) // 40}"
iha = [r for r in wide if r['group'].startswith('rf_savas:iha#')]
s_test = take_groups(iha, 110)
s_val = take_groups([r for r in iha if r not in s_test], 60)
S_TEST = {r['group'] for r in s_test}
S_VAL = {r['group'] for r in s_val}
put(s_test, 'test', 'savas_real')
put(s_val, 'valid', 'savas_real')
rest_w = [r for r in wide if r['group'] not in S_TEST | S_VAL]
rest_s = [r for r in square if r['group'] not in S_TEST | S_VAL]
put(spread(rest_w, 260, lambda r: r['group']), 'train', 'savas_real')
put(sorted(rest_s, key=lambda r: -r['cx'])[:110], 'train', 'savas_real_sq')

# ---------------------------------------------------------------- Ultralytics
pose = fetch_hash(load('ul_pose'), f'{RAW}/ul_pose/img')
pose = [r for r in pose if v3bank.mind(r['dh']) > DUP]
pp = [r for r in pose if r['kind'] == 'pos']
put(dedup_greedy([r for r in pp if r['group'] == 'ul_pose:Talon_Ucus'], 4)[:120], 'train', 'talon_clear')
put(dedup_greedy([r for r in pp if r['group'] == 'ul_pose:Talon_Ucus_Videosu_2'], 4)[:80], 'test', 'talon_clear')
put([r for r in pose if r['kind'] == 'neg'][:20], 'train', 'neg_ul')

U14 = {  # grup regex -> train kotası (gözle incelemeye göre)
    r'^v8$': 60, r'^my_photo-$': 40, r'^tel$': 30, r'^talon_101$': 40, r'^talon_404$': 40, r'^v15$': 30,
    r'^gz5_': 30, r'^(pol|kuy)_g\d+_': 50,
}
u14 = [r for r in load('ul_14k') if not r['group'].startswith('ul_14k:gercekv2')]
for rx, q in U14.items():
    rows = [r for r in u14 if re.search(rx, r['tags']['prefix']) and r['kind'] == 'pos' and r['max_px'] >= 12]
    rows = fetch_hash(spread(rows, q * 2, lambda r: r['tags']['prefix']), f'{RAW}/ul_14k/img')
    rows = dedup_greedy(rows, 8, bank=v3bank)[:q]
    put(rows, 'train', 'ul14k')
negs = [r for r in u14 if r['kind'] == 'neg' and not re.search(r'ucak', r['tags']['prefix'])]
nv = fetch_hash(spread([r for r in negs if 'visdrone' in r['tags']['prefix']], 110, lambda r: r['uid']), f'{RAW}/ul_14k/img')
put(nv[:100], 'train', 'neg_visdrone')
nd = fetch_hash(random.sample([r for r in negs if r['tags']['prefix'] == 'neg_dronesuz'], 40), f'{RAW}/ul_14k/img')
put(dedup_greedy(nd, 8)[:30], 'train', 'neg_ul')
ng = fetch_hash([r for r in negs if 'neg_gok' in r['tags']['prefix']], f'{RAW}/ul_14k/img')
kus = [r for r in ng if 'kus' in r['tags']['prefix']]
put(kus[:12], 'hard_test', 'neg_bird')
put([r for r in ng if r not in kus[:12]], 'train', 'neg_sky')

# ---------------------------------------------------------------- v4 sentetik
v4 = load('v4')
ok = lambda r: r['kind'] == 'pos' and r['max_px'] >= 24 and r['min_px'] >= 8
tr = [r for r in v4 if r['tags']['split'] == 'train']
va = [r for r in v4 if r['tags']['split'] == 'valid']
models = collections.defaultdict(list)
for r in tr:
    if r['tags']['prefix'].startswith('u') and r['tags']['prefix'] != 'u166' and ok(r):
        models[r['tags']['prefix']].append(r)
syn = []
for m, rows in models.items():
    syn += spread(rows, 7, lambda r: r['group'])
put(syn, 'train', 'syn_model')
put(spread([r for r in tr if r['tags']['prefix'] == 'u166' and ok(r)], 250, lambda r: r['group']), 'train', 'syn_talon')
put(spread([r for r in tr if r['tags']['prefix'] in ('m2', 'm3') and r['max_px'] >= 24], 150, lambda r: r['group']), 'train', 'syn_multi')
put(spread([r for r in tr if r['tags']['prefix'] == 'bg'], 200, lambda r: r['group']), 'train', 'neg_v4bg')
# hard_test: v4 valid (train'de olmayan sekanslar)
put(spread([r for r in va if r['tags']['prefix'] == 'u166' and r['max_px'] >= 16], 120, lambda r: r['group']), 'hard_test', 'syn_talon')
put(spread([r for r in va if r['tags']['prefix'].startswith('u') and r['tags']['prefix'] != 'u166' and r['max_px'] >= 16], 150, lambda r: r['tags']['prefix']), 'hard_test', 'syn_model')
put(spread([r for r in va if r['tags']['prefix'] == 'bg'], 40, lambda r: r['group']), 'hard_test', 'neg_v4bg')

# ---------------------------------------------------------------- AID (havadan çatı/gölet/nehir)
aid = load('aid')
pool = []
for r in aid:
    pool += [r] * r['tags']['weight']
random.shuffle(pool)
seen, aid_sel = set(), []
for r in pool:
    if r['uid'] not in seen:
        seen.add(r['uid'])
        aid_sel.append(r)
    if len(aid_sel) >= 550:
        break
put(aid_sel[:400], 'train', 'neg_aerial')
put(aid_sel[400:550], 'hard_test', 'neg_aerial')

# ---------------------------------------------------------------- COCO (coco_select.py üretir)
if os.path.exists(f'{WORK}/cand_coco.jsonl'):
    coco = load('coco')
    for cat, (ntr, nht) in {'indoor': (180, 40), 'roof': (150, 40), 'water': (70, 20), 'sky': (100, 0), 'general': (100, 0)}.items():
        rows = [r for r in coco if r['tags']['cat'] == cat]
        random.shuffle(rows)
        put(rows[:ntr], 'train', 'neg_coco_' + cat)
        put(rows[ntr:ntr + nht], 'hard_test', 'neg_coco_' + cat)

# ---------------------------------------------------------------- sızıntı kontrolü
train_bank = HashBank()
train_bank.add([r.get('dh') for r in sel if r['split'] == 'train'])
moved = collections.Counter()
for r in sel:
    if r['split'] in ('valid', 'test') and train_bank.mind(r.get('dh')) <= LEAK:
        moved[(r['role'], r['split'])] += 1
        r['split'] = 'drop'  # train'e taşımak grubu böler; neredeyse-kopya kare atılır
sel = [r for r in sel if r['split'] != 'drop']
# aynı uid iki kez seçildiyse ilkini tut
uniq, seen = [], set()
for r in sel:
    if r['uid'] not in seen:
        seen.add(r['uid'])
        uniq.append(r)
with open(f'{WORK}/selection.jsonl', 'w') as f:
    for r in uniq:
        f.write(json.dumps(r) + '\n')
print('dropped (leak):', dict(moved))
c = collections.Counter((r['split'], r['role']) for r in uniq)
for k in sorted(c):
    print(f'{k[0]:10s} {k[1]:18s} {c[k]}')
for sp in ('train', 'valid', 'test', 'hard_test'):
    rs = [r for r in uniq if r['split'] == sp]
    print(sp, len(rs), 'neg', sum(r['kind'] == 'neg' for r in rs))
