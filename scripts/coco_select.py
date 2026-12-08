"""COCO train2017'den uçaksız negatif adaylar -> work/cand_coco.jsonl (görseller raw/coco/img/)

Kategoriler caption anahtar kelimeleriyle: indoor, roof, water, sky (uçurtma/kuş), general.
Uçak/jet/drone/helikopter/havalimanı geçen veya 'airplane' etiketli görseller atılır.
Detaylı sahne tercihi: nesne sayısı yüksek olanlar önce.
"""
import sys, os, json, re, random, collections, glob, csv
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import concurrent.futures as cf

random.seed(7)
A = f'{RAW}/coco/annotations'
inst = json.load(open(f'{A}/instances_train2017.json'))
caps = json.load(open(f'{A}/captions_train2017.json'))
cat_name = {c['id']: c['name'] for c in inst['categories']}
objs = collections.defaultdict(list)
for a in inst['annotations']:
    objs[a['image_id']].append(cat_name[a['category_id']])
text = collections.defaultdict(str)
for c in caps['annotations']:
    text[c['image_id']] += ' ' + c['caption'].lower()

v3_coco = set()
for m in csv.DictReader(open(f'{RAW}/v3_core/aircraft_1cls_v3_core/manifest.csv')):
    mm = re.search(r'coco_(\d+)', m['origin_path'])
    if mm:
        v3_coco.add(int(mm.group(1)))

BAN = re.compile(r'\b(air ?planes?|planes?|jets?|aircrafts?|drones?|helicopters?|airports?|airliners?|runways?|glider|blimp)\b')
RULES = [
    ('indoor', re.compile(r'\b(kitchen|living room|bedroom|bathroom|office|classroom|restaurant|hallway|lobby|store|shop|indoors?|cafeteria|library|warehouse)\b')),
    ('roof', re.compile(r'\b(roofs?|rooftops?|roof tops?)\b')),
    ('water', re.compile(r'\b(pond|lake|river|canal|swimming pool|harbor|marina)\b')),
    ('sky', re.compile(r'\b(kites?|birds? (flying|in the sky)|flying in the sky|sky)\b')),
    ('general', re.compile(r'\b(street|city|town|building|field|park|market|crowd|traffic)\b')),
]
QUOTA = {'indoor': 260, 'roof': 240, 'water': 110, 'sky': 130, 'general': 130}

imgs = {i['id']: i for i in inst['images']}
buckets = collections.defaultdict(list)
for iid, im in imgs.items():
    if iid in v3_coco or 'airplane' in objs[iid] or BAN.search(text[iid]):
        continue
    for cat, rx in RULES:
        if rx.search(text[iid]):
            buckets[cat].append(iid)
            break

used, out = set(), []
for cat, q in QUOTA.items():
    ids = [i for i in buckets[cat] if i not in used]
    random.shuffle(ids)
    ids.sort(key=lambda i: -len(objs[i]))  # detaylı sahneler önce
    top = ids[:q * 3]
    random.shuffle(top)
    for i in top[:q]:
        used.add(i)
        im = imgs[i]
        out.append(dict(uid=f'coco_{i:012d}', src='coco', url=im['coco_url'], w=im['width'], h=im['height'],
                        boxes=[], group=f'coco:{i}', kind='neg', tags=dict(cat=cat, n_obj=len(objs[i])),
                        min_px=0, max_px=0))
    print(cat, len(buckets[cat]), '->', min(q, len(top)))

d = f'{RAW}/coco/img'
os.makedirs(d, exist_ok=True)


def f(r):
    r['img'] = fetch(r['url'], f"{d}/{r['uid']}.jpg")
    r['dh'] = dhash_path(r['img']) if r['img'] else None
    return r


with cf.ThreadPoolExecutor(12) as ex:
    out = [r for r in ex.map(f, out) if r['img']]
with open(f'{WORK}/cand_coco.jsonl', 'w') as fo:
    for r in out:
        fo.write(json.dumps(r) + '\n')
print('coco', len(out))
