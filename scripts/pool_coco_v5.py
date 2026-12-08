"""v5 için COCO negatif havuzu: v4'te kullanılmayan, uçaksız görseller -> work/pool_coco_v5.jsonl, raw/coco/img_v5/
Kategoriler: sym (simetrik/uçağa benzeyen şekiller, M2), mine (genel, M1 madenciliği için)."""
import os, re, json, random, collections, csv, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(__file__))
from common import RAW, WORK, fetch

A = f'{RAW}/coco/annotations'
inst = json.load(open(f'{A}/instances_train2017.json'))
caps = json.load(open(f'{A}/captions_train2017.json'))
cat = {c['id']: c['name'] for c in inst['categories']}
objs = collections.defaultdict(list)
for a in inst['annotations']:
    objs[a['image_id']].append(cat[a['category_id']])
text = collections.defaultdict(str)
for c in caps['annotations']:
    text[c['image_id']] += ' ' + c['caption'].lower()
used = set()
for m in csv.DictReader(open(f'{RAW}/v3_core/aircraft_1cls_v3_core/manifest.csv')):
    mm = re.search(r'coco_(\d+)', m['origin_path'])
    if mm:
        used.add(int(mm.group(1)))
for l in open(f'{WORK}/cand_coco.jsonl'):
    used.add(int(json.loads(l)['uid'].split('_')[1]))

BAN = re.compile(r'\b(air ?planes?|planes?|jets?|aircrafts?|drones?|helicopters?|airports?|airliners?|glider|blimp|airfield|hangar)\b')
SYM_OBJ = {'kite', 'bird', 'stop sign', 'traffic light', 'clock', 'umbrella', 'frisbee', 'parking meter', 'fire hydrant'}
SYM_TXT = re.compile(r'\b(kites?|birds? (flying|in the sky|soaring)|seagulls?|signs?|logos?|symbols?|cross(es)?|windmills?|wind turbines?|'
                     r'power lines?|towers?|antennas?|aerial view|from above|overhead view|helipad|runway|tarmac|road markings?|'
                     r'crosswalk|parking lot|solar panels?|satellite dish)\b')
img = {i['id']: i for i in inst['images']}
sym, mine = [], []
for iid, im in img.items():
    if iid in used or 'airplane' in objs[iid] or BAN.search(text[iid].replace('runway', '')):
        continue
    if SYM_TXT.search(text[iid]) or SYM_OBJ & set(objs[iid]):
        sym.append(iid)
    elif len(objs[iid]) >= 6:
        mine.append(iid)
random.seed(5)
random.shuffle(sym); random.shuffle(mine)
pick = [(i, 'sym') for i in sym[:2200]] + [(i, 'mine') for i in mine[:2000]]
print('sym aday', len(sym), 'mine aday', len(mine), '-> indirilecek', len(pick))
d = f'{RAW}/coco/img_v5'
os.makedirs(d, exist_ok=True)


def f(x):
    i, kind = x
    im = img[i]
    p = fetch(im['coco_url'], f'{d}/coco_{i:012d}.jpg')
    return dict(uid=f'coco_{i:012d}', src='coco', kind=kind, img=p, w=im['width'], h=im['height'],
                objs=sorted(set(objs[i])), caption=text[i][:200]) if p else None


with ThreadPoolExecutor(16) as ex:
    rows = [r for r in ex.map(f, pick) if r]
with open(f'{WORK}/pool_coco_v5.jsonl', 'w') as fo:
    for r in rows:
        fo.write(json.dumps(r) + '\n')
print('indirildi', len(rows))
