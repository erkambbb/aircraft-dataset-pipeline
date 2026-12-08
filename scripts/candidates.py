"""Her kaynak için aday tablosu üretir: work/cand_<src>.jsonl

Satır alanları:
  uid, src, img (yerel yol) veya url, w, h, boxes [[cx,cy,w,h] normalize],
  group (sızıntı grubu), kind ('pos'|'neg'), tags (dict), dh (dHash int, varsa),
  min_px/max_px (1280 uzun kenara göre en küçük/en büyük kutu kenarı)
Kullanım: python -I candidates.py <src> [<src> ...]
"""
import sys, os, json, csv, re, glob, collections, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(__file__))
from common import *


def row(uid, src, w, h, boxes, group, tags, img=None, url=None, dh=None, extra=None):
    mn, mx = box_px(boxes, w, h)
    r = dict(uid=uid, src=src, img=img, url=url, w=w, h=h, boxes=boxes, group=group,
             kind='pos' if boxes else 'neg', tags=tags, dh=dh, min_px=round(mn, 1), max_px=round(mx, 1))
    if extra:
        r.update(extra)
    return r


def hash_many(paths):
    with cf.ThreadPoolExecutor(8) as ex:
        return list(ex.map(lambda p: dhash_path(p) if p and os.path.exists(p) else None, paths))


def c_v3core():
    R = f'{RAW}/v3_core/aircraft_1cls_v3_core'
    M = list(csv.DictReader(open(f'{R}/manifest.csv')))
    out = []
    for m in M:
        img = f"{R}/{m['filepath']}"
        lab = img.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
        b = read_yolo(lab)
        uid = 'v3_' + os.path.basename(img).rsplit('.', 1)[0]
        grp = m['group_id'] or m['orig_sequence_id'] or uid
        tags = {k: m[k] for k in ('split', 'source_id', 'neg_type', 'airframe_type', 'viewpoint', 'background', 'has_osd')}
        out.append(row(uid, 'v3core', int(m['width']), int(m['height']), b, 'v3:' + grp, tags, img=img))
    for r, h in zip(out, hash_many([r['img'] for r in out])):
        r['dh'] = h
    return out


def c_v4():
    st = {}
    for x in csv.DictReader(open(f'{V4}/../uav_fleet_v4/state_data.csv')):
        st.setdefault(x['filename'], x)
    out = []
    for sp in ('train', 'valid'):
        for img in sorted(glob.glob(f'{V4}/images/{sp}/*.jpg')):
            n = os.path.basename(img)
            m = re.match(r'(u\d+|m\d|bg)_(\d+)_(\d+)\.jpg', n)
            b = read_yolo(f'{V4}/labels/{sp}/' + n[:-4] + '.txt')
            s = st.get(n, {})
            tags = dict(split=sp, model=s.get('model', ''), loc=s.get('loc', ''), clouds=s.get('clouds', ''),
                        prefix=m.group(1))
            out.append(row('v4_' + n[:-4], 'v4', 1280, 720, b, f'v4:{m.group(1)}_{m.group(2)}', tags, img=img))
    return out  # dHash seçim sonrası gerekmez (render, kaynak içi tekrar yok)


def c_ul(name):
    out = []
    for l in open(f'{RAW}/{name}/manifest.ndjson'):
        x = json.loads(l)
        if x['type'] != 'image':
            continue
        a = x.get('annotations') or {}
        b = [v[1:5] for v in a.get('boxes', []) + a.get('pose', [])]
        grp = vid_group(x['file'])
        out.append(row(f'{name}_' + x['file'].rsplit('.', 1)[0][:80], name, x['width'], x['height'], b,
                       f'{name}:{grp}', dict(split=x['split'], prefix=grp), url=x['url']))
    return out


def c_rf(name):
    D = json.load(open(f'{RAW}/{name}/detail.json'))
    out = []
    for x in D:
        a = x.get('annotation') or {}
        W, H = a.get('width'), a.get('height')
        if not W:
            continue
        labels = [bb['label'] for bb in a.get('boxes', [])]
        b = [[float(bb['x']) / W, float(bb['y']) / H, float(bb['width']) / W, float(bb['height']) / H]
             for bb in a.get('boxes', [])]
        grp = vid_group(x['name'])
        th = f"{RAW}/{name}/thumbs/{x['id']}.jpg"
        out.append(row(f"{name}_{x['id']}", name, W, H, b, f'{name}:{grp}',
                       dict(split=x['proj_split'], prefix=grp, labels=sorted(set(labels)), name=x['name']),
                       url=x['urls']['original'], extra={'thumb': th}))
    for r, h in zip(out, hash_many([r['thumb'] for r in out])):
        r['dh'] = h
    return out


def c_aid():
    keep = {'Pond': 3, 'River': 3, 'DenseResidential': 3, 'MediumResidential': 2, 'SparseResidential': 2,
            'Industrial': 2, 'Commercial': 1, 'Church': 1, 'Park': 2, 'Parking': 1, 'Farmland': 1, 'Beach': 1,
            'StorageTanks': 1, 'School': 1, 'Center': 1, 'Square': 1, 'Playground': 1, 'Resort': 1, 'Bridge': 1,
            'Meadow': 1, 'Forest': 1, 'Mountain': 1, 'BareLand': 1, 'Desert': 1, 'Viaduct': 1, 'RailwayStation': 1}
    out = []
    for cls, wgt in keep.items():
        for img in sorted(glob.glob(f'{RAW}/aerial/AID/{cls}/*.jpg')):
            uid = 'aid_' + os.path.basename(img)[:-4]
            out.append(row(uid, 'aid', 600, 600, [], 'aid:' + uid, dict(cls=cls, weight=wgt), img=img))
    return out


if __name__ == '__main__':
    fns = {'v3core': c_v3core, 'v4': c_v4, 'ul_pose': lambda: c_ul('ul_pose'), 'ul_14k': lambda: c_ul('ul_14k'),
           'rf_talontespit': lambda: c_rf('rf_talontespit'), 'rf_harun': lambda: c_rf('rf_harun'),
           'rf_savas': lambda: c_rf('rf_savas'), 'aid': c_aid}
    os.makedirs(WORK, exist_ok=True)
    for s in sys.argv[1:]:
        rows = fns[s]()
        with open(f'{WORK}/cand_{s}.jsonl', 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        k = collections.Counter(r['kind'] for r in rows)
        print(s, len(rows), dict(k))
