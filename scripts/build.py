"""selection.jsonl -> final dataset (YOLO + COCO) — final_datasetler/aircraft_1cls_v4_mix

- Görseller uzun kenar <= 1280, JPEG q=92, EXIF düzeltilmiş
- Kutular [0,1]'e kırpılır, < 1 px kenarlı kutular atılır
- Her split: images/, labels/, _annotations.coco.json (file_name 'images/<ad>.jpg', tek kategori id 0)
"""
import sys, os, json, re, csv, shutil, collections, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from PIL import Image, ImageOps

MAXS = 1280
SPLITS = ('train', 'valid', 'test', 'hard_test')
S = [json.loads(l) for l in open(f'{WORK}/selection.jsonl')]

if os.path.exists(OUT):
    shutil.rmtree(OUT)
for sp in SPLITS:
    os.makedirs(f'{OUT}/{sp}/images')
    os.makedirs(f'{OUT}/{sp}/labels')


def safe(uid):
    return re.sub(r'[^A-Za-z0-9_.-]', '_', uid)[:120]


def one(r):
    src = r.get('img')
    if not src:
        d = f"{RAW}/{r['src']}/orig"
        os.makedirs(d, exist_ok=True)
        src = fetch(r['url'], f"{d}/{safe(r['uid'])}.jpg")
        if not src:
            return None, 'download'
    try:
        im = Image.open(src)
        im = ImageOps.exif_transpose(im).convert('RGB')
    except Exception:
        return None, 'decode'
    W, H = im.size
    # etiket koordinatları kaynak boyutuna göre normalize; en-boy uyuşmazlığı varsa (döndürülmüş vb.) atla
    if r['boxes'] and abs(W / H - r['w'] / r['h']) > 0.02:
        return None, f'aspect {W}x{H} vs {r["w"]}x{r["h"]}'
    s = min(1.0, MAXS / max(W, H))
    if s < 1.0:
        im = im.resize((round(W * s), round(H * s)), Image.LANCZOS)
    w, h = im.size
    boxes = []
    for cx, cy, bw, bh in r['boxes']:
        x1, y1 = max(0.0, cx - bw / 2), max(0.0, cy - bh / 2)
        x2, y2 = min(1.0, cx + bw / 2), min(1.0, cy + bh / 2)
        if (x2 - x1) * w < 1 or (y2 - y1) * h < 1:
            continue
        boxes.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    if r['kind'] == 'pos' and not boxes:
        return None, 'no box left'
    name = safe(r['uid'])
    im.save(f"{OUT}/{r['split']}/images/{name}.jpg", quality=92)
    with open(f"{OUT}/{r['split']}/labels/{name}.txt", 'w') as f:
        for b in boxes:
            f.write('0 %.6f %.6f %.6f %.6f\n' % b)
    return dict(name=name, split=r['split'], role=r['role'], src=r['src'], group=r['group'], w=w, h=h,
                boxes=boxes, uid=r['uid'], url=r.get('url') or '', tags=r.get('tags', {})), None


with cf.ThreadPoolExecutor(12) as ex:
    res = list(ex.map(one, S))
done = [x for x, e in res if x]
errs = collections.Counter(e.split(' ')[0] for x, e in res if e)
print('built', len(done), 'errors', dict(errs))

# COCO
for sp in SPLITS:
    imgs, anns = [], []
    for i, d in enumerate(sorted([d for d in done if d['split'] == sp], key=lambda d: d['name'])):
        imgs.append(dict(id=i, file_name=f"images/{d['name']}.jpg", width=d['w'], height=d['h']))
        for cx, cy, bw, bh in d['boxes']:
            x, y, ww, hh = (cx - bw / 2) * d['w'], (cy - bh / 2) * d['h'], bw * d['w'], bh * d['h']
            anns.append(dict(id=len(anns), image_id=i, category_id=0, bbox=[round(x, 2), round(y, 2), round(ww, 2), round(hh, 2)],
                             area=round(ww * hh, 2), iscrowd=0))
    coco = dict(info=dict(description='aircraft_1cls_v4_mix ' + sp), licenses=[],
                categories=[dict(id=0, name='aircraft', supercategory='none')], images=imgs, annotations=anns)
    json.dump(coco, open(f'{OUT}/{sp}/_annotations.coco.json', 'w'))

# manifest
with open(f'{OUT}/manifest.csv', 'w', newline='') as f:
    wr = csv.writer(f)
    wr.writerow(['split', 'file', 'role', 'source', 'group', 'width', 'height', 'n_boxes', 'min_box_px', 'origin'])
    for d in sorted(done, key=lambda d: (d['split'], d['name'])):
        mn = min([min(b[2] * d['w'], b[3] * d['h']) for b in d['boxes']], default=0)
        wr.writerow([d['split'], f"{d['split']}/images/{d['name']}.jpg", d['role'], d['src'], d['group'], d['w'], d['h'],
                     len(d['boxes']), round(mn, 1), d['url'] or d['uid']])

for fn, test in (('data.yaml', 'test/images'), ('data_hard.yaml', 'hard_test/images')):
    open(f'{OUT}/{fn}', 'w').write(
        'path: .  # Kaggle notebook bunu /kaggle/input/... ile değiştirir\n'
        f'train: train/images\nval: valid/images\ntest: {test}\n\nnc: 1\nnames:\n  0: aircraft\n')

c = collections.Counter((d['split'], d['role']) for d in done)
json.dump({f'{k[0]}/{k[1]}': v for k, v in sorted(c.items())}, open(f'{WORK}/build_counts.json', 'w'), indent=1)
for sp in SPLITS:
    ds = [d for d in done if d['split'] == sp]
    print(sp, len(ds), 'neg', sum(not d['boxes'] for d in ds), 'boxes', sum(len(d['boxes']) for d in ds))
