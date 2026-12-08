"""Final dataset tutarlılık kontrolü. Hata varsa exit 1."""
import sys, os, json, csv, glob, collections
sys.path.insert(0, os.path.dirname(__file__))
from common import *
OUT = os.environ.get('DS_OUT', OUT)
from PIL import Image

bad = []
SPL = ('train', 'valid', 'test', 'hard_test')
groups = collections.defaultdict(set)
for r in csv.DictReader(open(f'{OUT}/manifest.csv')):
    groups[r['group']].add(r['split'])
    if r['split'] in ('valid', 'test') and r['source'] in ('v4', 'aid', 'coco'):
        bad.append(f"real-only ihlali: {r['file']}")
leak = {g: s for g, s in groups.items() if len(s & {'train'}) and len(s & {'valid', 'test'})}
if leak:
    bad.append(f'grup sızıntısı: {len(leak)} grup, ör. {list(leak.items())[:3]}')

for sp in SPL:
    ims = {os.path.basename(p)[:-4] for p in glob.glob(f'{OUT}/{sp}/images/*.jpg')}
    lbs = {os.path.basename(p)[:-4] for p in glob.glob(f'{OUT}/{sp}/labels/*.txt')}
    if ims != lbs:
        bad.append(f'{sp}: görsel/etiket uyuşmazlığı {len(ims ^ lbs)}')
    coco = json.load(open(f'{OUT}/{sp}/_annotations.coco.json'))
    assert [c['id'] for c in coco['categories']] == [0]
    if len(coco['images']) != len(ims):
        bad.append(f'{sp}: COCO görsel sayısı {len(coco["images"])} != {len(ims)}')
    n_yolo = sum(1 for p in glob.glob(f'{OUT}/{sp}/labels/*.txt') for l in open(p) if l.strip())
    if n_yolo != len(coco['annotations']):
        bad.append(f'{sp}: kutu sayısı YOLO {n_yolo} != COCO {len(coco["annotations"])}')
    # örnek görsel boyutu COCO ile aynı mı
    for im in coco['images'][::97]:
        with Image.open(f"{OUT}/{sp}/{im['file_name']}") as I:
            if I.size != (im['width'], im['height']):
                bad.append(f"{sp}: boyut uyuşmazlığı {im['file_name']}")
    for p in glob.glob(f'{OUT}/{sp}/labels/*.txt'):
        for l in open(p):
            v = l.split()
            if v and (v[0] != '0' or not all(0 <= float(x) <= 1 for x in v[1:]) or len(v) != 5):
                bad.append(f'{sp}: geçersiz satır {p}: {l.strip()}')
    print(f'{sp:9s} images={len(ims):6d} boxes={len(coco["annotations"]):6d} neg={sum(1 for p in glob.glob(f"{OUT}/{sp}/labels/*.txt") if os.path.getsize(p) == 0)}')

print('\n'.join(bad[:20]) if bad else 'OK: tüm kontroller geçti')
sys.exit(1 if bad else 0)
