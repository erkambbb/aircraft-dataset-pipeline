"""aircraft_1cls_v5 = v4_mix (valid/test/hard_test aynen) + train'e v5 eklemeleri (M1–M4 + kullanıcı görseli).
Girdi: work/selection_v5.jsonl, work/v5_synth/rows.jsonl. v4 dosyaları hardlink ile alınır (disk tasarrufu).
"""
import os, re, csv, json, shutil, collections
from PIL import Image, ImageOps

B = '${ARIKOVANI_ROOT:-.}'
V4 = f'{B}/final_datasetler/aircraft_1cls_v4_mix'
V5 = f'{B}/final_datasetler/aircraft_1cls_v5'
W = f'{B}/dataset_v4_build/work'
ROLE = dict(M1='neg_mined', M2='neg_symmetric', M3='pos_context_hard', small_paste='syn_small_paste',
            small_mosaic='syn_small_mosaic', user='pos_user_runway')
USER_IMG = f'{B}/dataset_v4_build/negatifeklenecek.png'
USER_BOX = (8, 293, 58, 320)  # pembe uçak (piksel, 339x431 görselde); pist etiketsiz kalır


def safe(u):
    return re.sub(r'[^A-Za-z0-9_.-]', '_', u)[:120]


DROP = {l.strip() for l in open(f'{W}/v5_drop.txt') if l.strip()}  # v4'ten çıkarılan kolay negatifler (train/images/...)


def link_tree():
    if os.path.exists(V5):
        shutil.rmtree(V5)
    drop_lab = {d.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt' for d in DROP}
    for root, _, files in os.walk(V4):
        rel = os.path.relpath(root, V4)
        os.makedirs(f'{V5}/{rel}', exist_ok=True)
        for f in files:
            if f in ('dataset-metadata.json', 'README.md') or (f == '_annotations.coco.json' and rel == 'train'):
                continue
            src, dst = f'{root}/{f}', f'{V5}/{rel}/{f}'
            if f'{rel}/{f}' in DROP or f'{rel}/{f}' in drop_lab:
                continue
            if f == 'manifest.csv':
                rows = list(csv.reader(open(src)))
                csv.writer(open(dst, 'w', newline='')).writerows([r for r in rows if r[1] not in DROP])
            elif f.endswith(('.csv', '.yaml')):
                shutil.copy(src, dst)
            else:
                os.link(src, dst)


def put(name, src, boxes, crop=None):
    """boxes: normalize cx,cy,w,h (orijinal görsele göre). crop: normalize x1,y1,x2,y2."""
    im = ImageOps.exif_transpose(Image.open(src)).convert('RGB')
    w, h = im.size
    if crop:
        x1, y1, x2, y2 = crop
        im = im.crop((int(x1 * w), int(y1 * h), int(x2 * w), int(y2 * h)))
        boxes = []
    s = min(1.0, 1280 / max(im.size))
    if s < 1:
        im = im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.LANCZOS)
    im.save(f'{V5}/train/images/{name}.jpg', quality=92)
    out = []
    for cx, cy, bw, bh in boxes:
        x1, y1 = max(0, cx - bw / 2), max(0, cy - bh / 2)
        x2, y2 = min(1, cx + bw / 2), min(1, cy + bh / 2)
        if (x2 - x1) * im.size[0] >= 1 and (y2 - y1) * im.size[1] >= 1:
            out.append(((x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
    with open(f'{V5}/train/labels/{name}.txt', 'w') as f:
        f.writelines(f'0 {a:.6f} {b:.6f} {c:.6f} {d:.6f}\n' for a, b, c, d in out)
    mn = min([min(b[2] * im.size[0], b[3] * im.size[1]) for b in out], default=0)
    return im.size, len(out), mn


def main():
    link_tree()
    man = open(f'{V5}/manifest.csv', 'a', newline='')
    wr = csv.writer(man)
    cnt = collections.Counter()
    items = [json.loads(l) for l in open(f'{W}/selection_v5.jsonl')]
    items += [dict(r, M=r['kind'], boxes=None) for r in (json.loads(l) for l in open(f'{W}/v5_synth/rows.jsonl'))]
    items.append(dict(uid='user_runway_pink', src='user', img=USER_IMG, M='user', group='user:runway',
                      boxes=[((USER_BOX[0] + USER_BOX[2]) / 2 / 339, (USER_BOX[1] + USER_BOX[3]) / 2 / 431,
                              (USER_BOX[2] - USER_BOX[0]) / 339, (USER_BOX[3] - USER_BOX[1]) / 431)]))
    for r in items:
        name = 'v5_' + safe(r['uid'])
        if r['boxes'] is None:  # sentetik: görsel+etiket hazır
            shutil.copy(r['img'], f'{V5}/train/images/{name}.jpg')
            shutil.copy(r['img'].replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt', f'{V5}/train/labels/{name}.txt')
            lab = [list(map(float, l.split()[1:])) for l in open(f'{V5}/train/labels/{name}.txt') if l.strip()]
            size, n = Image.open(r['img']).size, len(lab)
            mn = min([min(b[2] * size[0], b[3] * size[1]) for b in lab], default=0)
        else:
            size, n, mn = put(name, r['img'], r['boxes'], r.get('crop'))
        wr.writerow(['train', f'train/images/{name}.jpg', ROLE[r['M']], r['src'], r.get('group', f"v5:{name}"),
                     size[0], size[1], n, round(mn, 1), r['uid']])
        cnt[ROLE[r['M']]] += 1
    man.close()
    # train COCO json yeniden
    imgs, anns = [], []
    for k, f in enumerate(sorted(os.listdir(f'{V5}/train/images'))):
        w, h = Image.open(f'{V5}/train/images/{f}').size
        imgs.append(dict(id=k, file_name=f'images/{f}', width=w, height=h))
        for l in open(f'{V5}/train/labels/{f.rsplit(".", 1)[0]}.txt'):
            if l.strip():
                _, cx, cy, bw, bh = map(float, l.split())
                bb = [round((cx - bw / 2) * w, 2), round((cy - bh / 2) * h, 2), round(bw * w, 2), round(bh * h, 2)]
                anns.append(dict(id=len(anns), image_id=k, category_id=0, bbox=bb, area=round(bb[2] * bb[3], 2), iscrowd=0))
    json.dump(dict(info={'description': 'aircraft_1cls_v5 train'}, licenses=[],
                   categories=[{'id': 0, 'name': 'aircraft', 'supercategory': 'none'}], images=imgs, annotations=anns),
              open(f'{V5}/train/_annotations.coco.json', 'w'))
    json.dump(dict(title='aircraft-1cls-v5', id='<kaggle-user>/aircraft-1cls-v5', isPrivate=True,
                   licenses=[{'name': 'other'}]), open(f'{V5}/dataset-metadata.json', 'w'), indent=1)
    print(dict(cnt), 'toplam eklenen', sum(cnt.values()), 'train görsel', len(imgs), 'kutu', len(anns))


if __name__ == '__main__':
    main()
