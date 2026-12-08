"""M4: küçük hedef sentezi.
import os
(a) kopyala-yapıştır: train'deki gerçek uçak kırpıntıları (maskeli, yumuşak kenar) negatif arka planlara 6–28 px (640 ölçeği) boyda
(b) mozaik: 3x3 gerçek train pozitifi -> uçaklar ~1/3 boyda, bağlam gerçek
Kullanım: python synth_small.py <n_paste> <n_mosaic> <arka_plan_listesi.txt>
Çıktı: work/v5_synth/{images,labels}/, work/v5_synth/rows.jsonl
"""
import os, sys, csv, json, random
import cv2
import numpy as np

V4 = os.path.join(os.environ.get('ARIKOVANI_ROOT', '.'), 'final_datasetler/aircraft_1cls_v4_mix')
OUT = os.path.join(os.environ.get('ARIKOVANI_ROOT', '.'), 'dataset_v4_build/work/v5_synth')
REAL = {'v3_real', 'talon_real', 'savas_real', 'savas_real_sq', 'ul14k', 'talon_clear', 'harun_complex', 'syn_talon'}
TALON = {'talon_real', 'talon_clear', 'syn_talon'}


def yolo(p):
    if not os.path.exists(p):
        return []
    return [list(map(float, l.split()[1:])) for l in open(p) if l.strip()]


def crops_pool():
    out = []
    for r in csv.DictReader(open(f'{V4}/manifest.csv')):
        if r['split'] != 'train' or r['role'] not in REAL:
            continue
        w, h = int(r['width']), int(r['height'])
        lab = f"{V4}/{r['file'].replace('/images/', '/labels/').rsplit('.', 1)[0]}.txt"
        for cx, cy, bw, bh in yolo(lab):
            x1, y1, x2, y2 = (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h
            if max(x2 - x1, y2 - y1) >= 48 and x1 > 4 and y1 > 4 and x2 < w - 4 and y2 < h - 4:
                out.append((f"{V4}/{r['file']}", (x1, y1, x2, y2), r['role'] in TALON))
    return out


def cut(path, box):
    im = cv2.imread(path)
    x1, y1, x2, y2 = box
    mx, my = 0.12 * (x2 - x1), 0.12 * (y2 - y1)
    X1, Y1 = int(max(0, x1 - mx)), int(max(0, y1 - my))
    X2, Y2 = int(min(im.shape[1], x2 + mx)), int(min(im.shape[0], y2 + my))
    c = im[Y1:Y2, X1:X2]
    border = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])
    bg = np.median(border, axis=0)
    diff = np.abs(c.astype(np.int16) - bg).max(axis=2).astype(np.uint8)
    _, m = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n > 1:
        k = 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])
        m = np.where(lab == k, 255, 0).astype(np.uint8)
    frac = m.mean() / 255
    if not 0.08 < frac < 0.7:  # maske güvenilmez -> bu kırpıntıyı kullanma
        return None
    return c, m


def paste(bg, c, m, s_long, rng):
    if rng.random() < 0.5:
        c, m = c[:, ::-1], m[:, ::-1]
    ang = rng.uniform(-30, 30)
    H, W = c.shape[:2]
    R = cv2.getRotationMatrix2D((W / 2, H / 2), ang, 1)
    c = cv2.warpAffine(np.ascontiguousarray(c), R, (W, H), borderMode=cv2.BORDER_REPLICATE)
    m = cv2.warpAffine(np.ascontiguousarray(m), R, (W, H))
    ys, xs = np.nonzero(m > 127)
    if len(xs) < 5:
        return None
    c, m = c[ys.min():ys.max() + 1, xs.min():xs.max() + 1], m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    f = s_long / max(c.shape[:2])
    nw, nh = max(2, round(c.shape[1] * f)), max(2, round(c.shape[0] * f))
    c = cv2.resize(c, (nw, nh), interpolation=cv2.INTER_AREA)
    a = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    a = cv2.GaussianBlur(a, (3, 3), 0.6)[..., None]
    Hb, Wb = bg.shape[:2]
    top = rng.random() < 0.6  # çoğunlukla ufkun üstü/gökyüzü bölgesi
    y = rng.randint(0, max(1, int(Hb * (0.5 if top else 0.95)) - nh))
    x = rng.randint(0, Wb - nw - 1)
    roi = bg[y:y + nh, x:x + nw].astype(np.float32)
    cf = c.astype(np.float32)
    cf = cf + 0.3 * (roi.mean((0, 1)) - cf.mean((0, 1)))  # ışığı arka plana yaklaştır
    if rng.random() < 0.5:
        cf = cv2.GaussianBlur(cf, (3, 3), rng.uniform(0.3, 0.9))
    bg[y:y + nh, x:x + nw] = np.clip(a * cf + (1 - a) * roi, 0, 255).astype(np.uint8)
    return (x, y, x + nw, y + nh)


def save(name, img, boxes, kind, rows, rng):
    h, w = img.shape[:2]
    cv2.imwrite(f'{OUT}/images/{name}.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, rng.randint(60, 92)])
    with open(f'{OUT}/labels/{name}.txt', 'w') as f:
        for x1, y1, x2, y2 in boxes:
            f.write(f'0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n')
    rows.append(dict(uid=name, src='v5synth', kind=kind, img=f'{OUT}/images/{name}.jpg', w=w, h=h, n=len(boxes)))


def main(n_paste, n_mosaic, bg_list):
    rng = random.Random(7)
    os.makedirs(f'{OUT}/images', exist_ok=True); os.makedirs(f'{OUT}/labels', exist_ok=True)
    pool = crops_pool()
    talon = [p for p in pool if p[2]]
    print('kırpıntı havuzu', len(pool), 'talon', len(talon))
    bgs = [l.strip() for l in open(bg_list) if l.strip()]
    rng.shuffle(bgs)
    rows = []
    for i in range(n_paste):
        bg = cv2.imread(bgs[i % len(bgs)])
        s = 1280 / max(bg.shape[:2])
        if s < 1:
            bg = cv2.resize(bg, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        boxes = []
        for _ in range(rng.choice([1, 1, 2, 3])):
            for _try in range(10):
                src = rng.choice(talon) if rng.random() < 0.35 else rng.choice(pool)
                cm = cut(src[0], src[1])
                if cm:
                    break
            if not cm:
                continue
            c, m = cm
            s_long = rng.uniform(6, 28) * max(bg.shape[:2]) / 640
            b = paste(bg, c, m, s_long, rng)
            if b:
                boxes.append(b)
        if boxes:
            save(f'v5syn_paste_{i:04d}', bg, boxes, 'small_paste', rows, rng)
    pos = sorted({p[0] for p in pool})
    for i in range(n_mosaic):
        T = 426
        canvas = np.zeros((3 * T, 3 * T, 3), np.uint8)
        boxes = []
        for k, p in enumerate(rng.sample(pos, 9)):
            im = cv2.imread(p)
            h, w = im.shape[:2]
            f = T / max(h, w)
            im = cv2.resize(im, (round(w * f), round(h * f)), interpolation=cv2.INTER_AREA)
            ox, oy = (k % 3) * T + (T - im.shape[1]) // 2, (k // 3) * T + (T - im.shape[0]) // 2
            canvas[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
            lab = p.replace('/images/', '/labels/').rsplit('.', 1)[0] + '.txt'
            for cx, cy, bw, bh in yolo(lab):
                boxes.append((ox + (cx - bw / 2) * im.shape[1], oy + (cy - bh / 2) * im.shape[0],
                              ox + (cx + bw / 2) * im.shape[1], oy + (cy + bh / 2) * im.shape[0]))
        save(f'v5syn_mosaic_{i:04d}', canvas, boxes, 'small_mosaic', rows, rng)
    with open(f'{OUT}/rows.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r) + '\n')
    print('üretildi', len(rows))


if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
