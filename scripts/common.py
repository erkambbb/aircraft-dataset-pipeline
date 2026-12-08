"""Ortak yardımcılar: hash, yollar, kutu işlemleri."""
import os, json, re
from PIL import Image, ImageOps

BASE = os.path.join(os.environ.get('ARIKOVANI_ROOT', '.'), 'dataset_v4_build')
RAW = f'{BASE}/raw'
WORK = f'{BASE}/work'
V4 = os.path.join(os.environ.get('ARIKOVANI_ROOT', '.'), 'VisionBasedAircraftDAA/datasets/uav_fleet_v4_cam')
OUT = os.path.join(os.environ.get('ARIKOVANI_ROOT', '.'), 'final_datasetler/aircraft_1cls_v4_mix')


def dhash(img, size=8):
    """64-bit difference hash (gri, (size+1)xsize)."""
    g = img.convert('L').resize((size + 1, size), Image.BILINEAR)
    px = list(g.getdata())
    v = 0
    for r in range(size):
        for c in range(size):
            v = (v << 1) | (px[r * (size + 1) + c] > px[r * (size + 1) + c + 1])
    return v


def dhash_path(p):
    try:
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            return dhash(im)
    except Exception:
        return None


def ham(a, b):
    return bin(a ^ b).count('1')


def read_yolo(p):
    """YOLO txt -> [[cx,cy,w,h], ...] (sınıf yok sayılır, tek sınıf)."""
    out = []
    if p and os.path.exists(p):
        for l in open(p):
            v = l.split()
            if len(v) >= 5:
                out.append([float(x) for x in v[1:5]])
    return out


def box_px(boxes, w, h, ref=1280):
    """Kutuların ref uzun kenara ölçeklenmiş (min_side, max_side) piksel değerleri."""
    s = ref / max(w, h)
    mins = [min(b[2] * w, b[3] * h) * s for b in boxes]
    maxs = [max(b[2] * w, b[3] * h) * s for b in boxes]
    return (min(mins) if mins else 0.0, max(maxs) if maxs else 0.0)


def vid_group(name):
    """Dosya adından video/sekans grubu: sondaki kare numarası ve roboflow eki atılır."""
    s = re.sub(r'(_(jpg|jpeg|png|JPG|PNG))?\.rf\.[0-9a-f]+', '', name)
    s = s.rsplit('.', 1)[0]
    s = re.sub(r'[-_ (]*f?\d+\)?-?$', '', s)
    return s or 'misc'


def fetch(url, path):
    """URL'yi path'e indir (varsa atla), 3 deneme. Başarılıysa path, değilse None."""
    import urllib.request
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return path
    for _ in range(3):
        try:
            data = urllib.request.urlopen(url, timeout=90).read()
            open(path, 'wb').write(data)
            return path
        except Exception:
            pass
    return None
