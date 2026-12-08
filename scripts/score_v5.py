"""Havuzdaki her görseli v4 YOLO + RF-DETR ile skorla -> work/score_v5_<model>.jsonl
import os
Satır: uid, dets [[x1,y1,x2,y2,s] normalize], neg için max skor, pos için kaçırılan GT sayısı (IoU<0.3 @ conf>=0.35).
Kullanım: python score_v5.py <yolo|rfdetr> [havuz.jsonl]
"""
import os, sys, json
import cv2
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from infer_test import load

W = os.path.join(os.environ.get('ARIKOVANI_ROOT', '.'), 'dataset_v4_build/work')


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)


def main(kind, pool=f'{W}/pool_v5.jsonl', out=None):
    run = load(kind, 0.2)
    out = out or f'{W}/score_v5_{kind}.jsonl'
    done = {json.loads(l)['uid'] for l in open(out)} if os.path.exists(out) else set()
    rows = [json.loads(l) for l in open(pool)]
    with open(out, 'a') as fo:
        for k, r in enumerate(rows):
            if r['uid'] in done:
                continue
            im = cv2.imread(r['img'])
            if im is None:
                continue
            h, w = im.shape[:2]
            d = [[x1 / w, y1 / h, x2 / w, y2 / h, s] for x1, y1, x2, y2, s in run(im)]
            gt = [[cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2] for cx, cy, bw, bh in r['boxes']]
            hi = [x for x in d if x[4] >= 0.35]
            miss = sum(1 for g in gt if not any(iou(g, x) >= 0.3 for x in hi))
            fp = [x for x in d if not any(iou(g, x) >= 0.3 for g in gt)]
            fo.write(json.dumps(dict(uid=r['uid'], dets=[[round(v, 4) for v in x] for x in d],
                                     max_fp=max([x[4] for x in fp], default=0), miss=miss, n_gt=len(gt))) + '\n')
            if k % 500 == 0:
                print(k, len(rows), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
