"""Test klasöründeki fotoğraf ve videoları YOLO26n ve RF-DETR Femto ile işler.
import os

Kullanım: python infer_test.py <yolo|rfdetr> <giriş_klasörü> <çıkış_klasörü> [--conf 0.35]
Çıktı: kutulu fotoğraflar, kutulu video (mp4, h264), detections.csv, ozet.txt (FPS dahil)
"""
import sys, os, glob, csv, time, argparse, subprocess
import cv2
import numpy as np

R = os.path.join(os.environ.get('ARIKOVANI_ROOT', '.'), 'dataset_v4_build/results')
W_YOLO = os.environ.get('W_YOLO', f'{R}/yolo26n/runs/yolo26n_v4mix/weights/best.pt')
W_RF = os.environ.get('W_RF', f'{R}/rfdetr_femto/rfdetr_femto_v4mix/checkpoint_best_total.pth')
COLOR = {'yolo': (0, 200, 255), 'rfdetr': (255, 120, 0)}
NAME = {'yolo': 'YOLO26n 640', 'rfdetr': 'RF-DETR Femto 384'}


def load(kind, conf):
    """(frame_bgr) -> [(x1,y1,x2,y2,score), ...] döndüren fonksiyon."""
    if kind == 'yolo':
        from ultralytics import YOLO
        m = YOLO(W_YOLO)

        def run(img):
            r = m.predict(img, imgsz=640, conf=conf, device=0, verbose=False)[0]
            b = r.boxes
            return [(*xy, float(s)) for xy, s in zip(b.xyxy.cpu().numpy().tolist(), b.conf.cpu().numpy())]
        return run
    from rfdetr import RFDETR
    from PIL import Image
    m = RFDETR.from_checkpoint(W_RF, trust_checkpoint=True)
    try:
        m.optimize_for_inference()
    except Exception as e:  # optimize başarısızsa düz modelle devam
        print('optimize_for_inference atlandı:', str(e)[:120])

    def run(img):
        d = m.predict(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)), threshold=conf)
        return [(*xy, float(s)) for xy, s in zip(d.xyxy.tolist(), d.confidence)]
    return run


def draw(img, dets, kind, fps=None):
    c = COLOR[kind]
    t = max(2, img.shape[1] // 640)
    for x1, y1, x2, y2, s in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(img, p1, p2, c, t)
        lab = f'aircraft {s:.2f}'
        (tw, th), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, t)
        y = max(th + 4, p1[1])
        cv2.rectangle(img, (p1[0], y - th - 4), (p1[0] + tw + 4, y), c, -1)
        cv2.putText(img, lab, (p1[0] + 2, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, (0, 0, 0), t)
    head = NAME[kind] + (f'  {fps:.0f} FPS' if fps else '')
    cv2.putText(img, head, (12, 14 + 18 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * t, (0, 0, 0), 3 * t)
    cv2.putText(img, head, (12, 14 + 18 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * t, (255, 255, 255), t)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['yolo', 'rfdetr'])
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--conf', type=float, default=0.35)
    a = ap.parse_args()
    os.makedirs(f'{a.out}/fotograflar', exist_ok=True)
    run = load(a.kind, a.conf)
    rows, times = [], []

    imgs = sorted(p for p in glob.glob(f'{a.src}/*') if p.lower().endswith(('.jpg', '.jpeg', '.png')))
    run(cv2.imread(imgs[0]))  # ısınma
    for p in imgs:
        img = cv2.imread(p)
        t0 = time.perf_counter(); d = run(img); times.append(time.perf_counter() - t0)
        cv2.imwrite(f'{a.out}/fotograflar/{os.path.basename(p)}', draw(img, d, a.kind))
        rows += [(os.path.basename(p), -1, *map(lambda v: round(v, 1), b[:4]), round(b[4], 3)) for b in d]
        if not d:
            rows.append((os.path.basename(p), -1, '', '', '', '', ''))
    img_fps = len(times) / sum(times)
    n_img_det = len({r[0] for r in rows if r[2] != ''})

    vid_stats = []
    for v in sorted(p for p in glob.glob(f'{a.src}/*') if p.lower().endswith(('.mp4', '.mkv', '.mov', '.avi'))):
        cap = cv2.VideoCapture(v)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        tmp = f'{a.out}/_tmp.mp4'
        wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps_in, (w, h))
        i, vt, hit = 0, [], 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            t0 = time.perf_counter(); d = run(fr); vt.append(time.perf_counter() - t0)
            hit += bool(d)
            wr.write(draw(fr, d, a.kind, fps=1 / np.mean(vt[-30:])))
            rows += [(os.path.basename(v), i, *map(lambda x: round(x, 1), b[:4]), round(b[4], 3)) for b in d]
            i += 1
        cap.release(); wr.release()
        outv = f'{a.out}/{os.path.splitext(os.path.basename(v))[0]}_{a.kind}.mp4'
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-preset', 'fast',
                        '-crf', '22', '-pix_fmt', 'yuv420p', outv], check=True)
        os.remove(tmp)
        vid_stats.append((os.path.basename(v), i, hit, i / sum(vt)))

    with open(f'{a.out}/detections.csv', 'w', newline='') as f:
        wr = csv.writer(f); wr.writerow(['dosya', 'kare', 'x1', 'y1', 'x2', 'y2', 'skor']); wr.writerows(rows)
    with open(f'{a.out}/ozet.txt', 'w') as f:
        f.write(f'model: {NAME[a.kind]}  conf>={a.conf}\n')
        f.write(f'fotoğraf: {len(imgs)}, tespit olan: {n_img_det}, ortalama model FPS: {img_fps:.1f}\n')
        for n, nf, hit, fps in vid_stats:
            f.write(f'video {n}: {nf} kare, tespitli kare: {hit} (%{100 * hit / max(nf, 1):.1f}), model FPS: {fps:.1f}\n')
    print(open(f'{a.out}/ozet.txt').read())


if __name__ == '__main__':
    main()
