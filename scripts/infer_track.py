"""Videoyu dedektör + ByteTrack + kısa süreli tahminle (coast) işler.

Kullanım: python infer_track.py <yolo|rfdetr> <video> <çıkış.mp4> [--conf 0.2] [--min-hits 3] [--coast 8]
- Düşük eşikle tespit, ByteTrack ile kimlik ver.
- Kutu ancak iz en az --min-hits kare üst üste görülünce çizilir (anlık yanlış alarmı keser).
- Onaylı iz kaybolursa son hızıyla --coast kare boyunca tahmini kutu çizilir (kısa kopmayı kapatır).
"""
import os, sys, time, argparse, subprocess
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from infer_test import load, NAME, COLOR


class Tracker:
    """ByteTrack mantığı, merkez mesafesiyle eşleştirme (küçük/hızlı hedef için IoU'dan sağlam).
    Yüksek skorlu tespitler önce eşleşir ve yeni iz açabilir; düşük skorlular sadece var olan ize bağlanır."""

    def __init__(self, w, min_hits, hi=0.4, buffer=60, peak=0.5):
        self.w, self.min_hits, self.hi, self.buffer, self.peak = w, min_hits, hi, buffer, peak
        self.tracks, self.next_id = [], 1

    def _match(self, dets, tracks):
        pairs = []
        for ti, tr in enumerate(tracks):
            pb = tr['box'] + tr['vel'] * tr['miss']
            pc = (pb[:2] + pb[2:]) / 2
            diag = np.hypot(*(pb[2:] - pb[:2]))
            gate = max(2.5 * diag, 0.05 * self.w) * (1 + 0.3 * tr['miss'])
            for di, b in enumerate(dets):
                dist = np.hypot(*((b[:2] + b[2:]) / 2 - pc))
                if dist < gate:
                    pairs.append((dist / gate, ti, di))
        used_t, used_d, out = set(), set(), []
        for _, ti, di in sorted(pairs):
            if ti not in used_t and di not in used_d:
                used_t.add(ti); used_d.add(di); out.append((ti, di))
        return out, used_d

    def update(self, d):
        boxes = [np.array(b[:4], float) for b in d]
        scores = [b[4] for b in d]
        hi_idx = [k for k, s in enumerate(scores) if s >= self.hi]
        lo_idx = [k for k, s in enumerate(scores) if s < self.hi]
        for tr in self.tracks:
            tr['seen'] = False
        m, used = self._match([boxes[k] for k in hi_idx], self.tracks)
        rest = [tr for tr in self.tracks if not any(tr is self.tracks[ti] for ti, _ in m)]
        for ti, di in m:
            self._hit(self.tracks[ti], boxes[hi_idx[di]], scores[hi_idx[di]])
        m2, _ = self._match([boxes[k] for k in lo_idx], rest)
        for ti, di in m2:
            self._hit(rest[ti], boxes[lo_idx[di]], scores[lo_idx[di]])
        for k, di in enumerate(hi_idx):
            if k not in used:
                self.tracks.append(dict(id=None, box=boxes[di], vel=np.zeros(4), hits=1, miss=0, s=scores[di], best=scores[di], seen=True))
        for tr in self.tracks:
            if not tr['seen']:
                tr['miss'] += 1
                if tr['id'] is None:
                    tr['hits'] = 0  # onaylanmamış iz ardışık görülmeli
        self.tracks = [tr for tr in self.tracks if tr['miss'] <= self.buffer and (tr['id'] or tr['hits'])]
        out = []
        for tr in self.tracks:
            if tr['seen'] and tr['id'] is None and tr['hits'] >= self.min_hits and tr['best'] >= self.peak:
                tr['id'] = self.next_id; self.next_id += 1
            if tr['seen'] and tr['id']:
                out.append((tr['box'], tr['s'], tr['id'], tr['hits']))
        return out

    def _hit(self, tr, box, s):
        if tr['id'] is None and s < self.hi:
            return  # onaysız iz düşük skorla büyümez
        tr['vel'] = 0.6 * tr['vel'] + 0.4 * (box - tr['box']) / (tr['miss'] + 1)
        tr.update(box=box, s=s, hits=tr['hits'] + 1, miss=0, seen=True, best=max(tr['best'], s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('kind', choices=['yolo', 'rfdetr'])
    ap.add_argument('video')
    ap.add_argument('out')
    ap.add_argument('--conf', type=float, default=0.2)
    ap.add_argument('--min-hits', type=int, default=3)
    ap.add_argument('--coast', type=int, default=6)
    ap.add_argument('--hi', type=float, default=0.4)
    ap.add_argument('--peak', type=float, default=0.5)
    ap.add_argument('--csv', help='kare başına iz kaydı: kare,sn,id,x1,y1,x2,y2,skor,tahmin')
    a = ap.parse_args()
    log = open(a.csv, 'w') if a.csv else None
    if log:
        log.write('kare,sn,id,x1,y1,x2,y2,skor,tahmin\n')

    run = load(a.kind, a.conf)
    cap = cv2.VideoCapture(a.video)
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tracker = Tracker(w, a.min_hits, hi=a.hi, buffer=int(fps_in), peak=a.peak)
    tmp = a.out + '.tmp.mp4'
    wr = cv2.VideoWriter(tmp, cv2.VideoWriter_fourcc(*'mp4v'), fps_in, (w, h))
    mem = {}  # tid -> (box np[4], vel np[4], last_frame)
    shown, times, i = [], [], 0
    c = COLOR[a.kind]
    t = max(2, w // 640)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        d = run(fr)
        times.append(time.perf_counter() - t0)
        live = set()
        for box, s, tid, hits in tracker.update(d):
            live.add(tid)
            prev = mem.get(tid)
            vel = (box - prev[0]) / max(1, i - prev[2]) if prev else np.zeros(4)
            mem[tid] = (box, vel, i, hits)
            p1, p2 = tuple(map(int, box[:2])), tuple(map(int, box[2:]))
            cv2.rectangle(fr, p1, p2, c, t)
            cv2.putText(fr, f'#{tid} {s:.2f}', (p1[0], max(15, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * t, c, t)
            if log:
                log.write(f'{i},{i / fps_in:.3f},{tid},{p1[0]},{p1[1]},{p2[0]},{p2[1]},{s:.3f},0\n')
        coasted = 0
        for tid, (box, vel, last, hits) in list(mem.items()):
            age = i - last
            if tid in live:
                continue
            if age > a.coast or hits < 8:
                del mem[tid]
                continue
            pb = box + vel * min(age, 3)  # kaymayı sınırla
            p1, p2 = tuple(map(int, pb[:2])), tuple(map(int, pb[2:]))
            cv2.rectangle(fr, p1, p2, c, max(1, t // 2))  # ince kutu = tahmini
            cv2.putText(fr, f'#{tid} tahmin', (p1[0], max(15, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * t, c, 1)
            if log:
                log.write(f'{i},{i / fps_in:.3f},{tid},{p1[0]},{p1[1]},{p2[0]},{p2[1]},0,1\n')
            coasted += 1
        shown.append(bool(live) or coasted > 0)
        head = f'{NAME[a.kind]} + takip  {1 / np.mean(times[-30:]):.0f} FPS'
        cv2.putText(fr, head, (12, 14 + 18 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * t, (0, 0, 0), 3 * t)
        cv2.putText(fr, head, (12, 14 + 18 * t), cv2.FONT_HERSHEY_SIMPLEX, 0.7 * t, (255, 255, 255), t)
        wr.write(fr)
        i += 1
    cap.release(); wr.release()
    if log:
        log.close()
    subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', tmp, '-c:v', 'libx264', '-preset', 'fast',
                    '-crf', '22', '-pix_fmt', 'yuv420p', a.out], check=True)
    os.remove(tmp)

    s = shown
    gaps = iso = 0
    k = 0
    while k < len(s):
        if not s[k]:
            j = k
            while j < len(s) and not s[j]:
                j += 1
            if k > 0 and j < len(s) and j - k <= 5:
                gaps += 1
            k = j
        else:
            k += 1
    iso = sum(1 for k in range(2, len(s) - 2) if s[k] and not any(s[k - 2:k]) and not any(s[k + 1:k + 3]))
    msg = (f'{NAME[a.kind]} + takip (conf {a.conf}, min_hits {a.min_hits}, coast {a.coast}): '
           f'{len(s)} kare, kutulu kare {sum(s)} (%{100 * sum(s) / len(s):.1f}), '
           f'kısa kopma {gaps}, tek-kare {iso}, model FPS {len(times) / sum(times):.1f}')
    print(msg)
    with open(os.path.join(os.path.dirname(a.out), 'ozet_takip.txt'), 'w') as f:
        f.write(msg + '\n')


if __name__ == '__main__':
    main()
