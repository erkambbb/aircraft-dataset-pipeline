"""Kaggle eğitim notebook'larını üretir (notebooks/*.ipynb)."""
import os
import json, os
OUTD = os.path.join(os.environ.get('ARIKOVANI_ROOT', '.'), 'dataset_v4_build/notebooks')

FIND = '''import glob, os
# Dataset'i /kaggle/input altında bul (Kaggle mount yolu sürüme göre değişebiliyor)
cands = [os.path.dirname(p) for p in glob.glob('/kaggle/input/**/data_hard.yaml', recursive=True)]
assert cands, 'aircraft_1cls_v5 dataset bulunamadı — notebook\\'a Add Input ile ekleyin'
DS = cands[0]
print('DATASET:', DS)
for sp in ('train', 'valid', 'test', 'hard_test'):
    print(sp, len(os.listdir(f'{DS}/{sp}/images')))'''


def nb(cells, accel='nvidiaTeslaT4'):
    return {
        'cells': [{'cell_type': t, 'metadata': {}, 'source': s, **({'outputs': [], 'execution_count': None} if t == 'code' else {})}
                  for t, s in cells],
        'metadata': {'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                     'language_info': {'name': 'python'},
                     'kaggle': {'accelerator': accel, 'isInternetEnabled': True, 'isGpuEnabled': True}},
        'nbformat': 4, 'nbformat_minor': 5}


yolo = nb([
    ('markdown', '# YOLO26n — aircraft_1cls_v5 (100 epoch, imgsz 640)\n'
                 'Ayarlar: Accelerator **GPU T4 x2**, Internet **On**, Input: `aircraft-1cls-v5` dataseti.\n'
                 'RF-DETR Femto notebook\'u ile paralel koşturulur; ikisi de aynı valid/test/hard_test üzerinde ölçülür.'),
    ('code', '!pip -q install -U ultralytics'),
    ('code', FIND),
    ('code', '''import torch, yaml
W = '/kaggle/working'
cfg = dict(path=DS, train='train/images', val='valid/images', test='test/images', names={0: 'aircraft'})
yaml.safe_dump(cfg, open(f'{W}/data.yaml', 'w'))
yaml.safe_dump({**cfg, 'test': 'hard_test/images'}, open(f'{W}/data_hard.yaml', 'w'))
n_gpu = torch.cuda.device_count()
DEVICE = list(range(n_gpu)) if n_gpu > 1 else 0
print('GPU:', n_gpu, DEVICE)'''),
    ('code', '''from ultralytics import YOLO
model = YOLO('yolo26n.pt')
model.train(
    data=f'{W}/data.yaml', epochs=100, imgsz=640, batch=64 if n_gpu > 1 else 32,
    device=DEVICE, workers=4, cache=False,           # input salt-okunur; RAM cache DDP'de 2x bellek ister
    patience=100,                                    # 100 epoch tam koşsun
    cos_lr=True, close_mosaic=10,
    mosaic=1.0, mixup=0.05, scale=0.6, degrees=20.0, # v5: küçük hedef için daha geniş ölçek, gerçek yatış açısına yakın döndürme
    hsv_h=0.015, hsv_s=0.6, hsv_v=0.4, fliplr=0.5,
    project=f'{W}/runs', name='yolo26n_v5', exist_ok=True, plots=True, seed=0,
)'''),
    ('code', '''best = f'{W}/runs/yolo26n_v5/weights/best.pt'
m = YOLO(best)
res = {}
for name, data in (('test', f'{W}/data.yaml'), ('hard_test', f'{W}/data_hard.yaml')):
    r = m.val(data=data, split='test', imgsz=640, batch=32, device=0, project=f'{W}/runs', name=f'eval_{name}', exist_ok=True)
    res[name] = dict(P=r.box.mp, R=r.box.mr, mAP50=r.box.map50, mAP50_95=r.box.map)
import pandas as pd; print(pd.DataFrame(res).T.round(4))'''),
])

rfdetr = nb([
    ('markdown', '# RF-DETR Femto — aircraft_1cls_v5 (100 epoch, res 384)\n'
                 'Ayarlar: Accelerator **GPU T4 x2** (tek GPU kullanılır) veya **P100**, Internet **On**, Input: `aircraft-1cls-v5`.\n'
                 'Femto `rfdetr[plus]` paketinde (PML-1.0 lisans). Dataset COCO formatında okunur (`<split>/_annotations.coco.json`).'),
    ('code', '!pip -q install -U "rfdetr[plus,train,loggers]"'),
    ('code', FIND),
    ('code', '''import os, shutil
W = '/kaggle/working'
OUT = f'{W}/rfdetr_femto_v5'
# input salt-okunur; RF-DETR'ın dataset klasörüne yazma ihtimaline karşı kopya (~1.6 GB).
# /kaggle/working çıktıya kaydedildiği için kopya /tmp'ye
if not os.path.exists('/tmp/ds'):
    shutil.copytree(DS, '/tmp/ds')
DS = '/tmp/ds'
# hard_test'i 'test' olarak gösteren görünüm (salt-okunur input -> symlink)
HV = f'{W}/hard_view'
os.makedirs(HV, exist_ok=True)
for a, b in (('train', 'train'), ('valid', 'valid'), ('test', 'hard_test')):
    if not os.path.exists(f'{HV}/{a}'):
        os.symlink(f'{DS}/{b}', f'{HV}/{a}')'''),
    ('code', '''from rfdetr import RFDETRFemto
model = RFDETRFemto()   # varsayılan çözünürlük 384
model.train(
    dataset_dir=DS, output_dir=OUT,
    epochs=100, batch_size=16, grad_accum_steps=1,   # T4 16GB'a sığmazsa batch_size=8, grad_accum_steps=2
    lr=1e-4, early_stopping=False, checkpoint_interval=10,
    num_workers=4, seed=0, tensorboard=True,
)'''),
    ('code', '''import glob
ck = [p for p in (f'{OUT}/checkpoint_best_total.pth', f'{OUT}/checkpoint_best_ema.pth', f'{OUT}/checkpoint_best_regular.pth') if os.path.exists(p)][0]
print('checkpoint:', ck)
best = RFDETRFemto(pretrain_weights=ck)
res = {}
res['test'] = best.evaluate(split='test', dataset_dir=DS, batch_size=16, output_dir=f'{W}/eval_test')
res['hard_test'] = best.evaluate(split='test', dataset_dir=HV, batch_size=16, output_dir=f'{W}/eval_hard')
import pandas as pd; print(pd.DataFrame(res).T)'''),
])

json.dump(yolo, open(f'{OUTD}/train_yolo26n_v5.ipynb', 'w'), indent=1, ensure_ascii=False)
json.dump(rfdetr, open(f'{OUTD}/train_rfdetr_femto_v5.ipynb', 'w'), indent=1, ensure_ascii=False)
print(os.listdir(OUTD))
