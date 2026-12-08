"""SigLIP2 görüntü gömmeleri + zero-shot olasılıkları (DatasetOptimizer phase2 yöntemi).

Kullanım: python siglip_embed.py <liste.txt (satır başı görsel yolu)> <çıkış_öneki>
Çıktı: <önek>.npy (N×D, L2 normalize, float16), <önek>_zs.csv (yol + her prompt için sigmoid olasılık)
"""
import sys, csv
import numpy as np
import torch
from PIL import Image, ImageOps
from transformers import AutoModel, AutoProcessor

MID = "google/siglip2-so400m-patch14-384"
PROMPTS = {
    'airplane': "a photo of a fixed-wing airplane or fixed-wing UAV",
    'airplane_far': "a tiny distant airplane in the sky",
    'drone': "a quadcopter drone or helicopter",
    'runway': "an airport runway or airstrip with painted markings",
    'helipad': "a helipad with an H or X marking",
    'sign': "a road sign, icon, logo or symbol",
    'kite_bird': "a kite or a bird flying in the sky",
    'turbine': "a wind turbine or electricity pylon",
    'buildings_oblique': "houses, cars and roads seen from above at an angle",
    'cross_shape': "a symmetric cross or X shaped object",
}


def load(p):
    try:
        return ImageOps.exif_transpose(Image.open(p)).convert('RGB')
    except Exception:
        return Image.new('RGB', (384, 384))


@torch.no_grad()
def main(lst, out, bs=16):
    paths = [l.strip() for l in open(lst) if l.strip()]
    m = AutoModel.from_pretrained(MID, torch_dtype=torch.float16).cuda().eval()
    proc = AutoProcessor.from_pretrained(MID)
    t = proc(text=list(PROMPTS.values()), padding='max_length', max_length=64, return_tensors='pt').to('cuda')
    tf = m.get_text_features(**t)
    tf = getattr(tf, 'pooler_output', tf)
    tf = tf / tf.norm(dim=-1, keepdim=True)
    scale, bias = m.logit_scale.exp(), m.logit_bias
    embs, zs = [], []
    for i in range(0, len(paths), bs):
        ims = [load(p) for p in paths[i:i + bs]]
        x = proc(images=ims, return_tensors='pt').to('cuda')
        x = {k: (v.half() if v.dtype == torch.float32 else v) for k, v in x.items()}
        f = m.get_image_features(**x)
        f = getattr(f, 'pooler_output', f)
        f = f / f.norm(dim=-1, keepdim=True)
        embs.append(f.float().cpu().numpy().astype(np.float16))
        zs.append(torch.sigmoid(f @ tf.T * scale + bias).float().cpu().numpy())
        if i % (bs * 50) == 0:
            print(f'{i}/{len(paths)}', flush=True)
    np.save(out + '.npy', np.concatenate(embs))
    Z = np.concatenate(zs)
    with open(out + '_zs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['path'] + list(PROMPTS))
        for p, r in zip(paths, Z):
            w.writerow([p] + [f'{v:.4f}' for v in r])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
