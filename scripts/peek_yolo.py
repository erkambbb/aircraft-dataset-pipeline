# YOLO klasörü (split/images, split/labels) için grup bazlı kutulu kontakt sayfası
import os,re,sys,random,collections,glob
from PIL import Image,ImageDraw
root,out,per,rx=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]
g=collections.defaultdict(list)
for p in glob.glob(f'{root}/*/images/*'):
    g[re.sub(rx,'',os.path.basename(p))].append(p)
random.seed(1); os.makedirs(out,exist_ok=True); rows=[]
for k,xs in sorted(g.items(),key=lambda t:-len(t[1]))[:int(sys.argv[5]) if len(sys.argv)>5 else 40]:
    tiles=[]
    for p in random.sample(xs,min(per,len(xs))):
        im=Image.open(p).convert('RGB'); W,H=im.size; d=ImageDraw.Draw(im)
        lp=p.replace('/images/','/labels/').rsplit('.',1)[0]+'.txt'
        for l in (open(lp).read().split('\n') if os.path.exists(lp) else []):
            v=l.split()
            if len(v)>=5:
                c,cx,cy,w,h=map(float,v[:5]); d.rectangle([(cx-w/2)*W,(cy-h/2)*H,(cx+w/2)*W,(cy+h/2)*H],outline=(255,0,0),width=max(2,W//300))
                d.text(((cx-w/2)*W,(cy-h/2)*H-12),str(int(c)),fill=(255,255,0))
        im.thumbnail((400,250)); tiles.append(im)
    row=Image.new('RGB',(400*per,250)); [row.paste(t,(i*400,0)) for i,t in enumerate(tiles)]; rows.append((k,len(xs),row))
for i in range(0,len(rows),8):
    ch=rows[i:i+8]; s=Image.new('RGB',(400*per,250*len(ch)))
    for j,(k,n,r) in enumerate(ch): s.paste(r,(0,j*250))
    s.save(f'{out}/sheet_{i//8}.jpg',quality=75); print(i//8,[(k[:30],n) for k,n,_ in ch])
