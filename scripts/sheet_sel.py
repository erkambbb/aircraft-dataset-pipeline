# selection.jsonl'dan rol başına örnek kontakt sayfası (kutulu)
import json,sys,os,random,collections
sys.path.insert(0,os.path.dirname(__file__)); from common import *
from PIL import Image,ImageDraw
random.seed(int(sys.argv[2]) if len(sys.argv)>2 else 0)
S=[json.loads(l) for l in open(f'{WORK}/selection.jsonl')]
roles=sys.argv[1].split(','); per=6; rows=[]
for role in roles:
    rs=[r for r in S if f"{r['split']}/{r['role']}"==role or r['role']==role]
    tiles=[]
    for r in random.sample(rs,min(per,len(rs))):
        p=r.get('img') or r.get('thumb')
        im=Image.open(p).convert('RGB')
        if r.get('img') is None: im=im.resize((300,int(300*r['h']/r['w'])))
        W,H=im.size; d=ImageDraw.Draw(im)
        for b in r['boxes']:
            cx,cy,w,h=b; d.rectangle([(cx-w/2)*W,(cy-h/2)*H,(cx+w/2)*W,(cy+h/2)*H],outline=(255,0,0),width=max(2,W//250))
        im.thumbnail((300,200)); t=Image.new('RGB',(300,200)); t.paste(im,(0,0)); tiles.append(t)
    row=Image.new('RGB',(300*per,200)); [row.paste(t,(i*300,0)) for i,t in enumerate(tiles)]; rows.append(row)
s=Image.new('RGB',(300*per,200*len(rows)))
for i,r in enumerate(rows): s.paste(r,(0,i*200))
os.makedirs(f'{WORK}/contact',exist_ok=True); o=f"{WORK}/contact/{sys.argv[3] if len(sys.argv)>3 else 'sheet'}.jpg"; s.save(o,quality=80); print(o)
