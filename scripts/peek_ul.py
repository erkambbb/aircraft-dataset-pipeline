# ul ndjson'dan prefix başına örnek indirir ve kutulu kontakt sayfası yapar
import json,re,random,sys,os,collections,urllib.request,io
from PIL import Image,ImageDraw
src,out,per=sys.argv[1],sys.argv[2],int(sys.argv[3])
L=[json.loads(l) for l in open(src)]; imgs=[x for x in L if x['type']=='image']
g=collections.defaultdict(list)
for x in imgs: g[re.sub(r'_?f?\d+(_jpg|_png|\.).*','',x['file'])].append(x)
random.seed(0); os.makedirs(out,exist_ok=True)
for p,xs in sorted(g.items(),key=lambda t:-len(t[1])):
    smp=random.sample(xs,min(per,len(xs))); tiles=[]
    for x in smp:
        im=Image.open(io.BytesIO(urllib.request.urlopen(x['url'],timeout=60).read())).convert('RGB')
        W,H=im.size; d=ImageDraw.Draw(im)
        for b in (x.get('annotations') or {}).get('boxes',[])+(x.get('annotations') or {}).get('pose',[]):
            c,cx,cy,w,h=b[:5]; d.rectangle([(cx-w/2)*W,(cy-h/2)*H,(cx+w/2)*W,(cy+h/2)*H],outline=(255,0,0),width=4)
        im.thumbnail((480,300)); tiles.append(im)
    sheet=Image.new('RGB',(480*len(tiles),300)); [sheet.paste(t,(i*480,0)) for i,t in enumerate(tiles)]
    sheet.save(f'{out}/{len(xs):05d}_{p[:40]}.jpg',quality=80)
print(len(g),'groups')
