# Etiketli her Roboflow görseli için detay (orijinal koordinatlı kutular + orijinal URL) çeker
import json,sys,os,urllib.request,concurrent.futures as cf
ws_proj,idxf,out=sys.argv[1],sys.argv[2],sys.argv[3]
key=open(os.path.expanduser('~/.config/roboflow_key')).read().strip()
idx=[x for x in json.load(open(idxf)) if x.get('annotations') and x['split']!='none']
done={}
if os.path.exists(out): done={d['id']:d for d in json.load(open(out))}
def get(x):
    for t in range(4):
        try:
            d=json.load(urllib.request.urlopen(f"https://api.roboflow.com/{ws_proj}/images/{x['id']}?api_key={key}",timeout=60))['image']
            d.pop('embedding',None); d['owner']=x['owner']; d['proj_split']=x['split']; return d
        except Exception as e: err=e
    print('fail',x['id'],err); return None
todo=[x for x in idx if x['id'] not in done]
with cf.ThreadPoolExecutor(12) as ex:
    for d in ex.map(get,todo):
        if d: done[d['id']]=d
json.dump(list(done.values()),open(out,'w')); print(ws_proj,len(idx),'->',len(done))
