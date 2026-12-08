# Roboflow detail.json'daki her görselin thumb'ını indirir (dedup / önizleme için)
import json,sys,os,urllib.request,concurrent.futures as cf
det,out=sys.argv[1],sys.argv[2]; os.makedirs(out,exist_ok=True)
D=json.load(open(det))
def get(x):
    p=f"{out}/{x['id']}.jpg"
    if os.path.exists(p): return 1
    for t in range(3):
        try: open(p,'wb').write(urllib.request.urlopen(x['urls']['thumb'],timeout=60).read()); return 1
        except Exception: pass
    return 0
with cf.ThreadPoolExecutor(16) as ex: n=sum(ex.map(get,D))
print(det,n,'/',len(D))
