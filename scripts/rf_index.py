# Roboflow projesindeki tüm görselleri (id,name,owner,w,h,split,annotations) indeksler
import json,sys,os,urllib.request
ws_proj,out=sys.argv[1],sys.argv[2]
key=open(os.path.expanduser('~/.config/roboflow_key')).read().strip()
res=[];off=0
while True:
    body=json.dumps({"offset":off,"limit":250,"fields":["id","name","owner","width","height","split","annotations"]}).encode()
    r=urllib.request.Request(f"https://api.roboflow.com/{ws_proj}/search?api_key={key}",data=body,headers={'Content-Type':'application/json'})
    d=json.load(urllib.request.urlopen(r,timeout=120)); res+=d['results']; off+=250
    if off>=d['total'] or not d['results']: break
json.dump(res,open(out,'w')); print(ws_proj,len(res))
