import io,zipfile,requests,os,random,collections,time
from pathlib import Path
URL='https://www.kaggle.com/api/v1/datasets/download/alexattia/the-simpsons-characters-dataset'
s=requests.Session()
r=s.get(URL,headers={'Range':'bytes=-65536'},stream=True,timeout=90)
r.raise_for_status()
assert r.status_code==206
url=r.url
size=int(r.headers['Content-Range'].split('/')[-1]); r.close()
class Remote(io.RawIOBase):
    def __init__(self): self.pos=0
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        self.pos=offset if whence==0 else self.pos+offset if whence==1 else size+offset
        return self.pos
    def read(self,n=-1):
        if n<0: n=size-self.pos
        n=min(n,size-self.pos)
        if n<=0:return b''
        for attempt in range(5):
            try:
                q=s.get(url,headers={'Range':f'bytes={self.pos}-{self.pos+n-1}'},timeout=180)
                q.raise_for_status()
                if q.status_code!=206 or len(q.content)!=n: raise IOError('range mismatch')
                self.pos+=n
                return q.content
            except Exception:
                if attempt==4: raise
                time.sleep(2**attempt)
z=zipfile.ZipFile(Remote())
infos=[i for i in z.infolist() if i.filename.lower().endswith(('.jpg','.jpeg','.png'))]
print('images',len(infos),'examples',[(i.filename,i.header_offset,i.compress_size) for i in infos[:8]],flush=True)
groups=collections.defaultdict(list)
for i in infos: groups[Path(i.filename).parent.name].append(i)
print('groups',[(k,len(v)) for k,v in groups.items()],flush=True)
