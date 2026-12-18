from remote_sample import z,url,infos
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import collections,requests,struct,zlib,random,time,io
groups=collections.defaultdict(list)
for i in infos:
    parts=i.filename.split('/')
    if len(parts)==3 and parts[0]=='simpsons_dataset':
        groups[parts[1]].append(i)
assert len(groups)==42, len(groups)
def download(item):
    name,items=item
    items.sort(key=lambda i:i.header_offset)
    rng=random.Random(name)
    # Choose a contiguous block for efficient range downloads.
    count=min(160,len(items))
    start=rng.randrange(len(items)-count+1)
    block=items[start:start+count]
    lo=block[0].header_offset
    hi=block[-1].header_offset+30+len(block[-1].filename.encode())+len(block[-1].extra)+block[-1].compress_size+128
    for attempt in range(5):
        try:
            r=requests.get(url,headers={'Range':f'bytes={lo}-{hi}'},timeout=240)
            r.raise_for_status()
            if r.status_code!=206: raise IOError('range failed')
            data=r.content
            break
        except Exception:
            if attempt==4: raise
            time.sleep(2**attempt)
    rng.shuffle(block)
    nval=max(1,round(len(block)*.15))
    for j,i in enumerate(block):
        off=i.header_offset-lo
        fields=struct.unpack_from('<IHHHHHIIIHH',data,off)
        assert fields[0]==0x04034b50
        begin=off+30+fields[-2]+fields[-1]
        raw=data[begin:begin+i.compress_size]
        content=zlib.decompress(raw,-15) if i.compress_type==8 else raw
        assert zlib.crc32(content)&0xffffffff==i.CRC
        dest=Path('data')/('val' if j<nval else 'train')/name
        dest.mkdir(parents=True,exist_ok=True)
        (dest/Path(i.filename).name).write_bytes(content)
    print(name,len(block),flush=True)
with ThreadPoolExecutor(max_workers=8) as pool:
    list(pool.map(download,groups.items()))
