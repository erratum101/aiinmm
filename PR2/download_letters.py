from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import subprocess,hashlib
p=Path('data/letters'); p.mkdir(parents=True,exist_ok=True)
names=['emnist-letters-'+split+'-'+kind for split in ['train','test'] for kind in ['images-idx3-ubyte.gz','labels-idx1-ubyte.gz']]
def get(n):
    url='https://raw.githubusercontent.com/akshaybahadur21/Alphabet-Recognition-EMNIST/master/gzip/'+n
    subprocess.run(['curl.exe','-f','-L','--retry','5','--retry-all-errors','-o',str(p/n),url],check=True)
    import gzip
    with gzip.open(p/n,'rb') as f:
        print(n,len(f.read()),flush=True)
with ThreadPoolExecutor(max_workers=4) as ex: list(ex.map(get,names))
