from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

clips = {'OneShopOneWait1front':'fosow1gt','OneShopOneWait2front':'fosow2gt'}


def fetch(pair):
    clip, ext = pair
    out = Path('data', clip+'.'+ext)
    name = clip if ext=='mpg' else clips[clip]
    url = f'https://homepages.inf.ed.ac.uk/rbf/CAVIARDATA2/{clip}/{name}.{ext}'
    subprocess.run(['curl','-fsSL','--retry','3',url,'-o',str(out)],check=True)

if __name__=='__main__':
    Path('data').mkdir(exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, [(c,e) for c in clips for e in ('xml','mpg')]))

