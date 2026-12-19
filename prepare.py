from collections import deque
from pathlib import Path
import xml.etree.ElementTree as ET
import cv2
import numpy as np

labels = ('Standing', 'Walking')
lag = 5

def crops(frame, earlier, box):
    x,y,w,h = box
    def crop(im):
        return cv2.resize(cv2.getRectSubPix(im,(max(w,h//2),h),(x,y)),(40,80))
    current = crop(frame)
    motion = cv2.absdiff(current,crop(earlier))
    return current, cv2.cvtColor(motion,cv2.COLOR_BGR2GRAY)

def stream(i):
    path = f'data/OneShopOneWait{i}front'
    cap = cv2.VideoCapture(path+'.mpg')
    history = deque(maxlen=lag+1)
    for n, elem in enumerate(ET.parse(path+'.xml').iter('frame')):
        ok, frame = cap.read()
        if not ok:
            break
        history.append(frame)
        people = {}
        for obj in elem.findall('objectlist/object'):
            box = tuple(int(obj.find('box').get(k)) for k in ('xc','yc','w','h'))
            movement = obj.findtext('.//movement')
            if box[3]>55 and box[3]>box[2] and n>=lag:
                people[obj.get('id')] = (box, movement)
        yield n,frame,history[0],people
    cap.release()
    print(path,n,frame.shape if ok else 'end')

def prepare(i, split, count):
    samples = [[],[]]
    for n,frame,old,people in stream(i):
        for pid,(box,m) in people.items():
            if m in ('inactive','walking'):
                samples[int(m=='walking')].append((n,pid,*crops(frame,old,box)))
    preview = []
    for label,items in zip(labels,samples):
        print(label,len(items))
        assert len(items)>=count
        folder = Path('data',split,label)
        folder.mkdir(exist_ok=True,parents=True)
        preview.append(np.hstack([items[j][2] for j in np.linspace(0,len(items)-1,10,dtype=int)]))
        for j in np.linspace(0,len(items)-1,count,dtype=int):
            n,pid,image,motion = items[j]
            assert cv2.imwrite(str(folder/f'{i}_{n}_{pid}.png'),np.dstack((image,motion)))
    cv2.imwrite(f'data/{split}.jpg',np.vstack(preview))

if __name__=='__main__':
    prepare(1,'train',80)
    prepare(2,'val',20)
