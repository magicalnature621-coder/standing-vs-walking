import unittest
import csv
from pathlib import Path
from train import load, model, torch, cv2, np
from prepare import crops

class ActivityTests(unittest.TestCase):
    def test_split(self):
        for i,split,n in [(1,'train',80),(2,'val',20)]:
            x,y = load(split)
            self.assertEqual(tuple(x.shape),(2*n,1,80,40))
            self.assertEqual(y.bincount().tolist(),[n,n])
            self.assertTrue(all(p.name.startswith(f'{i}_') for p in Path('data',split).glob('*/*.png')))

    def test_motion(self):
        a = np.zeros((100,100,3),np.uint8)
        box = (50,50,40,80)
        self.assertEqual(crops(a,a,box)[1].max(),0)
        self.assertEqual(crops(a,a+100,box)[1].min(),100)

    def test_checkpoint(self):
        with open('history.csv') as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),30)
        net = model()
        net.load_state_dict(torch.load('activity.pt',weights_only=True))
        x,y = load('val')
        with torch.no_grad():
            logits = net(x)
            self.assertAlmostEqual(torch.nn.functional.cross_entropy(logits,y).item(),
                                   min(float(r['val_loss']) for r in rows),places=4)
            print('Confusion matrix',torch.bincount(2*y+logits.argmax(1),minlength=4).reshape(2,2))

    def test_demo(self):
        self.check_video('demo.mp4')

    def test_photo_video(self):
        self.check_video('photo_demo.mp4')

    def check_video(self,path):
        cap = cv2.VideoCapture(path)
        count = 0
        while True:
            ok,frame = cap.read()
            if not ok:
                break
            self.assertEqual(frame.shape,(576,768,3))
            count+=1
        cap.release()
        self.assertEqual(count,1462)

