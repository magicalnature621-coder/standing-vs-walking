import unittest
import tempfile
from pathlib import Path
from still import predict, cv2, np
from evaluate import evaluate, metrics
from train import load
from prepare import labels

class PhotoTests(unittest.TestCase):
    def test_alpha_ignored(self):
        path = next(Path('data/val/Walking').glob('*.png'))
        img = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
        with tempfile.TemporaryDirectory() as folder:
            dest = Path(folder)/'person.png'
            cv2.imwrite(str(dest),img[:,:,:3])
            label,score = predict(dest)
            self.assertIn(label,labels)
            self.assertEqual((label,score),predict(path))
            img[:,:,3] = 255-img[:,:,3]
            cv2.imwrite(str(dest),img)
            self.assertEqual(predict(dest),(label,score))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            predict('data/index')

    def test_photo_split(self):
        for split,n in [('train',80),('val',20)]:
            x,y = load(split,True)
            self.assertEqual(tuple(x.shape),(2*n,1,32,24))
            self.assertEqual(y.bincount().tolist(),[n,n])

    def test_metrics(self):
        self.assertEqual(metrics([[20,0],[5,15]])['Standing'][:2],[.8,1])
        self.assertEqual(metrics([[20,0],[5,15]])['Walking'][:2],[1,.75])

    def test_photo_weights(self):
        self.assertEqual(list(map(sum,evaluate(True)['matrix'])),[20,20])
