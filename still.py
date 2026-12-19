"""Single-frame inference. Never read PNG alpha (motion) or filenames as features."""
import argparse
from train import torch, model, tensor, labels, cv2, np

def edges(bgr):
    if bgr is None:
        raise ValueError('Cannot decode person crop')
    gray = cv2.cvtColor(cv2.resize(bgr,(40,80)),cv2.COLOR_BGR2GRAY)
    # Emphasize leg contours and suppress brightness differences.
    gray = cv2.GaussianBlur(gray,(3,3),0)
    dx,dy = [cv2.Sobel(gray,cv2.CV_32F,i,1-i) for i in (0,1)]
    return cv2.resize(np.minimum(np.abs(dx),120)[24:,4:36],(24,32))

def predict(path):
    net = model()
    net.load_state_dict(torch.load('still.pt',weights_only=True))
    net.eval()
    with torch.no_grad():
        scores = net(tensor([edges(cv2.imread(str(path),cv2.IMREAD_COLOR))])).softmax(1)[0]
    return labels[int(scores.argmax())],float(scores.max())

if __name__=='__main__':
    parser = argparse.ArgumentParser(description='Use a tightly cropped full-body photo')
    parser.add_argument('photo')
    print(*predict(parser.parse_args().photo))

