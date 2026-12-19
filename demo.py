import argparse
from collections import deque
from prepare import stream, labels, crops, lag, cv2
from train import model, torch, tensor

def camera(source):
    cap = cv2.VideoCapture(int(source),cv2.CAP_DSHOW) if source.isdigit() and __import__('os').name=='nt' else cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise RuntimeError('Cannot open video source')
    frames = deque(maxlen=lag+1)
    while True:
        ok,frame = cap.read()
        if not ok:
            break
        frames.append(frame)
        h,w = frame.shape[:2]
        if len(frames)>lag:
            yield 0,frame,frames[0],{'center':((w//2,h//2,min(w,h//2),int(h*.9)),None)}
    cap.release()

@torch.inference_mode()
def run(source, still=False, limit=None):
    net = model()
    net.load_state_dict(torch.load('still.pt' if still else 'activity.pt',weights_only=True))
    net.eval()
    writer = None
    counts = [0,0]
    from still import edges
    processed = 0
    for _,frame,old,people in (camera(source) if source else stream(2)):
        out = cv2.resize(frame,None,fx=2,fy=2)
        for box,_ in people.values():
            image,motion = crops(frame,old,box)
            if still:
                motion = edges(image)
            k = net(tensor([motion])).argmax().item()
            counts[k]+=1
            color = [(50,220,255),(160,255,80)][k]
            x,y,w,h = box
            left,top = 2*x-w,2*y-h
            cv2.rectangle(out,(left,top),(2*x+w,2*y+h),color,2)
            pos = (max(0,min(left,out.shape[1]-110)),max(22,top-5))
            for ink,width in [((0,0,0),5),(color,2)]:
                cv2.putText(out,labels[k],pos,cv2.FONT_HERSHEY_SIMPLEX,.65,ink,width,cv2.LINE_AA)
        processed += 1
        if limit and processed>=limit:
            break
        if source and not limit:
            cv2.imshow('Activity | Q to quit',out)
            if cv2.waitKey(20)&255==ord('q'):
                break
        elif not source:
            if writer is None:
                writer = cv2.VideoWriter('photo_demo.mp4' if still else 'demo.mp4',cv2.VideoWriter_fourcc(*'mp4v'),25,out.shape[1::-1])
                assert writer.isOpened()
            writer.write(out)
    if writer:
        writer.release()
    print('Predictions',dict(zip(labels,counts)))

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--source',help='Camera index or path to single-person video')
    parser.add_argument('--still',action='store_true')
    args = parser.parse_args()
    run(args.source,args.still)

