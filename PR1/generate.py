import cv2,numpy as np
out=cv2.VideoWriter('source.mp4',cv2.VideoWriter_fourcc(*'mp4v'),25,(640,360))
for t in range(150):
    frame=np.full((360,640,3),235,np.uint8)
    cv2.circle(frame,(40+int(t*3.7),180+int(70*np.sin(t/18))),20,(0,0,255),-1)
    out.write(frame)
out.release()
