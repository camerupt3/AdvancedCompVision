import cv2
import time
import PoseModule as pm

#to show how to use the PoseModule in other projects

cap = cv2.VideoCapture('PoseVideos/9.mp4')
pTime = 0
detector = pm.poseDetector()
while True:
    success, img = cap.read()
    img = detector.findPose(img)
    lmlist = detector.findPosition(img, draw=False)
    if len(lmlist) !=0:
        print(lmlist[14])                                           #to track the elbow (id = 14)
        cv2.circle(img, (lmlist[14][1], lmlist[14][2]), 15, (0, 0, 255), cv2.FILLED)

    cTime = time.time()
    fps = 1 / (cTime - pTime)
    pTime = cTime

    cv2.putText(img, str(int(fps)), (70, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)
    cv2.imshow("Image", img)
    cv2.waitKey(1)