import cv2
import mediapipe as mp
import time

mpDraw = mp.solutions.drawing_utils                           #to get mpDraw

#create our object to detect our pose
mpPose = mp.solutions.pose
pose = mpPose.Pose()


cap = cv2.VideoCapture('PoseVideos/8.mp4')  #input video
pTime = 0
while True:
        success, img = cap.read()                             #this img is in BGR
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)         #usual lib uses RGB (need to convert)
        results = pose.process(imgRGB)                        #send results to model
        #print(results.pose_landmarks)                         gives info on result
        if results.pose_landmarks:
                mpDraw.draw_landmarks(img, results.pose_landmarks, mpPose.POSE_CONNECTIONS)      #draws the points and connections
                for id, lm in enumerate(results.pose_landmarks.landmark):                        #enumerate to get the loop count
                    h, w, c = img.shape
                    print(id, lm)
                    cx, cy = int(lm.x*w), int(lm.y*h)                                            #convert ratio into position of pixels
                    cv2.circle(img, (cx,cy), 5, (255,0,0), cv2.FILLED)                           #overlays circles on all our lm to check if working properly

        cTime = time.time()
        fps = 1/(cTime-pTime)
        pTime = cTime

        cv2.putText(img, str(int(fps)), (70,50), cv2.FONT_HERSHEY_PLAIN, 3, (255,0,0), 3)
        cv2.namedWindow("Image", cv2.WINDOW_NORMAL)  # Create window with freedom of dimensions
        img = cv2.resize(img, (960, 540))  # Resize image
        cv2.imshow("Image", img)  # Show image
        cv2.waitKey(1)