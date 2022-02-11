import cv2
import mediapipe as mp
import time

class poseDetector():

    def __init__(self, mode=False, mod_comp=1, smooth_lm=True, segment_enable=False, segment_smooth=True, detectCon=0.5, trackingCon=0.5):

        self.mode = mode    #whenever we're using a variable within our class (user has provided this info)
        self.mod_comp = mod_comp
        self.smooth_lm = smooth_lm
        self.segment_enable = segment_enable
        self.segment_smooth = segment_smooth
        self.detectCon = detectCon
        self.trackingCon = trackingCon

        self.mpDraw = mp.solutions.drawing_utils                           #to get mpDraw
        #create our object to detect our pose
        self.mpPose = mp.solutions.pose
        self.pose = self.mpPose.Pose(self.mode, self.mod_comp, self.smooth_lm, self.segment_enable, self.segment_smooth, self.detectCon, self.trackingCon)


    def findPose(self, img, draw = True):

        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)         #usual lib uses RGB (need to convert)
        self.results = self.pose.process(imgRGB)                        #send results to model
        if self.results.pose_landmarks:
            if draw:
                self.mpDraw.draw_landmarks(img, self.results.pose_landmarks, self.mpPose.POSE_CONNECTIONS)      #draws the points and connections

        return img

    def findPosition(self, img, draw=True):
        lmlist = []
        if self.results.pose_landmarks:
            for id, lm in enumerate(self.results.pose_landmarks.landmark):
                h, w, c = img.shape
                #print(id, lm)
                cx, cy = int(lm.x * w), int(lm.y * h)
                lmlist.append([id,cx,cy])
                if draw:
                    cv2.circle(img, (cx, cy), 5, (255, 0, 0), cv2.FILLED)

        return lmlist


def main():
    cap = cv2.VideoCapture('PoseVideos/6.mp4')
    pTime = 0
    detector = poseDetector()
    while True:
        success, img = cap.read()
        img = detector.findPose(img)
        lmlist = detector.findPosition(img, draw=False)
        if len(lmlist) != 0:
            print(lmlist[14])                                           #to track the elbow (id = 14)
            cv2.circle(img, (lmlist[14][1], lmlist[14][2]), 15, (0, 0, 255), cv2.FILLED)

        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, str(int(fps)), (70, 50), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)
        cv2.imshow("Image", img)
        cv2.waitKey(1)


if __name__ == "__main__":   #if running it by itself, it will run the main function (just calling other function, will not run this part)
    main()