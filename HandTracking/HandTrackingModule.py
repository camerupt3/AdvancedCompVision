import cv2
import mediapipe as mp
import time #to check framerate

class handDetector():
    def __init__(self, mode=False, maxHands = 2, modelComplex = 1, detectionCon=0.5, trackCon=0.5):
        self.mode = mode    #create an object that has its own variable (self.something...)
        self.maxHands = maxHands
        self.modelComplex = modelComplex
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands
        self.hands = self.mpHands.Hands(self.mode, self.maxHands, self.modelComplex, self.detectionCon, self.trackCon)
        self.mpDraw = mp.solutions.drawing_utils

    def findHands(self, img, draw=True):    #the original drawing
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)   #because the 'hands' class only takes in RGB valuse (not BGR)
        self.results = self.hands.process(imgRGB)
        #print(results.multi_hand_landmarks)   #detects position of our hands

        if self.results.multi_hand_landmarks:
            for handLms in self.results.multi_hand_landmarks:
                if draw:
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)   #draw points on img

        return img

    def findPosition(self, img, handNum=0, draw=True):  #custom drawing (on the original one)

        lmList = []   #will have all landmark position
        if self.results.multi_hand_landmarks:
            myHand = self.results.multi_hand_landmarks[handNum]

            for id, lm in enumerate(myHand.landmark):
                # print(id,lm)    #gives the id (which point on hand) and its landmark (position)
                h, w, c = img.shape
                cx, cy = int(lm.x * w), int(lm.y * h)
                #print(id, cx, cy)
                lmList.append([id,cx,cy])
                if draw:
                    cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)

        return lmList


def main(): #dummy code
    pTime = 0
    cTime = 0
    cap = cv2.VideoCapture(0)
    detector = handDetector()
    while True:
        success, img = cap.read()
        img = detector.findHands(img)
        lmList = detector.findPosition(img)
        if len(lmList) != 0:
            print(lmList[4])    #print my list value at a specific index

        cTime = time.time()
        fps = 1 / (cTime - pTime)
        pTime = cTime

        cv2.putText(img, str(int(fps)), (10, 70), cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 255), 3)

        cv2.imshow("Image", img)    #640x480 video
        cv2.waitKey(1)



if __name__ == "__main__":  #whatever written in main() will serve as a dummy code to showcase what this module can do
    main()