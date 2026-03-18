import cv2
import mediapipe as mp
import time
import HandTrackingModule as htm

pTime = 0 # tempo passado
cTime = 0 # tempo atual
cap = cv2.VideoCapture(0)
detector = htm.handDetector()

while True:
    # sucesso quando camera roda
    sucess, img = cap.read() # carregar camera
    img = detector.findHands(img) # carregar findHands da classe detector
    lmList = detector.findPosition(img) # carregar findPosition da classe detector
    if len(lmList) != 0:
        print(lmList[8])
        
    
    cTime = time.time()
    fps = 1/(cTime-pTime) # calcular fps
    pTime = cTime
    
    cv2.putText(img, str(int(fps)), (10,70), cv2.FONT_HERSHEY_PLAIN,3,(255,0,255),2)
    
    cv2.imshow("Image", img)
    cv2.waitKey(1)