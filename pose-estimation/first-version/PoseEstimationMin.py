import cv2
import mediapipe as mp
import time

mpPose = mp.solutions.pose
pose = mpPose.Pose()
mpDraw = mp.solutions.drawing_utils # desenhar os landmarks

cap = cv2.VideoCapture('PoseVideos/1.mp4')
pTime = 0

while True:
    sucess, img = cap.read()
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = pose.process(imgRGB)
    #print(results.pose_landmarks)
    
    if results.pose_landmarks:
        mpDraw.draw_landmarks(img, results.pose_landmarks, mpPose.POSE_CONNECTIONS)
        
        for id, lm in enumerate(results.pose_landmarks.landmark):
                # print(id, lm) 
                # h para height, c para weight, c para channel
                h, w, c = img.shape
                # x e y para posições, int para não ser decimais, cordenadas reais
                cx, cy = int(lm.x*w), int(lm.y*h)
                print(id, cx, cy)
     
                cv2.circle(img, (cx,cy), 2, (255, 0, 0), cv2.FILLED)
    
    cTime = time.time()
    fps = 1 / (cTime-pTime)
    pTime=cTime
    
    cv2.putText(img, str(int(fps)),(70,50), cv2.FONT_HERSHEY_PLAIN,3, (255, 0, 0), 3)
    cv2.imshow("Image", img)
    cv2.waitKey(1)