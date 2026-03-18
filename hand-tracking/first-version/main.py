import cv2
import mediapipe as mp
import time

cap = cv2.VideoCapture(0)

mpHands = mp.solutions.hands # modulo que detecta as mãos
hands = mpHands.Hands() # variavel .Hands() cria o modelo de reconhecimento das mãos e gera os landmarks
mpDraw = mp.solutions.drawing_utils # desenhar os landmarks

pTime = 0 # tempo passado
cTime = 0 # tempo atual

while True:
    # sucesso quando camera roda
    sucess, img = cap.read()
    # inverter a imagem
    img = cv2.flip(img, 1)
    # preto e branco para detectar melhor pois são menos bits
    imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    # resultado é processamento
    results = hands.process(imgRGB)
    #print(results.multi_hand_landmarks)
    
    # resultado dos landmarks das mãos
    if results.multi_hand_landmarks:
        for handLms in results.multi_hand_landmarks:
            # estrutura dos landmarks, id com indice (0,20) e lm para cordenadas
            for id, lm in enumerate(handLms.landmark):
                # print(id, lm) 
                # h para height, c para weight, c para channel
                h, w, c = img.shape
                # x e y para posições, int para não ser decimais, cordenadas reais
                cx, cy = int(lm.x*w), int(lm.y*h)
                print(id, cx, cy)

                cv2.circle(img, (cx,cy), 5, (255, 0, 255), cv2.FILLED)
                
            # desenhar landmarks com media pipe (mp)
            mpDraw.draw_landmarks(img, handLms, mpHands.HAND_CONNECTIONS)
            
    cTime = time.time()
    fps = 1/(cTime-pTime)
    pTime = cTime
    
    cv2.putText(img, str(int(fps)), (10,70), cv2.FONT_HERSHEY_PLAIN,3,(255,0,255),2)
    
    cv2.imshow("Image", img)
    cv2.waitKey(1)