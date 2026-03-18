import cv2
import mediapipe as mp
import time

class handDetector():
    # especificações da documentação da variavel .Hands()
    def __init__(self, mode=False, maxHands = 2, modelComplexity=1, detectionCon=0.5, trackCon =0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.modelComplexity = modelComplexity
        self.detectionCon = detectionCon
        self.trackCon = trackCon
        
        self.mpHands = mp.solutions.hands # modulo que detecta as mãos
        self.hands = self.mpHands.Hands(self.mode, self.maxHands, self.modelComplexity, self.detectionCon, self.trackCon) # variavel .Hands() cria o modelo de reconhecimento das mãos e gera os landmarks
        self.mpDraw = mp.solutions.drawing_utils # desenhar os landmarks
    
    def findHands(self, img, draw=True): # com base nas especificações, camera, e landmark ativo
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.results = self.hands.process(imgRGB)

        if self.results.multi_hand_landmarks: # quando tiver com landmark
            for handLms in self.results.multi_hand_landmarks: # fazer para as duas mãos
                if draw: # se draw tiver ativo
                    # desenhar landmarks com media pipe (mp)
                    self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img
    
    def findPosition(self, img, handNo=0, draw= True):
        
        lmList = [] # criar lista das posições
        
        if self.results.multi_hand_landmarks: # quando tiver com landmark
            
            # for handLms in self.results.multi_hand_landmarks (para todas as mãos)
            
            myHand = self.results.multi_hand_landmarks[handNo] # identificar qual é a mão
            for id, lm in enumerate(myHand.landmark): # pegar indice ID e lm cordenadas
                h, w, c = img.shape # height, weight, cordenadas
                cx, cy = int(lm.x*w), int(lm.y*h) # cordenadas reais sem decimais
                lmList.append([id, cx, cy]) # adicionar cordenadas a lista
                if draw: # se draw tiver ativo
                    if id == 8: # no indice 8
                        cv2.circle(img, (cx,cy), 15, (255, 0, 255), cv2.FILLED)
                
        return lmList
    
def main():
    pTime = 0 # tempo passado
    cTime = 0 # tempo atual
    cap = cv2.VideoCapture(0)
    detector = handDetector()

    while True:
        # sucesso quando camera roda
        sucess, img = cap.read() # carregar camera
        img = cv2.flip(img, 1) # inverter a imagem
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

if __name__ == "__main__":
    main()