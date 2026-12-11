import cv2
import math
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# ---------- Imagens ----------
imagem_mao = cv2.imread("aidento.png")
if imagem_mao is None:
    raise SystemExit("Não achei aidento.png na pasta do projeto.")

imagem_l = cv2.imread("lule.png")
if imagem_l is None:
    raise SystemExit("Não achei lule.png na pasta do projeto.")


# ---------- Funções auxiliares ----------
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def dedo_esticado(lm, tip, pip):
    return dist(lm[0], lm[tip]) > dist(lm[0], lm[pip])


def mao_esticada(lm):
    dedos = [(8, 6), (12, 10), (16, 14), (20, 18)]
    if not all(dedo_esticado(lm, t, p) for t, p in dedos):
        return False

    tamanho_mao = dist(lm[0], lm[9])
    if dist(lm[8], lm[20]) > tamanho_mao * 0.8:
        return False

    dx = abs(lm[9].x - lm[0].x)
    dy = abs(lm[9].y - lm[0].y)
    return dx > dy


def gesto_L(lm):
    """Polegar + indicador esticados formando um L; outros dedos dobrados."""
    tamanho_mao = dist(lm[0], lm[9])

    # indicador esticado
    if not dedo_esticado(lm, 8, 6):
        return False

    # médio, anelar e mindinho dobrados
    for tip, pip in [(12, 10), (16, 14), (20, 18)]:
        if dedo_esticado(lm, tip, pip):
            return False

    # polegar esticado (ponta longe da base do indicador)
    if dist(lm[4], lm[5]) < tamanho_mao * 0.5:
        return False

    # ângulo entre polegar e indicador (~90 graus)
    v_polegar = (lm[4].x - lm[2].x, lm[4].y - lm[2].y)
    v_indicador = (lm[8].x - lm[5].x, lm[8].y - lm[5].y)
    ang = abs(math.degrees(
        math.atan2(v_polegar[1], v_polegar[0]) -
        math.atan2(v_indicador[1], v_indicador[0])
    ))
    if ang > 180:
        ang = 360 - ang
    return 50 <= ang <= 130


def mostrar_imagem(frame, imagem):
    h, w = frame.shape[:2]
    ih, iw = imagem.shape[:2]
    escala = min(w * 0.5 / iw, h * 0.5 / ih)
    img = cv2.resize(imagem, (int(iw * escala), int(ih * escala)))
    nh, nw = img.shape[:2]
    margem = 10
    y, x = margem, w - nw - margem
    frame[y:y + nh, x:x + nw] = img


# ---------- Loop principal ----------
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb)

    gesto_mao = False
    gesto_l = False

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            lm = hand_landmarks.landmark
            if mao_esticada(lm):
                gesto_mao = True
            if gesto_L(lm):
                gesto_l = True

    if gesto_mao:
        mostrar_imagem(frame, imagem_mao)
    elif gesto_l:
        mostrar_imagem(frame, imagem_l)

    cv2.imshow("Neneco Hand Tracking", frame)
    if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
        break

cap.release()
cv2.destroyAllWindows()