import time
import mediapipe as mp
import cv2
import pygame

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_PATH = "hand_landmarker.task"
base_options = mp_python.BaseOptions(model_asset_path=MODEL_PATH)

options = mp_vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=mp_vision.RunningMode.VIDEO,
    num_hands=2,
)
# we are loading the hand model once, before the loop

landmarker = mp_vision.HandLandmarker.create_from_options(options)

# pairs of points to join with a line
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),           
    (0, 5), (5, 6), (6, 7), (7, 8),            
    (5, 9), (9, 10), (10, 11), (11, 12),       
    (9, 13), (13, 14), (14, 15), (15, 16),    
    (13, 17), (17, 18), (18, 19), (19, 20),    
    (0, 17) ]

def draw_landmarks(frame, hand_landmarks):
    h, w, _ = frame.shape
    points = [(int(lm.x * w), int(lm.y * h)) for lm in hand_landmarks]

    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, points[start_idx], points[end_idx], (0, 255, 0), 2)

    for x, y in points:
        cv2.circle(frame, (x, y), 4, (0, 0, 255), -1)

# a finger is up if its tip is above the joint. y is 0 at the top of the picture
# so being above means the tip's y is smaller than the joint's y (when the finger is up)
def count_fingers(hand_landmarks,label):
    count=0
    if hand_landmarks[8].y<hand_landmarks[6].y:
        count+=1
    if hand_landmarks[12].y<hand_landmarks[10].y:
        count+=1
    if hand_landmarks[16].y<hand_landmarks[14].y:
        count+=1
    if hand_landmarks[20].y<hand_landmarks[18].y:
        count+=1
    # thumb moves sideways, so to check if its bent we compare x
    #the direction depends on the hand, for right and left hand it will move in opposite directions when it bends,
    #so two different cases
    
    if label=="Right":
        if hand_landmarks[4].x>hand_landmarks[3].x:
            count+=1
    elif label=="Left":
        if hand_landmarks[4].x<hand_landmarks[3].x:
            count+=1

    return count

pygame.mixer.init()

#it is a dictionary where the keys are the count of fingers up, and the values are the sounds to be played
#(of the note which that count refers to)

sounds_mapping={1:"sounds_swaras/1_Sa.mp3",2:"sounds_swaras/2_Re.mp3",
                3:"sounds_swaras/3_Ga.mp3",4:"sounds_swaras/4_Ma.mp3",
                5:"sounds_swaras/5_Pa.mp3",6:"sounds_swaras/6_Dha.mp3",
                7:"sounds_swaras/7_Ni.mp3",8:"sounds_swaras/8_Sa_upper.mp3",}

swara_names = {1: "Sa", 2: "Re", 3: "Ga", 4: "Ma",
               5: "Pa", 6: "Dha", 7: "Ni", 8: "Sa (upper)"}
    

previous_count=0
last_total=0
same_frames=0
cap = cv2.VideoCapture(0)
start_time = time.time()

while cap.isOpened():
    
    success, frame = cap.read()
    if not success:
        break 
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int((time.time() - start_time) * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)
    total=0
    if result.hand_landmarks:
        for i,hand_landmarks in enumerate (result.hand_landmarks):
            label=result.handedness[i][0].category_name
            total+=count_fingers(hand_landmarks,label)
            draw_landmarks(frame,hand_landmarks)

    # count how many frames in a row show the same number
    if total==last_total:
        same_frames+=1
    else:
        same_frames=0
        last_total=total

    if same_frames>5 and total!=previous_count:
    # it only plays when the number is steady and new (as we check there are minimum 6 same frames), so notes don't repeat
        if total in sounds_mapping:
            pygame.mixer.music.load(sounds_mapping[total])
            pygame.mixer.music.play()
        previous_count=total
        

    cv2.putText(frame, str(total), (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 255, 0), 5)
    if previous_count in swara_names:
        cv2.putText(frame, swara_names[previous_count], (50, 200), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 0, 0), 4)

    cv2.imshow("Swara Player", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break


cap.release()
cv2.destroyAllWindows()
landmarker.close()
