"""
Full Workout AI Trainer using YOLOv8-Pose (ultralytics)
Features:
 - Modes: MENU, PUSHUP, SQUAT, YOGA, JUMPING_JACK, BURPEE, FULL_BODY (auto)
 - Push-up, Squat, Jumping Jack, Burpee counters
 - Yoga pose correctness checker (Warrior II example)
 - Full body auto-detection routes to counters
 - Voice feedback (pyttsx3)
"""

import cv2
import numpy as np
import time
import math
import pyttsx3
from ultralytics import YOLO

# -----------------------
# Voice helper (pyttsx3)
# -----------------------
engine = pyttsx3.init()
_last_voice_time = 0.0
VOICE_MIN_INTERVAL = 1.0  # sec between voice messages

def say(text, min_interval=VOICE_MIN_INTERVAL):
    global _last_voice_time
    now = time.time()
    if now - _last_voice_time < min_interval:
        return
    _last_voice_time = now
    engine.say(text)
    engine.runAndWait()

# -----------------------
# Pose utility functions
# -----------------------
def calc_angle(a, b, c):
    a = np.array(a); b = np.array(b); c = np.array(c)
    # compute angle at point b between a->b and c->b
    ba = a - b
    bc = c - b
    cosang = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    cosang = np.clip(cosang, -1.0, 1.0)
    ang = np.degrees(np.arccos(cosang))
    return ang

def dist(a, b):
    return float(np.linalg.norm(np.array(a) - np.array(b)))

# COCO keypoint indices used by yolov8-pose (17 keypoints)
# 0: nose, 1:left_eye, 2:right_eye, 3:left_ear, 4:right_ear,
# 5:left_shoulder,6:right_shoulder,7:left_elbow,8:right_elbow,
# 9:left_wrist,10:right_wrist,11:left_hip,12:right_hip,
# 13:left_knee,14:right_knee,15:left_ankle,16:right_ankle

KP = {
    'nose':0,'left_eye':1,'right_eye':2,'left_ear':3,'right_ear':4,
    'left_shoulder':5,'right_shoulder':6,'left_elbow':7,'right_elbow':8,
    'left_wrist':9,'right_wrist':10,'left_hip':11,'right_hip':12,
    'left_knee':13,'right_knee':14,'left_ankle':15,'right_ankle':16
}

def kp_xy(keypoints, idx):
    """Return (x,y) of keypoint idx or None if not detected"""
    if keypoints is None: return None
    if idx < 0 or idx >= keypoints.shape[0]: return None
    x, y, conf = keypoints[idx]
    if conf <= 0:  # not visible
        return None
    return (float(x), float(y))

# -----------------------
# Exercise counters (state machines)
# -----------------------
def pushup_counter(kps, state, count):
    # use left/right elbow angles, average them if available
    l_sh = kp_xy(kps, KP['left_shoulder']); l_el = kp_xy(kps, KP['left_elbow']); l_wr = kp_xy(kps, KP['left_wrist'])
    r_sh = kp_xy(kps, KP['right_shoulder']); r_el = kp_xy(kps, KP['right_elbow']); r_wr = kp_xy(kps, KP['right_wrist'])

    angles = []
    if l_sh and l_el and l_wr:
        angles.append(calc_angle(l_sh, l_el, l_wr))
    if r_sh and r_el and r_wr:
        angles.append(calc_angle(r_sh, r_el, r_wr))
    if not angles:
        return state, count, None
    angle = float(np.mean(angles))

    # thresholds: DOWN ~ < 90 ; UP ~ > 160
    if angle < 95 and state == 'UP':
        state = 'DOWN'
    if angle > 160 and state == 'DOWN':
        state = 'UP'
        count += 1
        say("Good pushup!")
    return state, count, angle

def squat_counter(kps, state, count):
    l_hip = kp_xy(kps, KP['left_hip']); l_knee = kp_xy(kps, KP['left_knee']); l_ank = kp_xy(kps, KP['left_ankle'])
    r_hip = kp_xy(kps, KP['right_hip']); r_knee = kp_xy(kps, KP['right_knee']); r_ank = kp_xy(kps, KP['right_ankle'])
    angles = []
    if l_hip and l_knee and l_ank:
        angles.append(calc_angle(l_hip, l_knee, l_ank))
    if r_hip and r_knee and r_ank:
        angles.append(calc_angle(r_hip, r_knee, r_ank))
    if not angles:
        return state, count, None
    angle = float(np.mean(angles))
    # DOWN < ~75 , UP > ~150
    if angle < 80 and state == 'UP':
        state = 'DOWN'
    if angle > 150 and state == 'DOWN':
        state = 'UP'
        count += 1
        say("Nice squat!")
    return state, count, angle

def jumping_jack_counter(kps, state, count):
    # hands above shoulders + feet apart
    l_wr = kp_xy(kps, KP['left_wrist']); r_wr = kp_xy(kps, KP['right_wrist'])
    l_sh = kp_xy(kps, KP['left_shoulder']); r_sh = kp_xy(kps, KP['right_shoulder'])
    l_ank = kp_xy(kps, KP['left_ankle']); r_ank = kp_xy(kps, KP['right_ankle'])
    if not (l_wr and r_wr and l_sh and r_sh and l_ank and r_ank):
        return state, count, None
    hands_up = (l_wr[1] < l_sh[1] - 15) and (r_wr[1] < r_sh[1] - 15)
    shoulder_dist = dist(l_sh, r_sh)
    ankle_dist = dist(l_ank, r_ank)
    feet_apart = ankle_dist > 1.4 * shoulder_dist
    # state CLOSED -> OPEN when hands_up & feet_apart; OPEN -> CLOSED then count++
    if hands_up and feet_apart and state == 'CLOSED':
        state = 'OPEN'
    if (not hands_up or not feet_apart) and state == 'OPEN':
        state = 'CLOSED'
        count += 1
        say("Jumping jack!")
    return state, count, (hands_up, feet_apart)

def burpee_counter(kps, state, count):
    # simplified burpee detection using knee angle + wrist y relative to knee
    l_hip = kp_xy(kps, KP['left_hip']); l_knee = kp_xy(kps, KP['left_knee']); l_ank = kp_xy(kps, KP['left_ankle'])
    l_wr = kp_xy(kps, KP['left_wrist'])
    if not (l_hip and l_knee and l_ank and l_wr):
        return state, count, None
    knee_angle = calc_angle(l_hip, l_knee, l_ank)
    wrist_below_knee = l_wr[1] > l_knee[1] - 10
    standing = l_hip[1] < l_knee[1] - 30  # hip higher (y smaller) when standing
    # state machine: STAND -> DOWN -> PLANK -> STAND(+count)
    if state == 'STAND':
        if knee_angle < 95:
            state = 'DOWN'
    elif state == 'DOWN':
        if wrist_below_knee:
            state = 'PLANK'
    elif state == 'PLANK':
        if standing:
            state = 'STAND'
            count += 1
            say("Burpee counted. Well done!")
    return state, count, (knee_angle, wrist_below_knee, standing)

# -----------------------
# Yoga pose checker (Warrior II example)
# -----------------------
REFERENCE_WARRIOR = {
    'left_knee': 90,
    'right_knee': 170,
    'left_elbow': 180,
    'right_elbow': 180
}
YOGA_THRESH = 20

def yoga_checker(kps):
    # compute named angles (as available)
    results = {}
    l_sh = kp_xy(kps, KP['left_shoulder']); l_el = kp_xy(kps, KP['left_elbow']); l_wr = kp_xy(kps, KP['left_wrist'])
    r_sh = kp_xy(kps, KP['right_shoulder']); r_el = kp_xy(kps, KP['right_elbow']); r_wr = kp_xy(kps, KP['right_wrist'])
    l_hip = kp_xy(kps, KP['left_hip']); l_knee = kp_xy(kps, KP['left_knee']); l_ank = kp_xy(kps, KP['left_ankle'])
    r_hip = kp_xy(kps, KP['right_hip']); r_knee = kp_xy(kps, KP['right_knee']); r_ank = kp_xy(kps, KP['right_ankle'])
    angles = {}
    if l_sh and l_el and l_wr:
        angles['left_elbow'] = calc_angle(l_sh, l_el, l_wr)
    if r_sh and r_el and r_wr:
        angles['right_elbow'] = calc_angle(r_sh, r_el, r_wr)
    if l_hip and l_knee and l_ank:
        angles['left_knee'] = calc_angle(l_hip, l_knee, l_ank)
    if r_hip and r_knee and r_ank:
        angles['right_knee'] = calc_angle(r_hip, r_knee, r_ank)

    feedback = []
    score = 0
    total = len(REFERENCE_WARRIOR)
    for joint, ref in REFERENCE_WARRIOR.items():
        val = angles.get(joint)
        if val is None:
            feedback.append(f"{joint}: not visible")
            continue
        diff = abs(val - ref)
        if diff <= YOGA_THRESH:
            score += 1
        else:
            feedback.append(f"Fix {joint.replace('_',' ')} ({int(val)}° vs {ref}°)")
    accuracy = int((score / total) * 100)
    return accuracy, feedback, angles

# -----------------------
# Full-body auto-detection router
# -----------------------
def detect_and_route(kps, counters):
    # heuristics similar to earlier functions
    l_wr = kp_xy(kps, KP['left_wrist']); r_wr = kp_xy(kps, KP['right_wrist'])
    l_sh = kp_xy(kps, KP['left_shoulder']); r_sh = kp_xy(kps, KP['right_shoulder'])
    l_hip = kp_xy(kps, KP['left_hip']); l_knee = kp_xy(kps, KP['left_knee']); l_ank = kp_xy(kps, KP['left_ankle'])

    if not (l_sh and r_sh and l_hip):
        return "UNKNOWN"

    hands_above = False
    feet_apart = False
    if l_wr and r_wr:
        hands_above = (l_wr[1] < l_sh[1] - 15) and (r_wr[1] < r_sh[1] - 15)
    if l_ank and kp_xy(kps, KP['right_ankle']):
        shoulder_dist = dist(l_sh, r_sh)
        ankle_dist = dist(l_ank, kp_xy(kps, KP['right_ankle']))
        feet_apart = ankle_dist > 1.4 * shoulder_dist

    # elbow angle detection for pushup
    left_elbow_ang = None
    if kp_xy(kps, KP['left_shoulder']) and kp_xy(kps, KP['left_elbow']) and kp_xy(kps, KP['left_wrist']):
        left_elbow_ang = calc_angle(kp_xy(kps, KP['left_shoulder']), kp_xy(kps, KP['left_elbow']), kp_xy(kps, KP['left_wrist']))

    # knee angle
    knee_angle = None
    if l_hip and l_knee and l_ank:
        knee_angle = calc_angle(l_hip, l_knee, l_ank)

    # heuristics priority:
    # 1. jumping jack (hands_above & feet_apart)
    # 2. pushup (elbow angle cycling)
    # 3. burpee/squat (knee bent)
    if hands_above and feet_apart:
        counters['jj_state'], counters['jj_count'], _ = jumping_jack_counter(kps, counters['jj_state'], counters['jj_count'])
        return "JUMPING_JACK"
    if left_elbow_ang is not None and left_elbow_ang < 150:
        counters['push_state'], counters['push_count'], _ = pushup_counter(kps, counters['push_state'], counters['push_count'])
        return "PUSHUP"
    if knee_angle is not None and knee_angle < 100:
        # update squat and burpee states
        counters['squat_state'], counters['squat_count'], _ = squat_counter(kps, counters['squat_state'], counters['squat_count'])
        counters['burp_state'], counters['burp_count'], _ = burpee_counter(kps, counters['burp_state'], counters['burp_count'])
        return "SQUAT/BURPEE"
    return "STAND"

# -----------------------
# Main - YOLOv8 Pose loop
# -----------------------
def main():
    # Create model (downloads model weights if needed)
    model = YOLO("yolov8n-pose.pt")  # switch to yolov8m-pose.pt for more accuracy

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    # app state
    mode = "MENU"
    push_state, push_count = "UP", 0
    squat_state, squat_count = "UP", 0
    jj_state, jj_count = "CLOSED", 0
    burp_state, burp_count = "STAND", 0

    counters = {
        'push_state': push_state, 'push_count': push_count,
        'squat_state': squat_state, 'squat_count': squat_count,
        'jj_state': jj_state, 'jj_count': jj_count,
        'burp_state': burp_state, 'burp_count': burp_count
    }

    # smoothing / debounce
    prev_label = ""
    last_update = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        # model expects BGR frames
        results = model(frame, stream=False)  # returns list of Results
        # pick first detection (we assume single person)
        kps = None
        if len(results) > 0:
            r = results[0]
            # ultralytics may expose pose keypoints as r.keypoints or r.masks; try safe extraction
            if hasattr(r, 'keypoints') and r.keypoints is not None:
                # r.keypoints.xy is not always standard; r.keypoints.data likely contains (n,17,3)
                try:
                    data = r.keypoints.data  # tensor-like -> numpy
                    if isinstance(data, (list, tuple)):
                        data = np.array(data)
                    if len(data.shape) == 3:
                        # shape (num_people, 17, 3) -> pick first person
                        kps = data[0]
                    elif len(data.shape) == 2 and data.shape[1] == 51:  # flattened 17*3
                        kps = data.reshape(-1,17,3)[0]
                except Exception:
                    # fallback: try r.xyxyn or r.keypoints.xy (older API)
                    try:
                        kps = np.array(r.keypoints.xy)  # may be (17,2)
                        # if no confidence channel, append ones
                        if kps.shape[1] == 2:
                            kps = np.hstack([kps, np.ones((kps.shape[0],1))])
                    except Exception:
                        kps = None
            else:
                # maybe results contain .orig_img and .boxes, but no keypoints
                kps = None

        # draw & logic
        draw = frame.copy()
        if kps is not None:
            # draw keypoints
            for i in range(kps.shape[0]):
                x,y,c = kps[i]
                if c > 0.05:
                    cv2.circle(draw, (int(x), int(y)), 4, (0,255,0), -1)

            if mode == "PUSHUP":
                push_state, push_count, ang = pushup_counter(kps, push_state, push_count)
                cv2.putText(draw, f"Pushups: {push_count}", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
                if ang is not None:
                    cv2.putText(draw, f"Elbow angle: {int(ang)}", (10,80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            elif mode == "SQUAT":
                squat_state, squat_count, ang = squat_counter(kps, squat_state, squat_count)
                cv2.putText(draw, f"Squats: {squat_count}", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
                if ang is not None:
                    cv2.putText(draw, f"Knee angle: {int(ang)}", (10,80), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            elif mode == "YOGA":
                acc, feedback, angles = yoga_checker(kps)
                cv2.putText(draw, f"Yoga Accuracy: {acc}%", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
                y = 80
                for f in feedback:
                    cv2.putText(draw, f, (10,y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,255), 2)
                    y += 30
                if len(feedback) > 0:
                    say("Fix your posture", min_interval=2.0)
            elif mode == "JUMPING_JACK":
                jj_state, jj_count, info = jumping_jack_counter(kps, jj_state, jj_count)
                cv2.putText(draw, f"Jumping Jacks: {jj_count}", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
            elif mode == "BURPEE":
                burp_state, burp_count, info = burpee_counter(kps, burp_state, burp_count)
                cv2.putText(draw, f"Burpees: {burp_count}", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,255,0), 2)
            elif mode == "FULL_BODY":
                # update counters dict
                counters['push_state'] = push_state; counters['push_count'] = push_count
                counters['squat_state'] = squat_state; counters['squat_count'] = squat_count
                counters['jj_state'] = jj_state; counters['jj_count'] = jj_count
                counters['burp_state'] = burp_state; counters['burp_count'] = burp_count

                label = detect_and_route(kps, counters)

                # retrieve them back
                push_state, push_count = counters['push_state'], counters['push_count']
                squat_state, squat_count = counters['squat_state'], counters['squat_count']
                jj_state, jj_count = counters['jj_state'], counters['jj_count']
                burp_state, burp_count = counters['burp_state'], counters['burp_count']

                cv2.putText(draw, f"Mode: FULL_BODY (auto)", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,200,0), 2)
                cv2.putText(draw, f"Detected: {label}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)
                cv2.putText(draw, f"P:{push_count} S:{squat_count} J:{jj_count} B:{burp_count}", (10,100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
        else:
            cv2.putText(draw, "No person/keypoints detected", (10,40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

        # menu overlay
        if mode == "MENU":
            cv2.putText(draw, "AI FITNESS TRAINER - YOLOv8-Pose", (40,60), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255,0,0), 2)
            cv2.putText(draw, "1 - Pushup | 2 - Squat | 3 - Yoga", (40,120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(draw, "4 - Jumping Jack | 5 - Burpee | 6 - Full Body", (40,160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.putText(draw, "M - Menu | Q - Quit", (40,200), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200,200,200), 2)

        cv2.imshow("AI Trainer - YOLOv8 Pose", draw)
        key = cv2.waitKey(1) & 0xFF
        if key == ord('1'): mode = "PUSHUP"
        elif key == ord('2'): mode = "SQUAT"
        elif key == ord('3'): mode = "YOGA"
        elif key == ord('4'): mode = "JUMPING_JACK"
        elif key == ord('5'): mode = "BURPEE"
        elif key == ord('6'): mode = "FULL_BODY"
        elif key == ord('m'): mode = "MENU"
        elif key == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()


