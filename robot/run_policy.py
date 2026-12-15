import codey
import rocky
import event
import time
import math

try:
    import ustruct as struct
except ImportError:
    import struct
try:
    import ubinascii as binascii
except ImportError:
    import binascii
try:
    import urandom as random
except ImportError:
    import random

#@@CONFIG_BEGIN
ROBOT_ID = "A"
OTHER_ID = "B"
DIMS = (32, 64, 64, 4)
SCALES = (1.0, 1.0, 1.0)
BIASES = ((0.0,), (0.0,), (0.0,))
WEIGHTS = ("", "", "")
FRAME_STACK = 4
DELTA_SCALE = 10.0
POWER_FWD = 50
POWER_TURN = 50
T_FWD = 0.2
T_TURN = 0.2
T_TURN_R = 0.2
T_STOP = 0.2
T_SETTLE = 0.15
STEP_LIMIT = 300
GREEDY = False
IR_CLEAR = 1.0
IR_OBSTACLE = 0.0
MATE_HOLD = 1
USE_MATE = True
LOG = True
KIND = "net"
SEPARATE = False
#@@CONFIG_END
MATE_LISTEN = 0.5  # с слухаємо партнера на кожному кроці

FORWARD = 0
TURN_LEFT = 1
TURN_RIGHT = 2
STOP = 3
OBS_DIM = 8

mode = 0
running = False


def now():
    try:
        return time.ticks_ms() / 1000
    except AttributeError:
        return time.time()


def tanh(x):
    if x > 9.0:
        return 1.0
    if x < -9.0:
        return -1.0
    e = math.exp(2.0 * x)
    return (e - 1.0) / (e + 1.0)


def clip(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


class Brain:
    def __init__(self):
        self.rows = []
        for li in range(3):
            n_in = DIMS[li]
            n_out = DIMS[li + 1]
            flat = struct.unpack("<%dh" % (n_in * n_out), binascii.a2b_base64(WEIGHTS[li]))
            self.rows.append([flat[j * n_in:(j + 1) * n_in] for j in range(n_out)])
            flat = None
        self.reset()

    def reset(self):
        self.frames = [[0.0] * OBS_DIM for i in range(FRAME_STACK)]
        self.first = True

    def logits(self, x):
        for li in range(3):
            sc = SCALES[li]
            b = BIASES[li]
            rows = self.rows[li]
            y = []
            for j in range(len(rows)):
                s = 0
                for w, xi in zip(rows[j], x):
                    s += w * xi
                s = b[j] + sc * s
                if li < 2:
                    s = tanh(s)
                y.append(s)
            x = y
        return x

    def act(self, obs):
        if self.first:
            self.frames = [[0.0] * OBS_DIM for i in range(FRAME_STACK)]
            self.frames[-1] = list(obs)
            self.first = False
        else:
            self.frames = self.frames[1:] + [list(obs)]
        x = []
        for f in self.frames:
            x.extend(f)
        z = self.logits(x)
        if GREEDY:
            best = 0
            for i in range(1, len(z)):
                if z[i] > z[best]:
                    best = i
            return best
        m = max(z)
        p = [math.exp(v - m) for v in z]
        tot = sum(p)
        u = random.getrandbits(16) / 65536.0 * tot
        acc = 0.0
        for i in range(len(p)):
            acc += p[i]
            if u < acc:
                return i
        return len(p) - 1


class ScanGo:
    def __init__(self):
        self.reset()

    def new_state(self):
        return {"mode": "SCAN", "scan_i": 0, "readings": [], "align": 0, "go_left": 0,
                "avoid_left": 0, "avoid_dir": TURN_LEFT}

    def reset(self):
        self.st = self.new_state()

    def rnd(self):
        return random.getrandbits(16) / 65536.0

    def act(self, o):
        S = 20
        st = self.st
        light = o[1]
        obstacle = o[0] < 0.2 and light < 0.45
        mate = SEPARATE and o[3] > 0.5 and o[0] < 0.8
        if (st["mode"] == "GO" or st["mode"] == "ALIGN") and (obstacle or mate):
            st["mode"] = "AVOID"
            st["avoid_left"] = 3 + (2 if mate else 0)
            st["avoid_dir"] = TURN_RIGHT if self.rnd() < 0.5 else TURN_LEFT
        if st["mode"] == "AVOID":
            if st["avoid_left"] > 0:
                st["avoid_left"] -= 1
                return st["avoid_dir"]
            self.st = self.new_state()
            st = self.st
        if st["mode"] == "SCAN":
            if st["scan_i"] == 0:
                st["readings"] = [light]
            else:
                st["readings"].append(light)
            if st["scan_i"] < S:
                st["scan_i"] += 1
                return TURN_LEFT
            r = st["readings"][:S]
            if max(r) - min(r) < 0.01:
                st["align"] = int(self.rnd() * S)
            else:
                best = 0
                bv = -1.0
                for i in range(S):
                    v = (r[i - 1] + r[i] + r[(i + 1) % S]) / 3.0
                    if v > bv:
                        bv = v
                        best = i
                st["align"] = best
            st["mode"] = "ALIGN"
        if st["mode"] == "ALIGN":
            if st["align"] > 0:
                st["align"] -= 1
                return TURN_LEFT
            frac = (light if light < 0.6 else 0.6) / 0.6
            g = int(60 * (1.0 - frac))
            st["go_left"] = 5 if g < 5 else (60 if g > 60 else g)
            st["mode"] = "GO"
        if st["go_left"] > 0:
            st["go_left"] -= 1
            return FORWARD
        self.st = self.new_state()
        return self.act(o)


class Robot:
    def __init__(self):
        self.brain = Brain() if KIND == "net" else ScanGo()
        self.reset()

    def reset(self):
        self.brain.reset()
        self.prev_light = None
        self.last_action = STOP
        self.mate_age = 99
        self.last_raw = ""

    def read_mate(self):
        if not USE_MATE:
            return 0.0
        try:
            # Приймач повертає "" коли нічого немає, а власну передачу чує сам (raw == свій ID).
            # Схема ALOHA: у кожному циклі з імовірністю 1/4 передаємо, інакше слухаємо (3 опитування).
            # Так два роботи рідко передають одночасно, а більшу частину вікна кожен слухає.
            t_end = now() + MATE_LISTEN
            while now() < t_end:
                if random.getrandbits(2) == 0:
                    codey.ir.send(ROBOT_ID)
                    time.sleep(0.02)
                for i in range(3):
                    m = codey.ir.receive()
                    if m is not None and m != "":
                        self.last_raw = str(m)
                        if OTHER_ID in self.last_raw:
                            self.mate_age = 0
                    time.sleep(0.01)
        except Exception:
            pass
        flag = 1.0 if self.mate_age < MATE_HOLD else 0.0
        self.mate_age += 1
        return flag

    def sense(self):
        light = codey.light_sensor.get_value() / 100.0
        ir = IR_OBSTACLE if rocky.color_ir_sensor.is_obstacle_ahead() else IR_CLEAR
        if self.prev_light is None:
            delta = 0.0
        else:
            delta = clip((light - self.prev_light) * DELTA_SCALE, -1.0, 1.0)
        self.prev_light = light
        mate = self.read_mate()
        obs = [ir, light, delta, mate, 0.0, 0.0, 0.0, 0.0]
        obs[4 + self.last_action] = 1.0
        return obs

    def do(self, a):
        if a == FORWARD:
            rocky.drive(POWER_FWD, POWER_FWD)
            time.sleep(T_FWD)
        elif a == TURN_LEFT:
            rocky.drive(-POWER_TURN, POWER_TURN)
            time.sleep(T_TURN)
        elif a == TURN_RIGHT:
            rocky.drive(POWER_TURN, -POWER_TURN)
            time.sleep(T_TURN_R)
        else:
            time.sleep(T_STOP)
        rocky.stop()
        try:
            codey.ir.send(ROBOT_ID)
        except Exception:
            pass
        time.sleep(T_SETTLE)
        self.last_action = a


def wait_release():
    while codey.button_a.is_pressed() or codey.button_b.is_pressed():
        time.sleep(0.05)


def run_policy():
    global running
    running = True
    robot = Robot()
    for c in (3, 2, 1):
        codey.display.show(c)
        time.sleep(1)
    wait_release()
    t0 = now()
    n = 0
    while n < STEP_LIMIT:
        if codey.button_b.is_pressed():
            break
        obs = robot.sense()
        t1 = now()
        a = robot.brain.act(obs)
        net_s = now() - t1
        robot.do(a)
        n += 1
        if LOG:
            print("STEP," + ROBOT_ID + "," + str(n) + "," + str(round(now() - t0, 2)) + ","
                  + str(obs[0]) + "," + str(round(obs[1], 3)) + "," + str(round(obs[2], 3)) + ","
                  + str(obs[3]) + "," + str(a) + "," + str(round(net_s, 3)))
    rocky.stop()
    print("END," + ROBOT_ID + "," + str(n) + "," + str(round(now() - t0, 2)))
    codey.display.show(n)
    running = False


def bench_ir():
    global running
    running = True
    robot = Robot()
    for i in range(100):
        if codey.button_b.is_pressed():
            break
        flag = robot.read_mate()
        codey.display.show(int(flag))
        print("MATE," + ROBOT_ID + "," + str(int(flag)) + ",raw," + repr(robot.last_raw))
        time.sleep(0.1)
    running = False


def calib_fwd():
    global running
    running = True
    for i in range(10):
        rocky.drive(POWER_FWD, POWER_FWD)
        time.sleep(T_FWD)
        rocky.stop()
        time.sleep(T_SETTLE)
    print("CALIB_FWD,10," + str(POWER_FWD) + "," + str(T_FWD))
    codey.display.show(10)
    running = False


def calib_turn():
    global running
    running = True
    for i in range(12):
        rocky.drive(-POWER_TURN, POWER_TURN)
        time.sleep(T_TURN)
        rocky.stop()
        time.sleep(T_SETTLE)
    print("CALIB_TURN_LEFT,12," + str(POWER_TURN) + "," + str(T_TURN))
    codey.display.show(12)
    running = False


def calib_turn_right():
    global running
    running = True
    for i in range(12):
        rocky.drive(POWER_TURN, -POWER_TURN)
        time.sleep(T_TURN_R)
        rocky.stop()
        time.sleep(T_SETTLE)
    print("CALIB_TURN_RIGHT,12," + str(POWER_TURN) + "," + str(T_TURN_R))
    codey.display.show(12)
    running = False


def sense_check():
    global running
    running = True
    robot = Robot()
    for i in range(50):
        if codey.button_b.is_pressed():
            break
        o = robot.sense()
        print("OBS," + ",".join([str(round(v, 3)) for v in o]))
        codey.display.show(int(o[1] * 100))
        time.sleep(0.2)
    running = False


@event.start
def start_cb():
    print("MODES: 0 run policy, 1 IR bench, 2 calib forward, 3 calib turn left, 4 sensors, 5 calib turn right")
    codey.display.show(mode)


@event.button_c_pressed
def c_cb():
    global mode
    if running:
        return
    mode = (mode + 1) % 6
    codey.display.show(mode)


@event.button_a_pressed
def a_cb():
    if running:
        return
    if mode == 0:
        run_policy()
    elif mode == 1:
        bench_ir()
    elif mode == 2:
        calib_fwd()
    elif mode == 3:
        calib_turn()
    elif mode == 5:
        calib_turn_right()
    else:
        sense_check()
