"""Main file for algorithm.

Pulls together pid algorithm with the ramram algorithm to take in data about positions/orientations of bot and enemy and output how bot should move (left and right side).
"""

import logging
import math
import random
import time

import numpy as np

from .pid import PIDController
from .ram_helper import check_wall, clamp, init_values, invert_y, mix_speed_turn, to_float

logger = logging.getLogger(__name__)


class Ram:
    """Controls our bot's prediction algorithms to return turn and distance values to hit the enemy bot.

    Attributes:
        huey_position (np.ndarray) : Huey's current center [x, y] in pixels
        huey_old_position (np.ndarray) : Huey's last position
        huey_orientation (float) : Huey's calculated orientation in degrees
        enemy_position (np.ndarray) : Enemy's current center [x, y] in pixels
        huey_girth (float) : Half of Huey's bbox diagonal in pixels (about its radius), used for wall-proximity checks. Defaults to 67
        huey_old_speed (float) : Last speed command sent, from -1 to 1. Reused when Huey isn't detected
        huey_old_turn (float) : Huey's turn value from the last frame
        left (float) : Final ramram output for left motor
        right (float) : Final ramram output for right motor
        huey_pos_count (int) : Number of ram_ram calls since init, starting at 1
        huey_previous_positions (list[np.ndarray]) : Stored huey previous positions
        huey_previous_orientations (list[float]) : Stored huey previous orientations
        enemy_previous_positions (list[np.ndarray]) : Stored enemy previous positions
        old_time (float) : Time of last loop through ramram
        delta_t (float) : Change in time since last loop through algorithm
        turn_pid (PIDController) : Object that controls PID for turn values
        speed_pid (PIDController) : Object that controls PID for speed values
        recovering_until (float) : Time in seconds based on time.time(); controls when to stop recovering
        recover_speed (float) : Recover speed value
        recover_turn (float) : Recover turn value
        is_recovering (bool) : If Huey is recovering
        is_backing (bool) : Whether Huey is doing a wall escape, either forward or backward
    """

    # ----------------------------- CONSTANTS -----------------------------
    HIT_PRED_BUFFER = 10 # how many previous Huey hit preds we are recording 
    HISTORY_BUFFER = 20  # how many previous Huey or enemy position we are recording
    DANGER_ZONE = 55  # TODO: for smarter algo
    MAX_SPEED = 1  # magnitude between 0 and 1
    MAX_TURN = 1  # between 0 and 1
    ARENA_WIDTH = 700  # in pixels
    TOLERANCE = 10  # how close Huey's prev pos are permitted to be
    BACK_UP_SPEED = -0.7
    BACK_UP_TURN = 0
    FORWARD_SPEED = 0.7
    FORWARD_TURN = 0
    LEFT_SPEED = 0.7
    LEFT_TURN = -0.7
    RIGHT_SPEED = 0.7
    RIGHT_TURN = 0.7
    BACK_UP_THRESHOLD = 10  # > Double EDGE_THRESHOLD
    EDGE_THRESHOLD = 5
    RECOVERY_SPEED_VALUES = (
        BACK_UP_SPEED * 0.8,
        LEFT_SPEED * 0.8,
        RIGHT_SPEED * 0.8,
        FORWARD_SPEED * 0.8,
    )
    RECOVERY_TURN_VALUES = (BACK_UP_TURN, LEFT_TURN, RIGHT_TURN, FORWARD_TURN)
    HIT_THRESHOLDS = {
                        "rad": 0.15,
                        "head": 0.30,
                        "loss": 0.05
                    }
    HIT_PRED_MIN = 3
    USE_PID = True
    is_recovering = False
    is_backing = False
    reverse = 0
    recovery_step = 0
    against_wall = ""
    moving_forward = -1
    

    def __init__(
        self,
        bots: dict | None = None,
        huey_position: np.ndarray | tuple[float, float] = (ARENA_WIDTH, ARENA_WIDTH),
        huey_old_position: np.ndarray | tuple[float, float] = (ARENA_WIDTH, ARENA_WIDTH),
        huey_orientation: float = 45,
        enemy_position: np.ndarray | tuple[float, float] = (0, 0),
        huey_old_turn: float = 0,
        huey_old_speed: float = 0,
        is_recovering: bool = False,
    ) -> None:
        """Instantiates state of ram alorithm (where Huey and enemy are, history buffers, timing, PID controllers, and recovery flags).

        Args:
            bots: Dictionary of huey and enemy, each being a dictionary itself of position, and for huey orientation.
            huey_position: Huey's center
            huey_old_position: Huey's previous center
            huey_orientation: Which way Huey is facing, in degrees
            enemy_position: Enemy's current center
            huey_old_turn: Last turn command, from -1 to 1
            huey_old_speed: Last speed command, from -1 to 1
            is_recovering: Whether Huey should be recovering initially

        Returns:
            None
        """
        if bots is None:
            # initialize the position and orientation of huey
            self.huey_position = np.array(
                huey_position
                if huey_position is not None
                else (self.ARENA_WIDTH / 2, self.ARENA_WIDTH / 2),
                dtype=float,
            )
            self.huey_old_position = np.array(
                huey_old_position if huey_old_position is not None else self.huey_position.copy(),
                dtype=float,
            )
            # TODO: Fix orientation init
            self.huey_orientation = float(huey_orientation if huey_orientation is not None else 0.0)
            # initialize the current enemy position
            self.enemy_position = np.array(
                enemy_position if enemy_position is not None else (0.0, 0.0), dtype=float
            )
            self.huey_girth = 67

        else:
            self.huey_position = init_values(bots, self.ARENA_WIDTH, is_pos=True, is_huey=True)
            self.huey_old_position = init_values(bots, self.ARENA_WIDTH, is_pos=True, is_huey=True)
            self.huey_orientation = init_values(bots, self.ARENA_WIDTH, is_pos=False, is_huey=True)
            self.enemy_position = init_values(bots, self.ARENA_WIDTH, is_pos=True, is_huey=False)
            if bots["huey"] and len(bots["huey"]) > 0:
                self.huey_girth = (
                    math.dist(bots["huey"].get("bbox")[1], bots["huey"].get("bbox")[0])
                ) / 2
            else:
                self.huey_girth = 67

        self.huey_old_speed = huey_old_speed
        self.huey_old_turn = huey_old_turn
        self.left = 0
        self.right = 0

        # initialize the enemy position array
        self.huey_pos_count = 1
        self.huey_previous_positions = []
        self.huey_previous_positions.append(self.huey_position)

        # initialize the enemy orientation array
        self.huey_previous_orientations = []
        self.huey_previous_orientations.append(self.huey_orientation)

        self.enemy_previous_positions = []
        self.enemy_previous_positions.append(self.enemy_position)

        # hit prediction bookkeeping
        self.huey_prev_hit_preds = [] # booleans for hit pred results
        self.huey_hit_pred = False
        self.huey_smooth_hit_pred = False

        self.huey_radius = None
        self.huey_heading = None
        self.huey_prev_radius = None
        self.huey_prev_heading = None

        # old time
        self.old_time = time.time()
        # delta time
        self.delta_t = 0.001

        # THIS WORKS IN TESTBOX
        self.turn_pid = PIDController(kp=0.008, ki=0.000, kd=0.0005, output_limits=(-1.0, 1.0))
        self.speed_pid = PIDController(kp=0.003, ki=0.000, kd=0.000, output_limits=(-1.0, 1.0))

        # Iter 1: Increase turn kp to account for not turning enough as we accelerate to robot
        # self.turn_pid = PIDController(kp=0.01, ki=0.000, kd=0.0005, output_limits=(-1.0, 1.0))
        # self.speed_pid = PIDController(kp=0.003, ki=0.000, kd=0.000, output_limits=(-1.0,1.0))

        # Iter 2: Turning derivative down to 0.003 for turn
        # self.turn_pid = PIDController(kp=0.008, ki=0.000, kd=0.0003, output_limits=(-1.0, 1.0))
        # self.speed_pid = PIDController(kp=0.003, ki=0.000, kd=0.000, output_limits=(-1.0,1.0))

        # Iter 3: Turning derivative down to 0.0015 for turn (no jitter, still over shooting a little)
        # self.turn_pid = PIDController(kp=0.008, ki=0.000, kd=0.00015, output_limits=(-1.0, 1.0))
        # self.speed_pid = PIDController(kp=0.003, ki=0.000, kd=0.000, output_limits=(-1.0,1.0))

        # Iter 4: Increasing proportional for turn
        # self.turn_pid = PIDController(kp=0.012, ki=0.000, kd=0.00015, output_limits=(-1.0, 1.0))
        # self.speed_pid = PIDController(kp=0.003, ki=0.000, kd=0.000, output_limits=(-1.0,1.0))

        # Iter 5: Decreasing derivative (see if it gets shaky)
        # self.turn_pid = PIDController(kp=0.012, ki=0.000, kd=0.00005, output_limits=(-1.0, 1.0))
        # self.speed_pid = PIDController(kp=0.003, ki=0.000, kd=0.000, output_limits=(-1.0,1.0))

        # Iter 6: Increasing derivative (got shakey)
        # self.turn_pid = PIDController(kp=0.012, ki=0.000, kd=0.0001, output_limits=(-1.0, 1.0))
        # self.speed_pid = PIDController(kp=0.003, ki=0.000, kd=0.000, output_limits=(-1.0,1.0))

        # Iter 7: Increasing deriative again
        # self.turn_pid = PIDController(kp=0.012, ki=0.000, kd=0.00015, output_limits=(-1.0, 1.0))
        # self.speed_pid = PIDController(kp=0.003, ki=0.000, kd=0.000, output_limits=(-1.0,1.0))

        # recovery
        self.recovering_until = 2.0
        self.recover_speed = 0.5
        self.recover_turn = 0.5
        self.is_recovering = is_recovering
        self.is_backing = False
        self.is_responsive = True

    # ----------------------------- HELPER METHODS -----------------------------

    def huey_move(self, speed: float, turn: float) -> dict[str:float]:
        """Moves Huey at the input speed with the input turn, clamped to +-1.

        Args:
            speed: How fast to move Huey forward (or backward, if negative)
            turn: How much to turn Huey (positive speeds up right motors and turns left, negative speeds up left motors and turns right)

        Returns:
            Dictionary with how much to move the right and left side of Huey, speed, and turn
        """
        speed = clamp(to_float(speed, 0.0), -1, 1)
        turn = clamp(to_float(turn, 0.0), -1, 1)

        left, right = mix_speed_turn(speed, turn)
        self.left, self.right = left, right
        return {"left": self.left, "right": self.right, "speed": speed, "turn": turn}

    def huey_enemy_radius(self):
        """Returns straight line distance between bot and enemy.
        
        Returns:
            Float of straight line distance between bot and enemy
        """
        self.huey_radius = np.linalg.norm(self.enemy_position - self.huey_position)
        return self.huey_radius

    def delta_radius(self):
        if self.huey_radius is None or self.huey_prev_radius is None:
            return 1 # since we multiply by None
        return self.huey_radius - self.huey_prev_radius

    def huey_enemy_heading(self):
        """Returns the difference in angle between the direction bot is facing and the line from bot to the enemy.
        
        Returns:
            Returns the difference in angle between the direction bot is facing and the line from bot to the enemy.
        """
        huey_radius = self.enemy_position - self.huey_position  # Vector between huey and enemy
        radians_orie = np.radians(self.huey_orientation)
        huey_orie_vector = np.array([np.cos(radians_orie), -1 * np.sin(radians_orie)])

        radius_norm = huey_radius / np.linalg.norm(huey_radius)
        orie_norm = huey_orie_vector / np.linalg.norm(huey_orie_vector)

        # Alternatively: Theta-only
        # orie_diff = np.rad2deg(np.arccos(orie_norm, radius_norm))
        dot_prod = np.dot(radius_norm, orie_norm)  # [-1,1]

        # return dot_product
        self.huey_heading = np.rad2deg(np.arccos(dot_prod))  # [0,180] deg
        return self.huey_heading 

    def delta_heading(self):
        if self.huey_heading is None or self.huey_prev_heading is None:
            return 1 # since we multiply by None
        return self.huey_heading - self.huey_prev_heading

    def hit_pred(self, thresholds: dict[str:float]) -> bool:
        # Skip first frame
        if self.huey_heading is not None:
            self.huey_prev_heading = self.huey_heading
        if self.huey_radius is not None:
            self.huey_prev_radius = self.huey_radius
            
        """Returns if a hit is expected in the near future.

        Args:
            thresholds: dict of thresholds for predicting hits

        Returns:
            bool: True if a hit is expected and false otherwise
        """
        rad_score = self.huey_enemy_radius() / 990  # Distance normalized (0 to 1)
        heading_score = self.huey_enemy_heading() / 180  # Heading normalized (0 to 1)
        

        # Additional Potential Features
        delta_rad_score = abs(self.delta_radius())/990
        delta_heading_score = abs(self.delta_heading())/180

        hit_loss_score = rad_score * heading_score * delta_rad_score * delta_heading_score

        self.huey_hit_pred = (
            (rad_score < thresholds["rad"])
            and (heading_score < thresholds["head"])
            and (hit_loss_score < thresholds["loss"])
            and not self.is_recovering # Probably not important
            and not self.is_backing # Probably not important
            and self.is_responsive # Importat (checks if we have 0 movement meaning we're off screen)
        )
        logger.debug("RESPONSESIVE::::::: " + str(self.is_responsive))


        # Wholistic
        # self.huey_smooth_hit_pred = np.all(self.huey_prev_hit_preds)

        # Extended window, HIT_PRED_MIN Trues
        self.huey_smooth_hit_pred = np.sum(self.huey_prev_hit_preds) >= self.HIT_PRED_MIN

        return self.huey_smooth_hit_pred
        

    def recovery_sequence(self) -> None:
        """Hard coded function to move Huey backwards, forward, left, then right for a ranodmly generated amount of time."""
        self.recovery_step += 1
        duration = random.uniform(0.35, 0.6)
        self.recovering_until = time.time() + duration
        self.recover_speed = self.RECOVERY_SPEED_VALUES[self.recovery_step % 4]
        self.recover_turn = self.RECOVERY_TURN_VALUES[self.recovery_step % 4]

    def check_previous_position_and_orientation(self, can_recover: bool = True) -> bool:
        """Guard for going into recovery mode. Will return true if bot should go into recovery mode, false if it should not.

        Args:
            can_recover: global config var. boolean representing whether we are allowing bot to go into recovery mode.

        Returns:
            bool: True if bot should go into recovery mode, false if it should not

        """
        if not can_recover:
            self.is_recovering = False
            self.is_backing = False
            self.moving_forward = 0
            return False

        counter_pos = 0
        x_curr, y_curr = self.huey_position
        x_prev, y_prev = self.huey_previous_positions[-2]

        self.is_responsive = not (x_curr == x_prev and y_curr == y_prev)

        for prev_pos in self.huey_previous_positions:
            if math.sqrt((x_curr - prev_pos[0]) ** 2 + (y_curr - prev_pos[1]) ** 2) < Ram.TOLERANCE:
                counter_pos += 1

        

        # for prev_orientation in self.huey_previous_orientations:
        #     # TODO: optional to consider orientation
        #     if abs(prev_orientation - self.huey_orientation) < Ram.TOLERANCE * 0.5:
        #         counter_orientation += 1

        logger.debug(f"👨‍🔧👨‍🔧👨‍🔧 counter pos: {counter_pos}")

        if counter_pos >= self.BACK_UP_THRESHOLD:
            self.is_recovering = True
            self.is_backing = False
            return True
        self.is_recovering = False
        self.is_backing = False
        return False

    def check_arena_edge(self, can_recover: bool = True) -> int:
        """Logic for when bot is not moving.

        Keeps track of how long bot has been still. Once threshhold has been reached (and bot is close to wall),
        direction of movement is indicated (0 is sent by default).

        Args:
            can_recover: global config var. boolean representing whether we are allowing bot to go into recovery mode.

        Returns:
            int: 1 = forward, -1 = back up, 0 = no wall escape
        """
        if not can_recover:
            self.is_recovering = False
            self.is_backing = False
            self.moving_forward = 0
            return 0
        counter_pos = 0
        counter_orientation = 0
        x_curr, y_curr = self.huey_position

        for prev_pos in self.huey_previous_positions:
            if x_curr == prev_pos[0] and y_curr == prev_pos[1]:
                counter_pos += 1

        for prev_orientation in self.huey_previous_orientations:
            if prev_orientation == self.huey_orientation:
                counter_orientation += 1

        # logger.debug(f"💅POPOS:💅 {self.huey_position}")
        # logger.debug(f"🛸ORORIE:🛸 {self.huey_orientation}")
        # logger.debug(f"🦒🦒🦒GIRTH {self.huey_girth}")
        # logger.debug(f"🇦🇮COUNTER POS {counter_pos}")
        # logger.debug(f"😹COUNTER EDGE {counter_orientation}")

        self.reverse = 1

        if (
            counter_pos < self.BACK_UP_THRESHOLD
            and counter_pos >= self.EDGE_THRESHOLD * 2
            and counter_orientation < self.BACK_UP_THRESHOLD
            and counter_orientation >= self.EDGE_THRESHOLD * 2
        ):
            self.reverse = -1

        if (
            counter_pos < self.BACK_UP_THRESHOLD
            and counter_pos >= self.EDGE_THRESHOLD
            and counter_orientation < self.BACK_UP_THRESHOLD
            and counter_orientation >= self.EDGE_THRESHOLD
        ):
            # Huey against left wall
            if self.huey_position[0] < self.huey_girth:
                self.against_wall = "LEFT"
                if 0 <= self.huey_orientation < 45 or 315 < self.huey_orientation <= 359:
                    # logger.debug("👿 AGAINST A LEFT WALL, FORWARD 👿")
                    self.moving_forward = 1 * self.reverse
                    return 1 * self.reverse
                else:
                    # logger.debug("👼 AGAINST A LEFT WALL, BACK 👼")
                    self.moving_forward = -1 * self.reverse
                    return -1 * self.reverse

            # Huey against right wall
            elif self.huey_position[0] > 700 - self.huey_girth:
                self.against_wall = "RIGHT"
                if 135 < self.huey_orientation <= 225:
                    # logger.debug("🦋 AGAINST A RIGHT WALL, FORWARD 🦋")
                    self.moving_forward = 1 * self.reverse
                    return 1 * self.reverse
                else:
                    # logger.debug("🐛 AGAINST A RIGHT WALL, BACK 🐛")
                    self.moving_forward = -1 * self.reverse
                    return -1 * self.reverse

            # Huey against top wall
            elif self.huey_position[1] < self.huey_girth:
                self.against_wall = "TOP"
                if 225 < self.huey_orientation <= 315:
                    # logger.debug("🌝 AGAINST A TOP WALL, FORWARD 🌝")
                    self.moving_forward = 1 * self.reverse
                    return 1 * self.reverse
                else:
                    # logger.debug("🌚 AGAINST A TOP WALL, BACK 🌚")
                    self.moving_forward = -1 * self.reverse
                    return -1 * self.reverse

            # Huey against bottom wall
            elif self.huey_position[1] > 700 - self.huey_girth:
                self.against_wall = "BOTTOM"
                if 45 < self.huey_orientation <= 135:
                    # logger.debug("🦐 AGAINST A BOTTOM WALL, FORWARD 🦐")
                    self.moving_forward = 1 * self.reverse
                    return 1 * self.reverse
                else:
                    # logger.debug("🍤 AGAINST A BOTTOM WALL, BACK 🍤")
                    self.moving_forward = -1 * self.reverse
                    return -1 * self.reverse

            self.moving_forward = 0
            # logger.debug("NO BACKY FORY💀💀💀")
            return 0
        return 0

    def predict_desired_turn_and_speed(self) -> tuple[float, float]:
        """Calculates the desired orientation angle of the bot relative to the enemy based on prediction. The positive direction is counterclockwise.

        Precondition: our_position & enemy_position

        Returns:
            (float, float): (0,0) if enemy is very close to bot and a tuple of (error_angle, distance) otherwise, where error_angle represents the angle to turn to hit enemy and distance is the distance from the bot to the enemy.
        """
        check_wall(self.enemy_position)
        enemy_future_position = self.enemy_position

        huey_position_copy = np.copy(self.huey_position)
        if np.linalg.norm(self.enemy_position - huey_position_copy) < Ram.DANGER_ZONE:
            enemy_future_position = self.enemy_position
            if np.array_equal(self.enemy_position, huey_position_copy):
                return (0, 0)

        if np.array_equal(huey_position_copy, enemy_future_position):
            return (0, 0)

        # return the angle in degrees
        huey_orientation_rad = np.radians(self.huey_orientation)
        orientation = np.array([math.cos(huey_orientation_rad), math.sin(huey_orientation_rad)])
        enemy_future_position = invert_y(enemy_future_position)
        huey_position_invert = invert_y(huey_position_copy)
        direction = enemy_future_position - huey_position_invert

        # calculate the angle between the bot and the enemy
        ratio = np.dot(direction, orientation) / (
            np.linalg.norm(direction) * np.linalg.norm(orientation)
        )
        ratio = clamp(ratio, -1, 1)
        angle = np.degrees(np.arccos(ratio))
        sign = np.sign(np.cross(orientation, direction))

        # Raw errors
        error_angle = angle * sign
        distance = np.linalg.norm(direction)

        return error_angle, distance

    def ram_ram(
        self,
        bots: dict[str, any] | None = None,
        can_recover: bool = True,
        fps: int = 120,
        key: int | None = None,
    ) -> dict[str, float]:
        """Main method for the ram ram algorithm. This direct bot to turn to face the enemy and charge towards it (with edge cases considered).

        Args:
            bots: dict[str, any] representing the data for our bot and the enemy
            can_recover: boolean (from global var) to indicate whether bot can recover
            fps: number of frames per second of the camera (sets history size for recovery)
            key: integer representing the ascii value of a key pressed (r to clear the orientation history AKA resets recovery)

        Returns:
            dictionary of floats representing left speed, right speed, speed, and turn
        """
        if self.is_recovering or self.is_backing:
            self.HISTORY_BUFFER = fps / 2
        else:
            self.HISTORY_BUFFER = fps * 2
        self.BACK_UP_THRESHOLD = 0.75 * self.HISTORY_BUFFER
        self.EDGE_THRESHOLD = 0.25 * self.HISTORY_BUFFER

        if key == ord("r"):  # Press r on keyboard to exit
            logger.info("Recovery key r pressed.")
            self.huey_previous_positions = []
            self.huey_previous_orientations = []
            self.huey_previous_positions.append(self.huey_position)
            self.huey_previous_orientations.append(self.huey_orientation)

        # Changed from 5 to 1, TODO: recovery values need adjusted
        if self.huey_pos_count % 1 == 0:
            self.huey_previous_positions.append(self.huey_position)
            self.huey_previous_orientations.append(self.huey_orientation)

        # Update hit_pred backlog
        self.huey_prev_hit_preds.append(self.huey_hit_pred)

        # Update current Huey hit prediction
        self.hit_pred(self.HIT_THRESHOLDS)

        # logger.debug(f'🥶🥶🥶 Huey Pos Count: {self.huey_pos_count}')
        self.huey_pos_count += 1

        # Save Huey's last 10 positions
        if len(self.huey_previous_positions) > self.HISTORY_BUFFER:
            self.huey_previous_positions = self.huey_previous_positions[
                int(len(self.huey_previous_positions) - self.HISTORY_BUFFER) :
            ]

        if len(self.huey_previous_orientations) > self.HISTORY_BUFFER:
            self.huey_previous_orientations = self.huey_previous_orientations[
                int(len(self.huey_previous_orientations) - self.HISTORY_BUFFER) :
            ]

        # If the array for enemy_previous_positions is full, then pop the first one
        self.enemy_previous_positions.append(self.enemy_position)

        if len(self.enemy_previous_positions) > self.HISTORY_BUFFER:
            self.enemy_previous_positions = self.enemy_previous_positions[
                int(len(self.enemy_previous_positions) - self.HISTORY_BUFFER) :
            ]

        if len(self.huey_prev_hit_preds) > self.HIT_PRED_BUFFER:
            self.huey_prev_hit_preds = self.huey_prev_hit_preds[int(
                len(self.huey_prev_hit_preds)-self.HIT_PRED_BUFFER):]
            logger.info(f"huey_prev_hit: {self.huey_prev_hit_preds}")

        if bots and bots["huey"] and len(bots["huey"]) > 0:
            self.huey_position = np.array(bots["huey"].get("center"))
            self.huey_previous_positions.append(self.huey_position)

            if bots["huey"].get("orientation") is not None:
                self.huey_orientation = bots["huey"].get("orientation")
                self.huey_previous_orientations.append(self.huey_orientation)
            else:
                self.huey_previous_orientations.append(self.huey_previous_orientations[-1])
        else:
            self.huey_previous_positions.append(self.huey_previous_positions[-1])

        if time.time() < self.recovering_until:
            # logger.info("Recovering...")
            return self.huey_move(self.recover_speed, self.recover_turn)
        else:
            self.recovering_until = 0

        # logger.debug(f"💅POPOS:💅 {self.huey_position}")
        # logger.debug(f"🛸ORORIE:🛸 {self.huey_orientation}")
        # logger.debug(f"🦒🦒🦒GIRTH {self.huey_girth}")

        backup = self.check_arena_edge(can_recover)
        if backup == 1:
            self.is_backing = True
            self.is_recovering = False
            return self.huey_move(self.FORWARD_SPEED, self.FORWARD_TURN)
        elif backup == -1:
            self.is_backing = True
            self.is_recovering = False
            return self.huey_move(self.BACK_UP_SPEED, self.BACK_UP_TURN)
        self.is_backing = False
        if self.check_previous_position_and_orientation(can_recover):
            # logger.debug("Start 🍀SPORADIH🍀🍀🍀")
            self.recovery_sequence()  # SEQUENCE
            return self.huey_move(self.recover_speed, self.recover_turn)
        else:
            self.recovery_step = 0

        if bots and bots["huey"] and len(bots["huey"]) > 0:
            self.huey_girth = (
                math.dist(bots["huey"].get("bbox")[1], bots["huey"].get("bbox")[0])
            ) / 2

            self.delta_t = time.perf_counter() - self.old_time
            self.old_time = time.perf_counter()
        else:
            # logger.debug("Prev pos appended.")
            return self.huey_move(self.huey_old_speed, self.huey_old_turn)

        if bots["enemy"]:
            self.enemy_position = np.array(bots["enemy"]["center"])
            error_angle, distance = self.predict_desired_turn_and_speed()

            if self.USE_PID and self.delta_t > 0:
                # 1. Calculate Turn using PID
                turn = self.turn_pid.update(error_angle, self.delta_t)

                # 2. Calculate Base Speed using PID
                ramming_distance = distance + 100  # 100 pixels is the "overshoot"
                base_speed = self.speed_pid.update(ramming_distance, self.delta_t)

                # 3. Angle Attenuation (The "Weapon First" logic)
                clamped_angle = clamp(error_angle, -90, 90)
                angle_rad = math.radians(clamped_angle)

                # Using cosine gives a smooth curve. Squaring it makes the drop-off
                # sharper, heavily penalizing driving when not perfectly aligned.
                alignment_factor = math.cos(angle_rad) ** 2

                # Final speed is the PID speed scaled by how well we are aimed
                speed = base_speed * alignment_factor

            else:
                # Fallback if PID is off
                turn = clamp(error_angle * (Ram.MAX_TURN / 180.0), -1, 1)
                speed = 1 - (abs(error_angle) * (Ram.MAX_SPEED / 180.0))
                speed = clamp(speed, -1, 1)

            self.huey_old_turn, self.huey_old_speed = turn, speed
            return self.huey_move(speed, turn)

        else:
            # enemy bot not detected, previous position appended
            self.enemy_previous_positions.append(self.enemy_previous_positions[-1])
            self.enemy_position = self.enemy_previous_positions[-1]

            error_angle, distance = self.predict_desired_turn_and_speed()

            if self.USE_PID and self.delta_t > 0:
                turn = self.turn_pid.update(error_angle, self.delta_t)
                base_speed = self.speed_pid.update(distance + 100, self.delta_t)
                alignment_factor = math.cos(math.radians(clamp(error_angle, -90, 90))) ** 2
                speed = base_speed * alignment_factor
            else:
                turn = clamp(error_angle * (Ram.MAX_TURN / 180.0), -1, 1)
                speed = clamp(1 - (abs(error_angle) * (Ram.MAX_SPEED / 180.0)), -1, 1)

            self.huey_old_turn, self.huey_old_speed = turn, speed
            return self.huey_move(speed, turn)
