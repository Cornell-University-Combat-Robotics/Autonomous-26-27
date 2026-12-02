"""Drives the turn channel through a fixed back-and-forth sequence to test the transmitter link."""

import time

from motors import Motor
from serial_conn import OurSerial

# review if we actually need these ^^^ #

ser = OurSerial()

speed = Motor(ser, speed=0, channel=1)
turn = Motor(ser, speed=0, channel=3)

turn.move(speed=-0.8)
time.sleep(1.7)
turn.move(speed=0.8)
time.sleep(.2)
turn.move(speed=-0.15)
time.sleep(.1)
turn.move(speed=0.15)
time.sleep(.1)
turn.move(speed=0.25)
time.sleep(.2)
turn.move(speed=0.5)
time.sleep(1.7)
print("doing speed")


speed.move(speed=-1)
time.sleep(1.7)
speed.move(speed=-0.3)
time.sleep(.2)
speed.move(speed=-0.15)
time.sleep(.1)
speed.move(speed=0.15)
time.sleep(.1)
speed.move(speed=0.5)
time.sleep(.2)
speed.move(speed=1)

time.sleep(1.7)

print("done")

turn.stop()
speed.stop()

ser.cleanup()
