import time
from machine import I2C
from breakout_bme280 import BreakoutBME280
from breakout_ltr559 import BreakoutLTR559
from lsm6ds3 import LSM6DS3

REFRESH_SECONDS = 10

i2c = I2C()
bme = BreakoutBME280(i2c)
light_sensor = BreakoutLTR559(i2c)
motion_sensor = LSM6DS3(i2c)

screen.font = font.nope
badge.mode(FULL_UPDATE)

# Allow the light and motion sensors to start collecting data.
time.sleep(1)

while True:
    temperature, pressure, humidity = bme.read()
    light = light_sensor.get_reading()
    ax, ay, az, gx, gy, gz = motion_sensor.get_readings()

    screen.pen = color.white
    screen.clear()
    screen.pen = color.black

    screen.text("SENSOR STICK", 8, 5)
    screen.text("Temperature: {:.1f} C".format(temperature), 8, 25)
    screen.text("Humidity: {:.1f} %".format(humidity), 8, 43)
    screen.text("Pressure: {:.1f} hPa".format(pressure / 100), 8, 61)

    if light is None:
        screen.text("Light: waiting for reading", 8, 79)
        screen.text("Proximity: waiting", 8, 97)
    else:
        screen.text(
            "Light: {:.1f} lux".format(light[BreakoutLTR559.LUX]),
            8, 79
        )
        screen.text(
            "Proximity: {}".format(light[BreakoutLTR559.PROXIMITY]),
            8, 97
        )

    screen.text("Accel: {} {} {}".format(ax, ay, az), 8, 115)
    screen.text("Gyro: {} {} {}".format(gx, gy, gz), 8, 133)
    screen.text("HOME: menu", 8, 155)

    badge.update()
    time.sleep(REFRESH_SECONDS)