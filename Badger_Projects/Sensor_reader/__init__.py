import time
from machine import I2C
from breakout_bme280 import BreakoutBME280
from breakout_ltr559 import BreakoutLTR559
# from lsm6ds3 import LSM6DS3

REFRESH_SECONDS = 300
HISTORY_SIZE = 50


def save_reading(history, value):
    history.append(value)
    if len(history) > HISTORY_SIZE:
        history.pop(0)


def draw_sparkline(history, x, y, width, height):
    if not history:
        return

    lowest = min(history)
    highest = max(history)
    previous = None

    for index, value in enumerate(history):
        point_x = x + width - 1 - (
            (len(history) - 1 - index) * (width - 1) // (HISTORY_SIZE - 1)
        )
        if highest == lowest:
            point_y = y + (height - 1) // 2
        else:
            point_y = y + height - 1 - int(
                (value - lowest) * (height - 1) / (highest - lowest)
            )

        if previous is None:
            screen.rectangle(point_x, point_y, 1, 1)
        else:
            screen.line(previous[0], previous[1], point_x, point_y)
        previous = (point_x, point_y)


i2c = I2C()
bme = BreakoutBME280(i2c)
light_sensor = BreakoutLTR559(i2c)
# motion_sensor = LSM6DS3(i2c)

screen.font = font.nope
badge.mode(FULL_UPDATE)

temperature_history = []
humidity_history = []
pressure_history = []
light_history = []

# Allow the light sensor to start collecting data.
time.sleep(1)

while True:
    temperature, pressure, humidity = bme.read()
    light = light_sensor.get_reading()
    # ax, ay, az, gx, gy, gz = motion_sensor.get_readings()

    pressure_hpa = pressure / 100
    save_reading(temperature_history, temperature)
    save_reading(humidity_history, humidity)
    save_reading(pressure_history, pressure_hpa)
    if light is not None:
        save_reading(light_history, light[BreakoutLTR559.LUX])

    screen.pen = color.white
    screen.clear()
    screen.pen = color.black

    screen.text("SENSOR STICK", 8, 5)
    if light is None:
        light_text = "Light: waiting"
        # screen.text("Proximity: waiting", 8, 97)
    else:
        light_text = "Light: {:.1f} lux".format(light[BreakoutLTR559.LUX])
        # screen.text("Proximity: {}".format(light[BreakoutLTR559.PROXIMITY]), 8, 97)

    rows = (
        ("Temperature: {:.1f} C".format(temperature), temperature_history),
        ("Humidity: {:.1f} %".format(humidity), humidity_history),
        ("Pressure: {:.1f} hPa".format(pressure_hpa), pressure_history),
        (light_text, light_history),
    )
    graph_x = 16 + max(screen.measure_text(text)[0] for text, _ in rows)
    graph_width = screen.width - graph_x - 8
    row_height = (screen.height - 26) // 4
    for index, (text, history) in enumerate(rows):
        row_y = 22 + index * row_height
        text_height = screen.measure_text(text)[1]
        screen.text(text, 8, row_y + (row_height - text_height) // 2)
        draw_sparkline(history, graph_x, row_y + 4, graph_width, row_height - 8)

    # screen.text("Accel: {} {} {}".format(ax, ay, az), 8, 115)
    # screen.text("Gyro: {} {} {}".format(gx, gy, gz), 8, 133)

    badge.update()
    time.sleep(REFRESH_SECONDS)
