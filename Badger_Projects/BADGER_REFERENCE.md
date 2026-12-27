# Badger and Sensor Stick reference

Consult this local reference and the existing examples before looking online for
Badger projects. Check current documentation when a needed detail is missing,
the installed firmware differs, or an API does not work as expected.

## Local Badgeware API documentation

The [Badgeware API documentation](badgeware-docs/api/) is a local snapshot of
[pimoroni/badgeware-docs](https://github.com/pimoroni/badgeware-docs/tree/main/api),
revision `1fb181c89bfa10ccd64d06d69e54deb28bc5a8c5`, retrieved 2026-12-26.
It includes the API files and their asset, not the entire upstream repository.
Consult it for Badgeware APIs; it does not establish which sensor drivers are
installed or whether the documentation matches the Badger's firmware.
The upstream [MIT license](badgeware-docs/LICENSE) is included.

## Hardware and runtime

- Target requested: Pimoroni Badger 2350 (RP2350) with a Pimoroni PIM745 Sensor
  Stick, using MicroPython.
- The previous script was written for Badgeware. It assumes Badgeware provides
  `screen`, `font`, `badge`, `color`, and `FULL_UPDATE` when the app runs.
- The earlier development conversation identified the Sensor Stick components
  as BME280 (temperature, pressure, humidity), LTR559 (light, proximity), and
  LSM6DS3 (accelerometer, gyroscope).
- The earlier guidance recommended connecting the stick to the Badger's Qw/ST
  connector with a Qw/ST, Qwiic, or STEMMA QT cable. The actual connection,
  installed Badgeware version, and available drivers have not been confirmed.
- These scripts have not been verified on the user's hardware. Do not assume a
  desktop Python environment provides the Badger firmware modules or globals.

## Local project layout

- Place projects under `Badger_Projects/<project_name>/`, with the application
  script named `__init__.py`.
- The user will add the PNG image to the project folder manually. Its filename,
  dimensions, and format requirements have not been established here.
- Earlier Badgeware guidance suggested copying an app folder to `apps/` on the
  Badger and launching it from the badge menu. Confirm this against the
  installed firmware if deployment differs.

## Existing examples

- [Pimoroni firmware apps](examples/pimoroni-badger2350/firmware/apps/):
  local copies of the apps and their assets from
  [pimoroni/badger2350](https://github.com/pimoroni/badger2350/tree/main/firmware/apps),
  revision `7f2fa36732eb8160ec91c8499afbb0935dff63ec`, retrieved 2026-12-26.
  Consult these when creating Badger scripts, while checking for compatibility
  with the installed firmware. The upstream
  [MIT license](examples/pimoroni-badger2350/LICENSE) is included.
- [Sensor reader app](Sensor_reader/__init__.py): displays temperature,
  humidity, pressure, and light with sparklines of their last 50 valid readings,
  held in memory while the app runs. Proximity, accelerometer, and gyro display
  code is commented out. It refreshes every 10 seconds.
- [Original sensor reader](../Badger_Sensor_reader.py): includes the active
  accelerometer and gyro code for reference.

## APIs used by the examples

These are the calls and assumptions in the local scripts, not a complete API
reference or a guarantee for every firmware version.

```python
from machine import I2C
from breakout_bme280 import BreakoutBME280
from breakout_ltr559 import BreakoutLTR559

i2c = I2C()
bme = BreakoutBME280(i2c)
light_sensor = BreakoutLTR559(i2c)

temperature, pressure, humidity = bme.read()
light = light_sensor.get_reading()
if light is not None:
    lux = light[BreakoutLTR559.LUX]
    proximity = light[BreakoutLTR559.PROXIMITY]
```

The script displays temperature as Celsius, humidity as percent, and pressure
divided by 100 as hPa. It waits one second after initializing the light sensor
and handles a `None` light reading by displaying a waiting message.

The original motion example uses `from lsm6ds3 import LSM6DS3`,
`LSM6DS3(i2c)`, and `motion_sensor.get_readings()` unpacked as
`ax, ay, az, gx, gy, gz`. Its measurements and units have not been verified on
the device.

For the display, the app selects `screen.font = font.nope` and
`badge.mode(FULL_UPDATE)`, then clears the screen with a white pen, draws black
text with `screen.text(text, x, y)`, draws trend lines, and calls
`badge.update()`. The script itself does not implement a HOME button handler.

## Further references

The earlier development conversation cited the
[Badgeware app guide](https://badgewa.re/docs/introduction/your-first-app.md)
and [Badger firmware releases](https://github.com/pimoroni/badger2350/releases/latest).
These links and the installed firmware should be checked when current details
are needed. Back up the Badger's files before updating its firmware. - Never update firmware without the user's explicit confirmation.
