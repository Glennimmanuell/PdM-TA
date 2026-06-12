#!/usr/bin/python3
import sys
import time
import joblib
import json
import paho.mqtt.client as mqtt
import numpy as np

sys.path.append(
    "/var/snap/rexroth-ide/common/solutions/activeConfiguration/scripts/libraries"
)

from ctrlxdatalayer.system import System
from ctrlxdatalayer.variant import Result

MODEL_PATH = "/var/snap/rexroth-ide/common/solutions/activeConfiguration/mlp_model.joblib"
SCALER_PATH = "/var/snap/rexroth-ide/common/solutions/activeConfiguration/mlp_scaler.joblib"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
print("[INFO] MLP RUL model loaded")

MQTT_BROKER = "localhost"
MQTT_PORT = 1884
MQTT_CLIENT_ID = "ctrlx_rul_publisher"

mqtt_client = mqtt.Client(client_id=MQTT_CLIENT_ID)
mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
mqtt_client.loop_start()
print("[INFO] Connected to MQTT Broker")

def publish(topic, value):
    try:
        mqtt_client.publish(topic, value)
    except Exception as e:
        print("[MQTT ERROR]", e)

NODE_TEMPERATURE = (
    "fieldbuses/ethercat/master/instances/"
    "ethercatmaster/realtime_data/input/data/"
    "XI342204/Channel_1.Value"
)

NODE_SPEED = (
    "fieldbuses/modbustcp/client/realtime_data/input/data/"
    "EFC 3610/Speed/value1"
)

NODE_FREQUENCY = (
    "fieldbuses/modbustcp/client/realtime_data/input/data/"
    "EFC 3610/Frequency/value1"
)

NODE_DC_BUS = (
    "fieldbuses/modbustcp/client/realtime_data/input/data/"
    "EFC 3610/DC Bus Voltage/value1"
)

NODE_OUTPUT_VOLTAGE = (
    "fieldbuses/modbustcp/client/realtime_data/input/data/"
    "EFC 3610/Output Voltage/value1"
)

NODE_OUTPUT_CURRENT = (
    "fieldbuses/modbustcp/client/realtime_data/input/data/"
    "EFC 3610/Output Current/value1"
)

NODE_HIGH_RES_CURRENT = (
    "fieldbuses/modbustcp/client/realtime_data/input/data/"
    "EFC 3610/High Resolution Output Current/value1"
)

system = System("")
system.start(False)

factory = system.factory()
client = factory.create_client("ipc://")

print("[INFO] Connected to ctrlX Data Layer")

def read_float(node: str) -> float:
    result, var = client.read_sync(node)
    if result != Result.OK:
        raise RuntimeError(f"Read failed: {node} - Code: {result}")
    return var.get_float64()

try:
    while True:
        raw_temperature = read_float(NODE_TEMPERATURE)
        temperature = (raw_temperature / 32767.0) * 150.0

        speed = read_float(NODE_SPEED)

        frequency_raw = read_float(NODE_FREQUENCY)
        frequency = frequency_raw / 100.0

        dc_bus_voltage = read_float(NODE_DC_BUS)
        output_voltage = read_float(NODE_OUTPUT_VOLTAGE)
        output_current = read_float(NODE_OUTPUT_CURRENT)
        high_res_current = read_float(NODE_HIGH_RES_CURRENT)

        fault_detected = (
            speed <= 1
            and output_voltage <= 10
            and high_res_current > 200
            and output_current > 20
        )

        load_index = output_current / (speed + 1)
        power = output_current * output_voltage
        thermal_load = temperature * output_current

        print("\n" + "=" * 50)

        print(f"DC Bus Voltage  : {dc_bus_voltage:.2f} V")
        print(f"Frequency       : {frequency:.2f} Hz")
        print(f"HighRes Current : {high_res_current:.2f}")
        print(f"Output Current  : {output_current:.2f} A")
        print(f"Output Voltage  : {output_voltage:.2f} V")
        print(f"Speed           : {speed:.2f} rpm")
        print(f"Temperature     : {temperature:.2f} °C")

        print("-" * 50)

        print(f"Load Index      : {load_index:.4f}")
        print(f"Power           : {power:.2f}")
        print(f"Thermal Load    : {thermal_load:.2f}")

        print("-" * 50)

        if fault_detected:
            predicted_rul = 0
            print("FAULT DETECTED")
            print("Predicted RUL   : 0 hours")
        else:
            X = np.array([[
                dc_bus_voltage,
                frequency,
                high_res_current,
                output_current,
                output_voltage,
                speed,
                temperature,
                load_index,
                power,
                thermal_load
            ]])

            X_scaled = scaler.transform(X)
            predicted_rul = model.predict(X_scaled)[0]

            predicted_rul = max(0, min(predicted_rul, 22000))

            print(f"Predicted RUL   : {predicted_rul:.2f} hours")

        print("=" * 50)

        publish("machine/efc3610/sensor/temperature", temperature)
        publish("machine/efc3610/sensor/speed", speed)
        publish("machine/efc3610/sensor/frequency", frequency)
        publish("machine/efc3610/sensor/dc_bus_voltage", dc_bus_voltage)
        publish("machine/efc3610/sensor/output_voltage", output_voltage)
        publish("machine/efc3610/sensor/output_current", output_current)
        publish("machine/efc3610/sensor/high_res_current", high_res_current)

        publish("machine/efc3610/feature/load_index", load_index)
        publish("machine/efc3610/feature/power", power)
        publish("machine/efc3610/feature/thermal_load", thermal_load)

        publish("machine/efc3610/status/fault", int(fault_detected))
        publish("machine/efc3610/prediction/rul", predicted_rul)

        payload = {
            "temperature": temperature,
            "speed": speed,
            "frequency": frequency,
            "dc_bus_voltage": dc_bus_voltage,
            "output_voltage": output_voltage,
            "output_current": output_current,
            "high_res_current": high_res_current,
            "load_index": load_index,
            "power": power,
            "thermal_load": thermal_load,
            "fault": fault_detected,
            "rul": float(predicted_rul)
        }

        mqtt_client.publish("machine/efc3610/telemetry", json.dumps(payload))

        time.sleep(1)

except KeyboardInterrupt:
    print("\n[INFO] Stopped by user")

except Exception as e:
    print("[ERROR]", e)

finally:
    try:
        client.close()
    except:
        pass

    system.stop(True)
    system.close()
    mqtt_client.disconnect()

    print("[INFO] Data Layer client closed")
