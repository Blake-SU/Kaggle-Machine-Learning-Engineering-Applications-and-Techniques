import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from ..data import TARGETS
from .design import build
from .equipment import fit_equipment
from .fan import predict_fan
from .heating import heating_outputs, log_heat, predict_heat
from .ordinal import fit_runtime
from .phase import calibrate
from .physics import estimate_gains, identify
from .regimes import dynamic_model, static_model
from .room import fit_control
from .signals import summarize_runtime
from .tensor import fit_tensor, heat_from_tensor, logistic_heat

ROOM_STEP = 0.166666666666667


def fit_initial(train, test, equipment):
    groups, names = build(train, test, tensor=True)
    initial = fit_tensor(groups)
    print("線性冷暖氣基礎係數完成。", flush=True)
    grouped = fit_tensor(groups, equipment=equipment)
    gear_heat = heat_from_tensor(groups, grouped, len(test))
    sqrt_heat = heat_from_tensor(
        groups, fit_tensor(groups, square_root=True), len(test), square_root=True
    )
    logistic = logistic_heat(groups, initial, len(test))
    return initial, grouped, names, gear_heat, sqrt_heat, logistic


def fit_distributions(train, test, equipment, initial, grouped, names, thermal, weather, gains):

    def cold(**options):
        return fit_runtime(train, test, initial, names, **options)

    def hot(**options):
        return fit_runtime(train, test, grouped, names, gains=gains, **options)

    models = dict(
        moisture=cold(),
        thermal_cool=cold(thermal=thermal),
        thermal_heat=hot(thermal=thermal),
        weather_heat=hot(thermal=weather, loss="brier"),
        spline_cool=cold(thermal=thermal, loss="brier", spline=True),
    )
    torch.cuda.empty_cache()
    return summarize_runtime(train, test, equipment, **models)


def final_room(train, test, initial, names, extended, signals):
    dynamic = dynamic_model(train, test, initial)
    gain = static_model(train, test, solar=True, extended=True, gain=True)
    first = fit_control(train, test, initial, names, dynamic, gain, signals)
    second = fit_control(train, test, initial, names, dynamic, extended, signals)
    raw = calibrate(train, test, first, second)
    return np.rint(raw / ROOM_STEP) * ROOM_STEP


def train_predict(train, test):
    with threadpool_limits(limits=4):
        print("線性模型開始估計設備及熱平衡參數。", flush=True)
        equipment = fit_equipment(train, test)
        gains = estimate_gains(train)
        thermal = identify(train)
        schedule = identify(train, schedule_gains=True)
        weather = identify(train, weather_heating=True)
        initial, grouped, names, gear_heat, sqrt_heat, logistic = fit_initial(train, test, equipment)

        print("線性模型開始估計暖氣所需的室溫。", flush=True)
        extended = static_model(train, test, extended=True)
        solar = static_model(train, test, solar=True)
        intermediate = fit_control(train, test, initial, names, solar, extended)
        print("線性模型開始擬合暖氣運轉時間。", flush=True)
        log_pred = log_heat(
            gear_heat,
            sqrt_heat,
            predict_heat(train, test),
            predict_heat(train, test, gains=gains),
            predict_heat(train, test, room=intermediate),
            logistic,
        )
        basic_heat, schedule_heat, weather_heat = [
            predict_heat(train, test, gains=gains, thermal=model)
            for model in (thermal, schedule, weather)
        ]
        runtime = fit_distributions(
            train, test, equipment, initial, grouped, names, thermal, weather, gains
        )
        fan_heat, heating = heating_outputs(
            basic_heat,
            schedule_heat,
            weather_heat,
            runtime.thermal_heating,
            runtime.weather_heating,
            log_pred,
        )
        print("線性模型開始擬合風扇。", flush=True)
        fan = predict_fan(train, test, equipment, runtime.fan_cooling, fan_heat, runtime.fan)
        print("線性模型開始擬合最終室溫。", flush=True)
        room = final_room(train, test, initial, names, extended, runtime.room)
        return pd.DataFrame(
            dict(zip(TARGETS, [room, runtime.cooling, heating, np.rint(fan * 4) / 4], strict=True))
        )
