import numpy as np
import pandas as pd

from ..data import RAW, TARGETS
from ..distribution import quarter_median
from ..periodic import calendar_features
from ..thermal import INPUTS
from .base import COOLING, FAN, combine_features, equal_households, runtime_points, survival_heads
from .context import hysteresis, observation_features, schedule_features
from .fan import fan_design
from .heating import heating_features, heating_point, predict_heating
from .quantile import paired_quantiles
from .room import predict_room, room_design, room_point


def fan_weights(train):
    age = (train.timestamp.max() - train.timestamp).dt.total_seconds().to_numpy() / 86400
    weights = 2 ** (-age / 30)
    weights /= pd.Series(weights).groupby(train.household_id).transform("mean").to_numpy()
    return weights


def predict_fan(train, x, observations):
    y = train.fan_energy.to_numpy()
    weights = fan_weights(train)
    prob = survival_heads(x, y, FAN, weights)
    point = quarter_median(prob, FAN, 30, y)
    x = combine_features(x, observations)
    prob = survival_heads(x, y, FAN, weights)
    fan = paired_quantiles(x, y, train.id.to_numpy(), weights, FAN, 30, prob[len(train) :])
    return fan, point


def predict_cooling(train, test, x):
    weights = equal_households(train, test)
    y = train.cooling_energy.to_numpy()
    prob = survival_heads(x, y, COOLING, weights, half_columns=True)
    return paired_quantiles(x, y, train.id.to_numpy(), weights, COOLING, 60, prob[len(train) :])


def train_predict(train, test, base):
    n = len(train)
    raw = pd.concat([train[RAW], test[RAW]], ignore_index=True)
    calendar = calendar_features(raw.timestamp)
    schedule = schedule_features(raw)
    observations = observation_features(raw)
    points = runtime_points(base, train)
    points["indoor_temperature"] = room_point(train, room_design(train, test, base))
    print("XGBoost 暖氣與熱反應模型", flush=True)
    x_heat = heating_features(train, test, base, points)
    hot = heating_point(train, x_heat)
    states = hysteresis(raw, train[INPUTS].median().to_dict())
    heating = predict_heating(train, test, combine_features(x_heat, states, observations))
    del x_heat, raw
    print("XGBoost 冷氣區間模型", flush=True)
    cooling = predict_cooling(
        train, test, combine_features(base, states, calendar, schedule, observations)
    )
    del states
    cold_prob = survival_heads(base, train.cooling_energy.to_numpy(), COOLING, np.ones(n, np.float32))
    cold = quarter_median(cold_prob, COOLING, 60, train.cooling_energy.to_numpy())
    print("XGBoost 風扇模型", flush=True)
    fan, fan_for_room = predict_fan(
        train, fan_design(train, test, base, cold, hot, calendar, schedule), observations
    )
    print("XGBoost 室溫校準", flush=True)
    room = predict_room(
        train,
        test,
        room_design(train, test, base),
        points.indoor_temperature.to_numpy(),
        cold_prob,
        hot,
        fan_for_room,
    )
    return pd.DataFrame(dict(zip(TARGETS, [room, cooling, heating, fan], strict=True)))
