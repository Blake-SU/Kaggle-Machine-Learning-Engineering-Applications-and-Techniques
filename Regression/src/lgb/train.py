import numpy as np
import pandas as pd

from ..data import TARGETS
from ..distribution import quarter_median, summarize, with_memory
from ..thermal import simulate_homes
from .base import THRESHOLDS, binary_survival, point_predictions, standardize
from .fan import predict_fan
from .heating import predict_heating
from .room import predict_room


def cooling_summary(base, train, test):
    y = train.cooling_energy.to_numpy()
    survival = binary_survival(base, y, 5, include_train=True)
    return with_memory(summarize(survival, THRESHOLDS, 60, y), train, test, "cooling_energy")


def predict_cooling(base, train, state):
    y = train.cooling_energy.to_numpy()
    x = pd.concat([base, state], axis=1)
    probability = binary_survival(x, y, 14, include_train=False)
    return quarter_median(probability, THRESHOLDS, 60, y)


def two_state_features(train, test):
    state = simulate_homes(train, test, two_state=True)
    values = np.asfortranarray(state.to_numpy())
    columns = pd.DataFrame(values, index=state.index, columns=state.columns, copy=False)
    return standardize(columns, len(train))


def train_predict(train, test, base):
    points = point_predictions(base.loc[:, :"Schedule"], train, test)
    print("LightGBM 暖氣模型", flush=True)
    heating, hot = predict_heating(train, test, base, points)
    del points
    print("LightGBM 上游冷氣分布", flush=True)
    cold = cooling_summary(base, train, test)
    print("LightGBM 室溫模型", flush=True)
    room = predict_room(train, test, base, cold, hot)
    state = two_state_features(train, test)
    print("LightGBM 冷氣模型", flush=True)
    cooling = predict_cooling(base, train, state)
    print("LightGBM 風扇模型", flush=True)
    fan = predict_fan(train, test, base, cold, hot, state)
    return pd.DataFrame(dict(zip(TARGETS, [room, cooling, heating, fan], strict=True)))
