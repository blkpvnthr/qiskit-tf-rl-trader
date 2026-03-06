from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np  # type: ignore
import pandas as pd  # type: ignore
import tensorflow as tf  # type: ignore
from tensorflow import keras  # type: ignore

from alpaca.data.historical import StockHistoricalDataClient  # type: ignore
from alpaca.data.requests import StockBarsRequest  # type: ignore
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit  # type: ignore
from alpaca.data.enums import DataFeed  # type: ignore

from qiskit import QuantumCircuit  # type: ignore
from qiskit.primitives import StatevectorSampler  # type: ignore

from dotenv import load_dotenv


load_dotenv()

APCA_API_KEY_ID = os.getenv("APCA_API_KEY_ID", "").strip()
APCA_API_SECRET_KEY = os.getenv("APCA_API_SECRET_KEY", "").strip()

if not APCA_API_KEY_ID:
    raise ValueError("Missing APCA_API_KEY_ID in environment / .env")
if not APCA_API_SECRET_KEY:
    raise ValueError("Missing APCA_API_SECRET_KEY in environment / .env")

# ============================================================
# CONFIG
# ============================================================
ALPACA_FEED = DataFeed.IEX
BARS_ROOT = Path("data_store/bars/5m")
OUTPUT_DIR = Path("data")

SIGNAL_OUTPUT_FILE = OUTPUT_DIR / "quantum_signal_output.csv"
SHORTLIST_FILE = OUTPUT_DIR / "quantum_shortlist.csv"
TRADE_LOG_FILE = OUTPUT_DIR / "quantum_rl_trade_log.csv"
SUMMARY_FILE = OUTPUT_DIR / "quantum_rl_summary.csv"

POLICY_WEIGHTS_FILE = OUTPUT_DIR / "tf_policy.weights.h5"
REPLAY_BUFFER_FILE = OUTPUT_DIR / "replay_buffer.jsonl"
PERFORMANCE_MEMORY_FILE = OUTPUT_DIR / "performance_memory.csv"

MIN_BARS = 40
SHOTS = 512
MAX_REPLAY_BUFFER = 50_000

TRAIN_EPOCHS = 20
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
TRANSACTION_COST_BPS = 10
MAX_HOLD_BARS = 12
EPSILON = 0.02
DISCOUNT = 0.98

MIN_ENTRY_QUANTUM_SCORE = 0.60
STOP_ATR_MULT = 1.0
TAKE_PROFIT_R_MULT = 3.0
VOLUME_COLLAPSE_RATIO = 0.60

USE_LOCAL_BARS_FOR_TRAINING = True
USE_ALPACA_HISTORY = True

ALPACA_API_KEY = os.getenv("APCA_API_KEY_ID", "")
ALPACA_SECRET_KEY = os.getenv("APCA_API_SECRET_KEY", "")

ALPACA_START = datetime.now(timezone.utc) - timedelta(days=365 * 3)
ALPACA_END = datetime.now(timezone.utc)
ALPACA_TIMEFRAME = TimeFrame(1, TimeFrameUnit.Hour)

ALPACA_SYMBOLS = [
    "MU",
    "TDW",
    "AZN",
    "ASTS",
    "AGI",
    "IAG",
    "NGD",
    "FUN",
    "NKTR",
    "TPR",
    "ATOM",
    "AMZN",
    "IMUX",
    "VS",
    "DOCS",
    "AUPH",
    "ABUS",
    "TNYA",
    "WAVE",
    "BTE",
    "UAVS",
    "PANW",
    "LXRX",
    "GWRE",
    "BUZZ",
    "RGTI",
    "HEPS",
    "OUST",
    "IONQ",
    "QBTS",
    "LUNR",
    "SOUN",
    "UBER",
    "MIND",
    "OPEN",
    "KXIN",
    "ASRT",
    "KITT",
    "HFUS",
    "UNG",
    "GORO",
    "APLD",
]

EXCLUDED_SYMBOL_PREFIXES = {
    "QQQ",
    "DIA",
    "XLE",
    "XLV",
    "SPY",
    "IWM",
    "TQQQ",
    "SQQQ",
}

# 0 = HOLD
# 1 = BUY
# 2 = SELL


# ============================================================
# HELPERS
# ============================================================


def normalize_clip(value: float, low: float, high: float) -> float:
    if high <= low:
        return 0.0
    value = max(low, min(high, value))
    return float((value - low) / (high - low))


def compute_vwap(df: pd.DataFrame) -> pd.Series:
    pv = (df["close"] * df["volume"]).cumsum()
    vv = df["volume"].cumsum().replace(0, np.nan)
    return pv / vv


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def should_exclude_symbol(symbol: str) -> bool:
    clean = symbol.upper().split("_")[0]
    return clean in EXCLUDED_SYMBOL_PREFIXES


def normalize_symbol(symbol: str) -> str:
    return symbol.upper().strip().replace(" ", "")


def unique_clean_symbols(symbols: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()

    for item in symbols:
        for part in str(item).split(","):
            s = normalize_symbol(part)
            if not s:
                continue
            if s in seen:
                continue
            seen.add(s)
            out.append(s)

    return out


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_jsonl(path: Path, limit: Optional[int] = None) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    rows: list[dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    except Exception:
        return []

    if limit is not None and len(rows) > limit:
        rows = rows[-limit:]
    return rows


def overwrite_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def append_performance_memory(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()

    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "symbol",
                "entry_idx",
                "exit_idx",
                "entry_price",
                "exit_price",
                "trade_return",
                "bars_held",
                "exit_reason",
            ],
            extrasaction="ignore",
        )
        if not exists:
            writer.writeheader()
        writer.writerows(rows)


# ============================================================
# DATA LOADING / FEATURE ENGINEERING
# ============================================================


def load_bar_file(path: Path) -> Optional[pd.DataFrame]:
    try:
        df = pd.read_csv(path)
        df.columns = [c.strip().lower() for c in df.columns]

        required = {"open", "high", "low", "close", "volume"}
        if not required.issubset(df.columns):
            return None

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(
            drop=True
        )
        if len(df) < MIN_BARS:
            return None

        return df
    except Exception:
        return None


def get_alpaca_data_client() -> Optional[StockHistoricalDataClient]:
    if not ALPACA_API_KEY or not ALPACA_SECRET_KEY:
        print("Missing APCA_API_KEY_ID / APCA_API_SECRET_KEY; skipping Alpaca history.")
        return None

    try:
        return StockHistoricalDataClient(
            api_key=ALPACA_API_KEY,
            secret_key=ALPACA_SECRET_KEY,
        )
    except Exception as e:
        print(f"Failed to create Alpaca historical data client: {e}")
        return None


def load_alpaca_history(
    client: StockHistoricalDataClient,
    symbol: str,
    start: datetime = ALPACA_START,
    end: datetime = ALPACA_END,
    timeframe: TimeFrame = ALPACA_TIMEFRAME,
) -> Optional[pd.DataFrame]:
    try:
        request = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=timeframe,
            start=start,
            end=end,
            feed=ALPACA_FEED,
        )

        bars = client.get_stock_bars(request)
        df = bars.df

        if df is None or df.empty:
            return None

        if isinstance(df.index, pd.MultiIndex):
            if "symbol" in df.index.names:
                try:
                    df = df.xs(symbol, level="symbol")
                except Exception:
                    return None
            df = df.reset_index()
        else:
            df = df.reset_index()

        df.columns = [str(c).strip().lower() for c in df.columns]

        required = {"open", "high", "low", "close", "volume"}
        if not required.issubset(df.columns):
            return None

        if "timestamp" in df.columns:
            df = df.sort_values("timestamp").reset_index(drop=True)

        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        df = df.dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(
            drop=True
        )
        if len(df) < MIN_BARS:
            return None

        return df

    except Exception as e:
        print(f"Alpaca history failed for {symbol}: {e}")
        return None


def symbol_from_filename(path: Path) -> str:
    return path.stem.upper()


def build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["vwap"] = compute_vwap(out)
    out["sma_fast"] = out["close"].rolling(5).mean()
    out["sma_slow"] = out["close"].rolling(20).mean()
    out["avg_vol"] = out["volume"].rolling(20).mean()
    out["ret_5"] = out["close"].pct_change(5)
    out["ret_1"] = out["close"].pct_change(1)
    out["atr14"] = compute_atr(out, 14)

    out["recent_low_10"] = out["low"].rolling(10).min()
    out["recent_high_10"] = out["high"].rolling(10).max()

    out["price_vs_vwap_raw"] = (out["close"] - out["vwap"]) / out["vwap"].replace(
        0, np.nan
    )
    out["price_vs_vwap"] = out["price_vs_vwap_raw"].apply(
        lambda x: normalize_clip(float(x) if pd.notna(x) else 0.0, -0.03, 0.03)
    )

    out["trend_raw"] = (out["sma_fast"] - out["sma_slow"]) / out["sma_slow"].replace(
        0, np.nan
    )
    out["trend_strength"] = out["trend_raw"].apply(
        lambda x: normalize_clip(float(x) if pd.notna(x) else 0.0, -0.03, 0.03)
    )

    out["rel_vol_raw"] = out["volume"] / out["avg_vol"].replace(0, np.nan)
    out["rel_volume"] = out["rel_vol_raw"].apply(
        lambda x: normalize_clip(float(x) if pd.notna(x) else 1.0, 0.5, 2.5)
    )

    out["momentum"] = out["ret_5"].apply(
        lambda x: normalize_clip(float(x) if pd.notna(x) else 0.0, -0.05, 0.05)
    )

    range_width = (out["recent_high_10"] - out["recent_low_10"]).replace(0, np.nan)
    out["reversal_raw"] = (out["close"] - out["recent_low_10"]) / range_width
    out["reversal_strength"] = out["reversal_raw"].apply(
        lambda x: normalize_clip(float(x) if pd.notna(x) else 0.0, 0.0, 1.0)
    )

    out = out.dropna(
        subset=[
            "price_vs_vwap",
            "trend_strength",
            "rel_volume",
            "momentum",
            "reversal_strength",
            "close",
            "atr14",
        ]
    ).reset_index(drop=True)

    return out


def feature_vector_from_row(row: pd.Series) -> list[float]:
    return [
        float(row["price_vs_vwap"]),
        float(row["trend_strength"]),
        float(row["rel_volume"]),
        float(row["momentum"]),
        float(row["reversal_strength"]),
    ]


# ============================================================
# QUANTUM SIGNAL MODEL
# ============================================================


@dataclass
class SignalResult:
    features: list[float]
    counts: dict[str, float]
    score: float
    decision: str


class SimpleQuantumSignalPrototype:
    def __init__(self, n_features: int, shots: int = 512):
        self.n_features = n_features
        self.shots = shots
        self.sampler = StatevectorSampler()

    def build_circuit(self, features: list[float]) -> QuantumCircuit:
        if len(features) != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features, got {len(features)}"
            )

        qc = QuantumCircuit(self.n_features, self.n_features)
        clipped = [float(np.clip(f, 0.0, 1.0)) for f in features]

        for idx, f in enumerate(clipped):
            qc.ry(np.pi * f, idx)

        for idx in range(self.n_features - 1):
            qc.cx(idx, idx + 1)

        for idx, f in enumerate(clipped):
            qc.rz((np.pi / 4.0) * f, idx)

        qc.measure(range(self.n_features), range(self.n_features))
        return qc

    @staticmethod
    def _extract_counts(pub_result: Any) -> dict[str, int]:
        data = pub_result.data

        for attr in ("c", "meas"):
            if hasattr(data, attr):
                reg = getattr(data, attr)
                if hasattr(reg, "get_counts"):
                    return reg.get_counts()

        for name in dir(data):
            if name.startswith("_"):
                continue
            obj = getattr(data, name)
            if hasattr(obj, "get_counts"):
                return obj.get_counts()

        raise AttributeError("Could not find a measurement register with get_counts().")

    def _quantum_score_counts(self, counts: dict[str, float]) -> float:
        weighted_score = 0.0

        for bitstring, probability in counts.items():
            bits = bitstring[::-1].ljust(self.n_features, "0")

            q0 = int(bits[0])
            q1 = int(bits[1])
            q2 = int(bits[2])
            q3 = int(bits[3])
            q4 = int(bits[4]) if self.n_features > 4 else 0

            score = 0.30 * q0 + 0.25 * q1 + 0.20 * q2 + 0.15 * q3 + 0.10 * q4

            if q0 == 1 and q1 == 1:
                score += 0.10
            if q0 == 1 and q2 == 1:
                score += 0.10
            if q1 == 1 and q3 == 1:
                score += 0.05

            weighted_score += probability * score

        return float(max(0.0, min(1.0, weighted_score)))

    def _classical_feature_score(self, features: list[float]) -> float:
        clipped = [float(np.clip(f, 0.0, 1.0)) for f in features]

        q0 = clipped[0]
        q1 = clipped[1]
        q2 = clipped[2]
        q3 = clipped[3]
        q4 = clipped[4] if len(clipped) > 4 else 0.0

        score = 0.30 * q0 + 0.25 * q1 + 0.20 * q2 + 0.15 * q3 + 0.10 * q4

        if q0 > 0.7 and q1 > 0.7:
            score += 0.05
        if q0 > 0.7 and q2 > 0.7:
            score += 0.05
        if q1 > 0.6 and q3 > 0.6:
            score += 0.03

        return float(max(0.0, min(1.0, score)))

    def run(self, features: list[float]) -> SignalResult:
        qc = self.build_circuit(features)
        job = self.sampler.run([qc], shots=self.shots)
        job_result = job.result()
        counts_raw = self._extract_counts(job_result[0])

        total = sum(counts_raw.values()) if counts_raw else 1
        counts = {k: v / total for k, v in counts_raw.items()}

        quantum_score = self._quantum_score_counts(counts)
        classical_score = self._classical_feature_score(features)
        score = 0.55 * classical_score + 0.45 * quantum_score

        if score >= 0.72:
            decision = "STRONG_LONG"
        elif score >= 0.55:
            decision = "LONG"
        elif score >= 0.38:
            decision = "NEUTRAL"
        else:
            decision = "AVOID"

        return SignalResult(
            features=features,
            counts=counts,
            score=float(max(0.0, min(1.0, score))),
            decision=decision,
        )


def apply_post_score_adjustments(raw_score: float, features: list[float]) -> float:
    score = float(raw_score)
    price_vs_vwap, trend_strength, rel_volume, momentum, reversal_strength = features

    if rel_volume < 0.10:
        score *= 0.60
    elif rel_volume < 0.20:
        score *= 0.75

    if price_vs_vwap < 0.35 and trend_strength < 0.35:
        score *= 0.85

    if (
        price_vs_vwap > 0.75
        and trend_strength > 0.70
        and rel_volume > 0.60
        and momentum > 0.60
    ):
        score = min(score * 1.05, 1.0)

    return float(max(0.0, min(1.0, score)))


def decision_from_score(score: float) -> str:
    if score >= 0.72:
        return "STRONG_LONG"
    if score >= 0.55:
        return "LONG"
    if score >= 0.38:
        return "NEUTRAL"
    return "AVOID"


# ============================================================
# TENSORFLOW POLICY
# ============================================================


class TensorFlowPolicyNetwork:
    def __init__(self, n_state_features: int, learning_rate: float = LEARNING_RATE):
        self.n_features = n_state_features
        self.model = self._build_model()
        self.optimizer = keras.optimizers.Adam(learning_rate=learning_rate)
        self.loss_fn = keras.losses.SparseCategoricalCrossentropy()

    def _build_model(self) -> keras.Model:
        inputs = keras.Input(shape=(self.n_features,), dtype=tf.float32)
        x = keras.layers.Dense(64, activation="relu")(inputs)
        x = keras.layers.Dense(64, activation="relu")(x)
        x = keras.layers.Dense(32, activation="relu")(x)
        outputs = keras.layers.Dense(3, activation="softmax")(x)
        return keras.Model(inputs=inputs, outputs=outputs)

    def load_weights_if_available(self, path: Path) -> None:
        if path.exists():
            dummy = np.zeros((1, self.n_features), dtype=np.float32)
            _ = self.model(dummy, training=False)
            self.model.load_weights(path)
            print(f"Loaded existing TensorFlow policy weights from {path}")
        else:
            print("Initialized new TensorFlow policy")

    def save_weights(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_weights(path)

    def action_probabilities(self, state: np.ndarray) -> np.ndarray:
        state = np.asarray(state, dtype=np.float32).reshape(1, -1)
        return self.model(state, training=False).numpy()[0]

    def train_on_replay(
        self,
        replay_rows: list[dict[str, Any]],
        epochs: int = TRAIN_EPOCHS,
        batch_size: int = BATCH_SIZE,
    ) -> None:
        if not replay_rows:
            print("Replay buffer empty; skipping TensorFlow training.")
            return

        states = []
        actions = []
        weights = []

        for row in replay_rows:
            try:
                state = np.asarray(row["state"], dtype=np.float32)
                action = int(row["action"])
                reward = float(row["reward"])
            except Exception:
                continue

            if state.shape != (self.n_features,):
                continue
            if action not in (0, 1, 2):
                continue

            states.append(state)
            actions.append(action)
            weights.append(max(0.05, 1.0 + reward * 10.0))

        if not states:
            print("No usable replay rows for TensorFlow training.")
            return

        x = np.asarray(states, dtype=np.float32)
        y = np.asarray(actions, dtype=np.int32)
        w = np.asarray(weights, dtype=np.float32)

        self.model.compile(
            optimizer=self.optimizer,
            loss=self.loss_fn,
            metrics=["accuracy"],
        )
        self.model.fit(
            x,
            y,
            sample_weight=w,
            epochs=epochs,
            batch_size=min(batch_size, len(x)),
            verbose=0,
            shuffle=True,
        )

    def train_on_labeled_history(
        self,
        x: np.ndarray,
        y: np.ndarray,
        w: np.ndarray,
        epochs: int = TRAIN_EPOCHS,
        batch_size: int = BATCH_SIZE,
    ) -> None:
        if len(x) == 0:
            print(
                "No labeled historical examples; skipping supervised history training."
            )
            return

        self.model.compile(
            optimizer=self.optimizer,
            loss=self.loss_fn,
            metrics=["accuracy"],
        )
        self.model.fit(
            x,
            y,
            sample_weight=w,
            epochs=epochs,
            batch_size=min(batch_size, len(x)),
            verbose=0,
            shuffle=True,
        )


# ============================================================
# RL ENV / BACKTEST
# ============================================================


@dataclass
class StepResult:
    reward: float
    position_after: int
    action_name: str
    traded: bool


@dataclass
class BacktestResult:
    total_reward: float
    total_return: float
    num_trades: int
    win_rate: float
    avg_trade_return: float
    trade_log: list[dict[str, Any]]
    replay_rows: list[dict[str, Any]]


class SingleAssetTradingEnv:
    def __init__(self, df: pd.DataFrame, symbol: str):
        self.df = df.reset_index(drop=True)
        self.symbol = symbol
        self.reset()

    def reset(self) -> np.ndarray:
        self.idx = 0
        self.position = 0
        self.entry_price = 0.0
        self.entry_stop = 0.0
        self.entry_target = 0.0
        self.hold_bars = 0
        self.trade_returns: list[float] = []
        self.trade_log: list[dict[str, Any]] = []
        self.replay_rows: list[dict[str, Any]] = []
        return self._state()

    def _state(self) -> np.ndarray:
        row = self.df.iloc[self.idx]
        bars_since_entry_norm = min(self.hold_bars / max(MAX_HOLD_BARS, 1), 1.0)
        return np.array(
            [
                float(row["price_vs_vwap"]),
                float(row["trend_strength"]),
                float(row["rel_volume"]),
                float(row["momentum"]),
                float(row["reversal_strength"]),
                float(row["quantum_score"]),
                float(self.position),
                float(bars_since_entry_norm),
            ],
            dtype=np.float32,
        )

    def _close_trade(
        self,
        exit_price: float,
        exit_idx: int,
        reward_penalty: float,
        exit_reason: str,
    ) -> float:
        exit_ret = (exit_price / max(self.entry_price, 1e-9)) - 1.0
        self.trade_returns.append(exit_ret)
        self.trade_log.append(
            {
                "symbol": self.symbol,
                "entry_idx": exit_idx - self.hold_bars,
                "exit_idx": exit_idx,
                "entry_price": round(self.entry_price, 6),
                "exit_price": round(exit_price, 6),
                "trade_return": round(exit_ret, 6),
                "bars_held": self.hold_bars,
                "exit_reason": exit_reason,
            }
        )
        self.position = 0
        self.entry_price = 0.0
        self.entry_stop = 0.0
        self.entry_target = 0.0
        self.hold_bars = 0
        return reward_penalty

    def step(self, action: int) -> tuple[np.ndarray, float, bool, StepResult]:
        if self.idx >= len(self.df) - 2:
            return (
                self._state(),
                0.0,
                True,
                StepResult(0.0, self.position, "DONE", False),
            )

        state_before = self._state().copy()
        row = self.df.iloc[self.idx]
        next_row = self.df.iloc[self.idx + 1]

        price_now = float(row["close"])
        price_next = float(next_row["close"])
        volume_now = float(row["volume"])
        volume_next = float(next_row["volume"])
        atr_now = max(float(row["atr14"]), 1e-6)
        next_ret = (price_next / max(price_now, 1e-9)) - 1.0

        reward = 0.0
        traded = False
        action_name = "HOLD"

        if action == 1 and float(state_before[5]) < MIN_ENTRY_QUANTUM_SCORE:
            action = 0

        if self.position == 1:
            reward += next_ret

            if price_now <= self.entry_stop:
                reward += self._close_trade(
                    price_now,
                    self.idx,
                    -(TRANSACTION_COST_BPS / 10000.0) - 0.01,
                    "STOP_HIT",
                )
                traded = True
                action_name = "STOP_HIT"

            elif price_now >= self.entry_target:
                reward += self._close_trade(
                    price_now,
                    self.idx,
                    -(TRANSACTION_COST_BPS / 10000.0) + 0.01,
                    "TARGET_HIT",
                )
                traded = True
                action_name = "TARGET_HIT"

            elif price_now < float(row["vwap"]):
                reward += self._close_trade(
                    price_now,
                    self.idx,
                    -(TRANSACTION_COST_BPS / 10000.0),
                    "VWAP_LOSS_EXIT",
                )
                traded = True
                action_name = "VWAP_LOSS_EXIT"

            elif price_now > self.entry_price and volume_next < max(
                volume_now * VOLUME_COLLAPSE_RATIO, 1.0
            ):
                reward += self._close_trade(
                    price_now,
                    self.idx,
                    -(TRANSACTION_COST_BPS / 10000.0),
                    "VOLUME_COLLAPSE_EXIT",
                )
                traded = True
                action_name = "VOLUME_COLLAPSE_EXIT"

            elif float(state_before[5]) < 0.38:
                reward += self._close_trade(
                    price_now,
                    self.idx,
                    -(TRANSACTION_COST_BPS / 10000.0),
                    "SIGNAL_COLLAPSE_EXIT",
                )
                traded = True
                action_name = "SIGNAL_COLLAPSE_EXIT"

        if action == 1:
            action_name = "BUY"
            if self.position == 0:
                self.position = 1
                self.entry_price = price_now
                self.entry_stop = max(price_now - STOP_ATR_MULT * atr_now, 1e-6)
                risk_per_share = max(self.entry_price - self.entry_stop, 1e-6)
                self.entry_target = (
                    self.entry_price + TAKE_PROFIT_R_MULT * risk_per_share
                )
                self.hold_bars = 0
                reward -= TRANSACTION_COST_BPS / 10000.0
                traded = True

        elif action == 2:
            action_name = "SELL"
            if self.position == 1:
                reward += self._close_trade(
                    price_now,
                    self.idx,
                    -(TRANSACTION_COST_BPS / 10000.0),
                    "POLICY_SELL",
                )
                traded = True

        if self.position == 1:
            self.hold_bars += 1
            if self.hold_bars >= MAX_HOLD_BARS:
                reward += self._close_trade(
                    price_next,
                    self.idx + 1,
                    -(TRANSACTION_COST_BPS / 10000.0),
                    "FORCED_EXIT",
                )
                traded = True
                action_name = "FORCED_EXIT"

        self.idx += 1
        done = self.idx >= len(self.df) - 2
        next_state = self._state().copy()

        self.replay_rows.append(
            {
                "symbol": self.symbol,
                "idx": int(self.idx),
                "state": state_before.tolist(),
                "action": int(action),
                "reward": float(reward),
                "next_state": next_state.tolist(),
                "done": bool(done),
            }
        )

        return (
            next_state,
            reward,
            done,
            StepResult(reward, self.position, action_name, traded),
        )


def choose_action(probs: np.ndarray, epsilon: float = EPSILON) -> int:
    if np.random.rand() < epsilon:
        return int(np.random.choice([0, 1, 2]))
    return int(np.argmax(probs))


def run_episode_on_env(
    env: SingleAssetTradingEnv,
    policy: TensorFlowPolicyNetwork,
    epsilon: float = EPSILON,
) -> BacktestResult:
    state = env.reset()
    done = False
    total_reward = 0.0

    while not done:
        probs = policy.action_probabilities(state)
        action = choose_action(probs, epsilon=epsilon)
        state, reward, done, _ = env.step(action)
        total_reward += reward

    trade_returns = env.trade_returns
    total_return = (
        float(np.prod([1.0 + x for x in trade_returns]) - 1.0) if trade_returns else 0.0
    )
    wins = sum(1 for x in trade_returns if x > 0)
    num_trades = len(trade_returns)
    win_rate = wins / num_trades if num_trades else 0.0
    avg_trade_return = float(np.mean(trade_returns)) if trade_returns else 0.0

    return BacktestResult(
        total_reward=float(total_reward),
        total_return=total_return,
        num_trades=num_trades,
        win_rate=win_rate,
        avg_trade_return=avg_trade_return,
        trade_log=env.trade_log.copy(),
        replay_rows=env.replay_rows.copy(),
    )


# ============================================================
# TRAIN/TEST SPLIT + LABELS
# ============================================================


def split_train_test_frame(
    df: pd.DataFrame, train_frac: float = 0.7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n = len(df)
    if n < (MIN_BARS + 20):
        return pd.DataFrame(), pd.DataFrame()

    cut = int(n * train_frac)
    cut = max(cut, MIN_BARS)
    cut = min(cut, n - MIN_BARS)

    train_df = df.iloc[:cut].reset_index(drop=True)
    test_df = df.iloc[cut:].reset_index(drop=True)
    return train_df, test_df


def build_labeled_examples_from_frame(
    df: pd.DataFrame,
    horizon: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    states = []
    actions = []
    weights = []

    for i in range(len(df) - horizon):
        row = df.iloc[i]
        future_row = df.iloc[i + horizon]

        state = np.array(
            [
                float(row["price_vs_vwap"]),
                float(row["trend_strength"]),
                float(row["rel_volume"]),
                float(row["momentum"]),
                float(row["reversal_strength"]),
                float(row["quantum_score"]),
                0.0,
                0.0,
            ],
            dtype=np.float32,
        )

        fwd_ret = (float(future_row["close"]) / max(float(row["close"]), 1e-9)) - 1.0
        qscore = float(row["quantum_score"])

        if qscore >= 0.60 and fwd_ret > 0.02:
            action = 1
            weight = 1.0 + min(fwd_ret * 20.0, 3.0)
        elif fwd_ret < -0.015:
            action = 2
            weight = 1.0 + min(abs(fwd_ret) * 20.0, 3.0)
        else:
            action = 0
            weight = 1.0

        states.append(state)
        actions.append(action)
        weights.append(weight)

    if not states:
        return (
            np.empty((0, 8), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
        )

    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.int32),
        np.asarray(weights, dtype=np.float32),
    )


# ============================================================
# PIPELINE
# ============================================================


def score_feature_frame(
    feat: pd.DataFrame,
    symbol: str,
    signal_model: SimpleQuantumSignalPrototype,
) -> pd.DataFrame:
    raw_scores = []
    adj_scores = []
    decisions = []

    for _, row in feat.iterrows():
        features = feature_vector_from_row(row)
        sig = signal_model.run(features)
        adj = apply_post_score_adjustments(sig.score, features)
        dec = decision_from_score(adj)

        raw_scores.append(sig.score)
        adj_scores.append(adj)
        decisions.append(dec)

    feat = feat.copy()
    feat["raw_quantum_score"] = raw_scores
    feat["quantum_score"] = adj_scores
    feat["decision"] = decisions
    feat["symbol"] = symbol
    return feat.reset_index(drop=True)


def build_symbol_frames() -> dict[str, pd.DataFrame]:
    signal_model = SimpleQuantumSignalPrototype(n_features=5, shots=SHOTS)
    frames: dict[str, pd.DataFrame] = {}

    # local bars
    for file_path in sorted(BARS_ROOT.glob("*.csv")):
        raw = load_bar_file(file_path)
        if raw is None or len(raw) < MIN_BARS:
            continue

        symbol = symbol_from_filename(file_path)
        feat = build_feature_frame(raw)
        if len(feat) < MIN_BARS:
            continue

        frames[symbol] = score_feature_frame(feat, symbol, signal_model)

    # alpaca history
    if USE_ALPACA_HISTORY:
        client = get_alpaca_data_client()
        if client is not None:
            for symbol in unique_clean_symbols(ALPACA_SYMBOLS):
                raw = load_alpaca_history(client, symbol)
                if raw is None or len(raw) < MIN_BARS:
                    continue

                feat = build_feature_frame(raw)
                if len(feat) < MIN_BARS:
                    continue

                frames[f"{symbol}_ALPACA"] = score_feature_frame(
                    feat,
                    f"{symbol}_ALPACA",
                    signal_model,
                )
                print(f"Loaded Alpaca frame for {symbol}: {len(feat)} rows")

    return frames


def export_latest_signals(frames: dict[str, pd.DataFrame]) -> None:
    rows_out: list[dict[str, Any]] = []

    for symbol, df in frames.items():
        if df.empty:
            continue
        row = df.iloc[-1]
        rows_out.append(
            {
                "symbol": symbol,
                "price_vs_vwap": round(float(row["price_vs_vwap"]), 4),
                "trend_strength": round(float(row["trend_strength"]), 4),
                "rel_volume": round(float(row["rel_volume"]), 4),
                "momentum": round(float(row["momentum"]), 4),
                "reversal_strength": round(float(row["reversal_strength"]), 4),
                "raw_quantum_score": round(float(row["raw_quantum_score"]), 4),
                "quantum_score": round(float(row["quantum_score"]), 4),
                "decision": str(row["decision"]),
            }
        )

    rows_out.sort(key=lambda row: row["quantum_score"], reverse=True)
    for rank, row in enumerate(rows_out, start=1):
        row["rank"] = rank

    write_csv(
        SIGNAL_OUTPUT_FILE,
        rows_out,
        [
            "rank",
            "symbol",
            "price_vs_vwap",
            "trend_strength",
            "rel_volume",
            "momentum",
            "reversal_strength",
            "raw_quantum_score",
            "quantum_score",
            "decision",
        ],
    )

    shortlist = [r for r in rows_out if r["decision"] in {"STRONG_LONG", "LONG"}][:20]
    write_csv(
        SHORTLIST_FILE,
        shortlist,
        [
            "rank",
            "symbol",
            "raw_quantum_score",
            "quantum_score",
            "decision",
            "price_vs_vwap",
            "trend_strength",
            "rel_volume",
            "momentum",
            "reversal_strength",
        ],
    )


def build_training_envs(
    frames: dict[str, pd.DataFrame],
) -> tuple[list[SingleAssetTradingEnv], list[SingleAssetTradingEnv]]:
    train_envs: list[SingleAssetTradingEnv] = []
    test_envs: list[SingleAssetTradingEnv] = []

    for symbol, df in frames.items():
        if len(df) < MIN_BARS + 20:
            continue

        train_df, test_df = split_train_test_frame(df, train_frac=0.7)

        if not train_df.empty and len(train_df) >= MIN_BARS:
            train_envs.append(SingleAssetTradingEnv(train_df, f"{symbol}_TRAIN"))

        if not test_df.empty and len(test_df) >= MIN_BARS:
            test_envs.append(SingleAssetTradingEnv(test_df, f"{symbol}_TEST"))

    return train_envs, test_envs


def collect_replay_from_envs(
    envs: list[SingleAssetTradingEnv],
    policy: TensorFlowPolicyNetwork,
    epsilon: float = EPSILON,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    summary_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    replay_rows: list[dict[str, Any]] = []

    for env in envs:
        res = run_episode_on_env(env, policy, epsilon=epsilon)

        summary_rows.append(
            {
                "symbol": env.symbol,
                "total_reward": round(res.total_reward, 6),
                "total_return": round(res.total_return, 6),
                "num_trades": res.num_trades,
                "win_rate": round(res.win_rate, 4),
                "avg_trade_return": round(res.avg_trade_return, 6),
            }
        )

        trade_rows.extend(res.trade_log)
        replay_rows.extend(res.replay_rows)

    summary_rows.sort(key=lambda r: r["total_reward"], reverse=True)
    return summary_rows, trade_rows, replay_rows


def debug_policy_snapshot(
    policy: TensorFlowPolicyNetwork,
    envs: list[SingleAssetTradingEnv],
    label: str,
) -> None:
    print(f"\n--- {label} ---")
    for env in envs[:3]:
        state = env.reset()
        probs = policy.action_probabilities(state)
        print(env.symbol, np.round(probs, 4))


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tf.random.set_seed(42)
    np.random.seed(42)

    print("Building signal frames from local + Alpaca historical data...")
    frames = build_symbol_frames()
    print(f"Loaded {len(frames)} symbol frames.")

    if frames:
        print("\nFrame lengths:")
        for symbol, df in frames.items():
            print(symbol, len(df))

    export_latest_signals(frames)
    print(f"Wrote latest signals to {SIGNAL_OUTPUT_FILE}")
    print(f"Wrote shortlist to {SHORTLIST_FILE}")

    train_envs, test_envs = build_training_envs(frames)
    print(f"Train envs: {len(train_envs)}")
    print(f"Test envs: {len(test_envs)}")

    if not train_envs or not test_envs:
        print("No valid train/test environments found.")
        return

    print(
        f"Building TensorFlow policy across {len(train_envs)} train envs and {len(test_envs)} test envs..."
    )
    policy = TensorFlowPolicyNetwork(n_state_features=8, learning_rate=LEARNING_RATE)
    policy.load_weights_if_available(POLICY_WEIGHTS_FILE)

    existing_replay = load_jsonl(REPLAY_BUFFER_FILE, limit=MAX_REPLAY_BUFFER)

    hist_states = []
    hist_actions = []
    hist_weights = []

    for env in train_envs:
        x, y, w = build_labeled_examples_from_frame(env.df, horizon=12)
        if len(x):
            hist_states.append(x)
            hist_actions.append(y)
            hist_weights.append(w)

    if hist_states:
        x_hist = np.vstack(hist_states)
        y_hist = np.concatenate(hist_actions)
        w_hist = np.concatenate(hist_weights)
        print(
            f"Training TensorFlow policy on {len(x_hist)} labeled historical examples..."
        )
        policy.train_on_labeled_history(
            x_hist,
            y_hist,
            w_hist,
            epochs=TRAIN_EPOCHS,
            batch_size=BATCH_SIZE,
        )

    debug_policy_snapshot(policy, train_envs, "before replay training")

    print("Collecting fresh replay data...")
    new_replay_rows: list[dict[str, Any]] = []
    for _ in range(5):
        _, _, rows = collect_replay_from_envs(train_envs, policy, epsilon=0.10)
        new_replay_rows.extend(rows)

    combined_replay = existing_replay + new_replay_rows
    if len(combined_replay) > MAX_REPLAY_BUFFER:
        combined_replay = combined_replay[-MAX_REPLAY_BUFFER:]

    print(f"Training TensorFlow policy on {len(combined_replay)} replay rows...")
    policy.train_on_replay(
        combined_replay,
        epochs=TRAIN_EPOCHS,
        batch_size=BATCH_SIZE,
    )

    debug_policy_snapshot(policy, train_envs, "after replay training")
    policy.save_weights(POLICY_WEIGHTS_FILE)

    print("Running final backtest with trained TensorFlow policy on test envs...")
    summary_rows, trade_rows, final_replay_rows = collect_replay_from_envs(
        test_envs, policy, epsilon=0.0
    )

    write_csv(
        SUMMARY_FILE,
        summary_rows,
        [
            "symbol",
            "total_reward",
            "total_return",
            "num_trades",
            "win_rate",
            "avg_trade_return",
        ],
    )
    write_csv(
        TRADE_LOG_FILE,
        trade_rows,
        [
            "symbol",
            "entry_idx",
            "exit_idx",
            "entry_price",
            "exit_price",
            "trade_return",
            "bars_held",
            "exit_reason",
        ],
    )

    combined_replay = combined_replay + final_replay_rows
    if len(combined_replay) > MAX_REPLAY_BUFFER:
        combined_replay = combined_replay[-MAX_REPLAY_BUFFER:]
    overwrite_jsonl(REPLAY_BUFFER_FILE, combined_replay)

    append_performance_memory(PERFORMANCE_MEMORY_FILE, trade_rows)

    print(f"Wrote summary to {SUMMARY_FILE}")
    print(f"Wrote trade log to {TRADE_LOG_FILE}")
    print(f"Wrote replay buffer to {REPLAY_BUFFER_FILE}")
    print(f"Wrote performance memory to {PERFORMANCE_MEMORY_FILE}")
    print(f"Wrote TensorFlow policy weights to {POLICY_WEIGHTS_FILE}")

    if summary_rows:
        overall_return = float(np.mean([r["total_return"] for r in summary_rows]))
        overall_win = float(np.mean([r["win_rate"] for r in summary_rows]))
        total_trades = int(sum(r["num_trades"] for r in summary_rows))
        print()
        print("=== FINAL SUMMARY ===")
        print(f"Symbols tested: {len(summary_rows)}")
        print(f"Average total return: {overall_return:.4%}")
        print(f"Average win rate: {overall_win:.2%}")
        print(f"Total trades: {total_trades}")


if __name__ == "__main__":
    main()
