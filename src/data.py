"""Synthetic support-ticket SLA data with a deliberate leakage trap.

The task is the same support desk used on Day 9/10, but now the input is *structured
metadata* rather than text: predict whether a ticket will breach its SLA at the moment
it is opened.

Two columns in the raw frame are only filled in after the fact —
`first_response_minutes` and `resolution_hours` — and both are strongly driven by the
label. They are kept in the file so the leakage probe can be run, but they are never
part of `FEATURES`. Naming them `LEAKY` and asserting on the exclusion in a test is the
cheapest way to stop a future version of me from "improving" the model by accident.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 6000
TARGET = "breached_sla"

# Degree of signal in the generator. Kept as named constants so the "is this task even
# learnable?" question can be answered by sweeping them instead of guessing.
SIGNAL = 2.8
NOISE = 0.35
INTERCEPT = -7.5

# Observable at ticket creation. Order matters only for readability.
NUMERIC = [
    "agent_experience_months",
    "agent_open_tickets",
    "past_contacts_30d",
    "message_words",
    "attachments",
    "hour_of_day",
    "customer_tenure_months",
    "csat_last_90d",
]
CATEGORICAL = ["priority", "channel", "category", "customer_tier"]

# Filled in after the outcome, therefore not usable as input.
LEAKY = ["first_response_minutes", "resolution_hours"]
ID_COLUMNS = ["ticket_id", "created_at"]

FEATURES = NUMERIC + CATEGORICAL
LABELS = ["on_time", "breached"]

PRIORITIES = ["low", "medium", "high", "urgent"]
CHANNELS = ["chat", "email", "phone", "web"]
CATEGORIES = ["account", "billing", "shipping", "technical"]
TIERS = ["free", "standard", "premium"]


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def make_tickets(n: int = N_ROWS, seed: int = SEED) -> pd.DataFrame:
    """Build a reproducible table of tickets, newest last.

    The label comes from a latent risk score plus noise, so no model can reach 1.0:
    the generator leaves roughly a fifth of the variance unexplained on purpose.
    """
    rng = np.random.default_rng(seed)

    priority = rng.choice(PRIORITIES, n, p=[0.30, 0.45, 0.20, 0.05])
    channel = rng.choice(CHANNELS, n, p=[0.34, 0.38, 0.14, 0.14])
    category = rng.choice(CATEGORIES, n, p=[0.24, 0.30, 0.12, 0.34])
    tier = rng.choice(TIERS, n, p=[0.28, 0.55, 0.17])

    experience = np.clip(rng.gamma(2.2, 22.0, n), 1, 260).round(0)
    open_tickets = np.clip(rng.poisson(3.4, n) + (tier == "premium") * 1.2, 0, 18).round(0)
    past_contacts = np.clip(rng.poisson(1.1, n), 0, 12)
    words = np.clip(rng.lognormal(4.35, 0.62, n), 5, 900).round(0)
    attachments = rng.binomial(2, 0.22, n)
    hour = rng.integers(0, 24, n)
    tenure = np.clip(rng.gamma(2.0, 14.0, n), 0, 140).round(0)
    csat = rng.choice([1, 2, 3, 4, 5], n, p=[0.06, 0.11, 0.28, 0.34, 0.21])

    # Realistic missingness: these two are often blank in the CRM export.
    experience = experience.astype(float)
    csat = csat.astype(float)
    experience[rng.random(n) < 0.04] = np.nan
    csat[rng.random(n) < 0.09] = np.nan

    pri = pd.Categorical(priority, PRIORITIES, ordered=True).codes
    chan = pd.Categorical(channel, CHANNELS, ordered=True).codes
    cat = pd.Categorical(category, CATEGORIES, ordered=True).codes
    t = pd.Categorical(tier, TIERS, ordered=True).codes

    exp_filled = np.where(np.isnan(experience), 60.0, experience)
    csat_filled = np.where(np.isnan(csat), 3.0, csat)

    risk = (
        0.10 * pri                          # low -> urgent, roughly monotone
        + 0.55 * (pri == 3)
        + 0.30 * (chan == 1)                # email is slower than chat
        + 0.18 * (chan == 2)                # phone
        + 0.55 * (cat == 3)                 # technical
        + 0.28 * (cat == 1)                 # billing
        - 0.20 * (cat == 2)                 # shipping
        + 0.62 * (t == 0)                   # free tier
        - 0.34 * (t == 2)                   # premium
        + 0.55 * np.clip(open_tickets, 0, 10) / 6.0
        + 0.22 * np.clip(past_contacts, 0, 8) / 2.5
        + 0.42 * (np.log1p(words) - 4.4)
        + 0.16 * attachments
        + 0.48 * ((hour >= 18) | (hour < 7))  # after-hours arrival
        - 0.011 * (exp_filled - 60) / 3.0
        + 0.40 * (csat_filled <= 2)
        - 0.002 * (tenure - 28)
        # Interactions. These are the part a linear model cannot represent without
        # being handed the products by hand; they are why an MLP can win here.
        + 1.00 * ((pri == 3) & (t == 0))            # urgent + free tier
        + 0.80 * ((cat == 3) & (chan == 1))         # technical arriving by email
        + 0.70 * ((open_tickets >= 6) & (exp_filled < 30))
        + 0.55 * ((hour >= 18) & ((chan == 1) | (chan == 2)))
        - 0.35 * ((cat == 2) & (pri >= 2))          # shipping escalates fast
        + 0.45 * ((csat_filled <= 2) & (past_contacts >= 2))
        + 0.55 * (exp_filled < 12)                  # nonlinear experience drop-off
    )
    logit = INTERCEPT + SIGNAL * risk + NOISE * rng.standard_normal(n)
    prob = _sigmoid(logit)
    breached = (rng.random(n) < prob).astype(int)

    # Post-outcome fields. Strongly label-dependent: that is the point of the probe.
    first_response = np.clip(
        np.exp(rng.normal(2.6, 0.55, n)) + breached * rng.normal(42, 14, n), 1, 900
    ).round(1)
    resolution = np.clip(
        np.exp(rng.normal(2.2, 0.6, n)) + breached * rng.normal(19, 6, n), 0.5, 400
    ).round(1)

    # Newest last: split by time, not by a random shuffle.
    start = pd.Timestamp("2026-01-05 08:00:00")
    minutes = np.sort(rng.integers(0, 60 * 24 * 330, n))
    created = start + pd.to_timedelta(minutes, unit="m")

    frame = pd.DataFrame(
        {
            "ticket_id": [f"T{i:05d}" for i in range(n)],
            "created_at": created,
            "priority": priority,
            "channel": channel,
            "category": category,
            "customer_tier": tier,
            "agent_experience_months": experience,
            "agent_open_tickets": open_tickets.astype(float),
            "past_contacts_30d": past_contacts.astype(float),
            "message_words": words.astype(float),
            "attachments": attachments.astype(float),
            "hour_of_day": hour.astype(float),
            "customer_tenure_months": tenure.astype(float),
            "csat_last_90d": csat,
            "first_response_minutes": first_response,
            "resolution_hours": resolution,
            TARGET: breached,
        }
    )
    return frame.sort_values("created_at").reset_index(drop=True)


def clean(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates and rows without a label, then restore time order."""
    out = frame.copy()
    out = out.drop_duplicates(subset=[c for c in out.columns if c != "ticket_id"])
    out = out[out[TARGET].notna()]
    out[TARGET] = out[TARGET].astype(int)
    return out.sort_values("created_at").reset_index(drop=True)


def split_time_ordered(frame: pd.DataFrame, val_frac: float = 0.2, test_frac: float = 0.2):
    """Chronological train / validation / test cut.

    Validation sits between train and test in time. That matters: the scaler and the
    early-stopping decision both see only rows older than themselves, which is the
    situation the model will be in when it is actually deployed.
    """
    n = len(frame)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    train = frame.iloc[: n - n_val - n_test]
    val = frame.iloc[n - n_val - n_test : n - n_test]
    test = frame.iloc[n - n_test :]
    return train, val, test


def load_tickets(path=None) -> pd.DataFrame:
    if path is None:
        import pathlib

        path = pathlib.Path(__file__).resolve().parent.parent / "data" / "tickets.csv"
    return clean(pd.read_csv(path, parse_dates=["created_at"]))


def describe(frame: pd.DataFrame) -> dict:
    counts = frame[TARGET].value_counts().sort_index()
    return {
        "rows": int(len(frame)),
        "breach_rate": round(float(frame[TARGET].mean()), 4),
        "on_time": int(counts.get(0, 0)),
        "breached": int(counts.get(1, 0)),
        "start": str(frame.created_at.min().date()),
        "end": str(frame.created_at.max().date()),
    }


if __name__ == "__main__":
    import pathlib

    raw = clean(make_tickets())
    out = pathlib.Path(__file__).resolve().parent.parent / "data"
    out.mkdir(exist_ok=True)
    raw.to_csv(out / "tickets.csv", index=False)
    tr, va, te = split_time_ordered(raw)
    print("all:", describe(raw))
    for name, part in (("train", tr), ("val", va), ("test", te)):
        d = describe(part)
        print(f"{name:5s} rows={d['rows']:4d} breach_rate={d['breach_rate']:.3f} "
              f"{d['start']}..{d['end']}")
