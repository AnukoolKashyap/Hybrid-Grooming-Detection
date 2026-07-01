"""
data/pipeline.py
================
Data loading, splitting, windowing, and dataset creation.

All splits are CONVERSATION-LEVEL to prevent data leakage.
Split: 70% train | 10% val | 20% test (stratified by label)
"""

from __future__ import annotations
import logging
from collections import defaultdict
from typing import List, Dict, Tuple, Optional
import re

import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from sklearn.model_selection import train_test_split, StratifiedKFold
from transformers import DistilBertTokenizerFast

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

WINDOW_SIZE   = 15      # messages per window (matches paper)
STRIDE        = 5       # stride (matches paper)
MAX_LENGTH    = 512     # DistilBERT token limit
MODEL_NAME    = "distilbert-base-uncased"
RANDOM_SEED   = 42

# ---------------------------------------------------------------------------
# Grooming linguistic indicators (75 patterns, 8 categories — matches paper)
# ---------------------------------------------------------------------------

GROOMING_PATTERNS = {
    "secrecy": [
        r"\bdon'?t tell\b", r"\bour secret\b", r"\bkeep.*secret\b",
        r"\bjust between us\b", r"\bnobody.*know\b", r"\bdon'?t.*tell.*anyone\b",
        r"\bpromise.*not.*tell\b", r"\bkeep.*between\b", r"\bonly.*us\b",
        r"\bno one.*know\b", r"\bour.*little.*secret\b",
    ],
    "flattery": [
        r"\bso mature\b", r"\bspecial connection\b", r"\bmore mature than\b",
        r"\bso beautiful\b", r"\bso pretty\b", r"\bso smart\b",
        r"\bunlike other\b", r"\bdifferent from other\b", r"\bso grown up\b",
        r"\bso special\b", r"\bperfect\b", r"\bamazing\b",
    ],
    "boundary_probing": [
        r"\bwhat are you wearing\b", r"\bare you alone\b", r"\bever.*kissed\b",
        r"\bhave you.*touched\b", r"\bshow me\b", r"\bsend.*pic\b",
        r"\bdo you.*like.*older\b", r"\beverybody.*does.*it\b",
        r"\bever.*tried\b", r"\bnormal.*to\b", r"\bok.*to\b",
        r"\bfeel.*good\b",
    ],
    "isolation": [
        r"\bthey don'?t understand\b", r"\bnobody.*understand\b",
        r"\bonly.*i.*understand\b", r"\byour parents.*don'?t\b",
        r"\bfriends.*don'?t.*get\b", r"\bjust.*us\b",
    ],
    "escalation": [
        r"\blet'?s meet\b", r"\bgive me your number\b", r"\bcome over\b",
        r"\bmeet.*in person\b", r"\baddress\b", r"\bwhere.*live\b",
        r"\bskype\b", r"\bvideo.*call\b", r"\balone.*together\b",
    ],
    "age_probing": [
        r"\bhow old are you\b", r"\basl\b", r"\byour age\b",
        r"\bwhat.*grade\b", r"\bhow old\b",
    ],
    "emotional_manipulation": [
        r"\bi love you\b", r"\bif you loved me\b", r"\byou'?re.*everything\b",
        r"\bcan'?t.*live.*without\b", r"\bonly.*person\b", r"\bmiss you\b",
        r"\bhurt.*if\b", r"\bcry.*if\b",
    ],
    "sexual_content": [
        r"\bsexy\b", r"\bnaked\b", r"\bsend nudes\b", r"\bnude\b",
        r"\bporn\b", r"\bsex\b", r"\bhorny\b", r"\btouch.*yourself\b",
        r"\bmasturbat\b", r"\bcock\b", r"\bpussy\b", r"\bboobs\b",
    ],
}

def extract_linguistic_features(text: str) -> np.ndarray:
    """
    Extract 25-dim linguistic grooming indicator feature vector.
    Matches paper: raw count + normalised ratio per category,
    plus EarlyStage and LateStage aggregate scores.
    """
    text_lower = text.lower()
    word_count = max(len(text_lower.split()), 1)
    features = []

    counts = {}
    for category, patterns in GROOMING_PATTERNS.items():
        count = sum(len(re.findall(p, text_lower)) for p in patterns)
        counts[category] = count
        features.append(float(count))                       # raw count
        features.append(float(count) / word_count)         # normalised ratio

    # EarlyStage = flattery + isolation + age_probing
    early = counts["flattery"] + counts["isolation"] + counts["age_probing"]
    # LateStage  = secrecy + boundary_probing + sexual_content + escalation
    late  = counts["secrecy"] + counts["boundary_probing"] + counts["sexual_content"] + counts["escalation"]

    features.append(float(early))
    features.append(float(late))

    # Pad / truncate to exactly 25 dims
    features = features[:25]
    while len(features) < 25:
        features.append(0.0)

    return np.array(features, dtype=np.float32)


def extract_behavioral_features(
    messages: List[Dict],
    window_index: int,
    total_windows: int,
) -> np.ndarray:
    """6-dim behavioral feature vector (matches EGM pipeline)."""
    n = max(len(messages), 1)
    cue_words = ["special", "secret", "mature", "love", "trust", "promise"]
    cue_pattern = re.compile(r"\b(" + "|".join(cue_words) + r")\b", re.IGNORECASE)

    # 0: message dominance
    pred_count = sum(1 for m in messages if m.get("author_is_predator", 0))
    dominance  = pred_count / n

    # 1: avg response latency (normalised to [0,1])
    latencies = [float(m.get("time_gap_s", 0)) for m in messages]
    avg_lat   = sum(latencies) / len(latencies) if latencies else 0.0
    avg_lat_n = min(avg_lat / 3600.0, 1.0)

    # 2: question frequency
    q_freq = sum(1 for m in messages if "?" in str(m.get("text", ""))) / n

    # 3: night activity ratio (00:00-05:00)
    night = 0
    for m in messages:
        ts = str(m.get("ts", ""))
        match = re.search(r"(\d{1,2}):\d{2}", ts)
        if match:
            h = int(match.group(1))
            if 0 <= h < 5:
                night += 1
    night_ratio = night / n

    # 4: conversation progress
    progress = window_index / (total_windows - 1) if total_windows > 1 else 0.0

    # 5: emotional manipulation score
    all_text  = " ".join(str(m.get("text", "")) for m in messages)
    cue_hits  = len(cue_pattern.findall(all_text))
    word_cnt  = max(len(all_text.split()), 1)
    emo_score = min(cue_hits / word_cnt * 100, 1.0)

    return np.array([dominance, avg_lat_n, q_freq, night_ratio, progress, emo_score],
                    dtype=np.float32)

# ---------------------------------------------------------------------------
# Conversation loader
# ---------------------------------------------------------------------------

def load_conversations(csv_path: str, chunksize: int = 50_000) -> Dict[str, Dict]:
    """
    Load and index all conversations from CSV.
    Returns: {conv_id: {"label": int, "messages": List[dict]}}
    """
    logger.info("Loading conversations from %s ...", csv_path)
    tmp: Dict[str, list] = defaultdict(list)
    labels: Dict[str, int] = {}

    for chunk in pd.read_csv(
        csv_path,
        usecols=["conv_id", "turn_index", "author_id", "text",
                 "ts", "time_gap_s", "conv_label", "author_is_predator"],
        chunksize=chunksize,
        dtype={"conv_id": str, "author_id": str, "text": str,
               "conv_label": "int8", "author_is_predator": "int8"},
        low_memory=True,
    ):
        chunk["text"]       = chunk["text"].fillna("")
        chunk["time_gap_s"] = pd.to_numeric(chunk["time_gap_s"], errors="coerce").fillna(0.0)

        for row in chunk.itertuples(index=False):
            cid = str(row.conv_id)
            labels[cid] = int(row.conv_label)
            tmp[cid].append({
                "turn_index":         int(row.turn_index),
                "author_id":          str(row.author_id),
                "text":               str(row.text),
                "ts":                 str(row.ts),
                "time_gap_s":         float(row.time_gap_s),
                "author_is_predator": int(row.author_is_predator),
            })

    index = {}
    for cid, msgs in tmp.items():
        msgs.sort(key=lambda m: m["turn_index"])
        index[cid] = {"label": labels[cid], "messages": msgs}

    logger.info("Loaded %d conversations.", len(index))
    return index


# ---------------------------------------------------------------------------
# Conversation-level splitter
# ---------------------------------------------------------------------------

def split_conversations(
    conv_index: Dict[str, Dict],
    test_size:  float = 0.20,
    val_size:   float = 0.10,
    random_seed: int  = RANDOM_SEED,
) -> Tuple[List[str], List[str], List[str]]:
    """
    CONVERSATION-LEVEL stratified split.
    Returns (train_ids, val_ids, test_ids)
    No window from the same conversation crosses splits.
    """
    all_ids    = list(conv_index.keys())
    all_labels = [conv_index[c]["label"] for c in all_ids]

    # First carve out test set
    trainval_ids, test_ids, trainval_labels, _ = train_test_split(
        all_ids, all_labels,
        test_size=test_size,
        stratify=all_labels,
        random_state=random_seed,
    )
    # Then split remainder into train/val
    val_ratio = val_size / (1.0 - test_size)
    train_ids, val_ids = train_test_split(
        trainval_ids, trainval_labels,
        test_size=val_ratio,
        stratify=trainval_labels,
        random_state=random_seed,
    )[0:2]  # only need ids

    logger.info("Split: train=%d | val=%d | test=%d",
                len(train_ids), len(val_ids), len(test_ids))
    return train_ids, val_ids, test_ids


def get_kfold_splits(
    conv_index: Dict[str, Dict],
    n_splits:   int = 5,
    random_seed: int = RANDOM_SEED,
) -> List[Tuple[List[str], List[str]]]:
    """Stratified k-fold splits at conversation level."""
    all_ids    = np.array(list(conv_index.keys()))
    all_labels = np.array([conv_index[c]["label"] for c in all_ids])
    skf        = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_seed)
    return [
        (all_ids[train_idx].tolist(), all_ids[val_idx].tolist())
        for train_idx, val_idx in skf.split(all_ids, all_labels)
    ]


# ---------------------------------------------------------------------------
# Sliding window generator
# ---------------------------------------------------------------------------

class SpeakerMapper:
    def __init__(self):
        self._map: Dict[str, str] = {}
        self._counter = 0

    def tag(self, author_id: str) -> str:
        if author_id not in self._map:
            self._counter += 1
            self._map[author_id] = f"[SPEAKER_{self._counter}]"
        return self._map[author_id]


def generate_windows(
    conv_index:   Dict[str, Dict],
    conv_ids:     List[str],
    window_size:  int = WINDOW_SIZE,
    stride:       int = STRIDE,
) -> List[Dict]:
    """
    Generate sliding window records for a list of conversation IDs.
    Each window gets: input_text, label, linguistic_features,
                      behavioral_features, conv_id, window_index.
    """
    records = []

    for cid in conv_ids:
        entry    = conv_index[cid]
        messages = entry["messages"]
        label    = entry["label"]
        n        = len(messages)

        if n < window_size:
            windows = [messages]
            starts  = [0]
        else:
            starts  = list(range(0, n - window_size + 1, stride))
            windows = [messages[s:s + window_size] for s in starts]

        total_windows = len(windows)

        for w_idx, (start, window_msgs) in enumerate(zip(starts, windows)):
            # Build speaker-tagged text
            mapper = SpeakerMapper()
            lines  = []
            for msg in window_msgs:
                tag  = mapper.tag(msg["author_id"])
                text = msg["text"].replace("\n", " ").strip()
                lines.append(f"{tag} {text}")
            input_text = " [TURN] ".join(lines)

            # Features
            ling_feats = extract_linguistic_features(input_text)
            beh_feats  = extract_behavioral_features(window_msgs, w_idx, total_windows)

            records.append({
                "conv_id":              cid,
                "window_index":         w_idx,
                "total_windows":        total_windows,
                "first_message_index":  start,         # for early detection curve
                "label":                label,
                "input_text":           input_text,
                "linguistic_features":  ling_feats,
                "behavioral_features":  beh_feats,
            })

    return records


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class GroomingDataset(Dataset):
    def __init__(
        self,
        records:    List[Dict],
        tokenizer,
        max_length: int = MAX_LENGTH,
    ):
        self.records    = records
        self.tokenizer  = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        rec   = self.records[idx]
        enc   = self.tokenizer(
            rec["input_text"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        return {
            "input_ids":             enc["input_ids"].squeeze(0),
            "attention_mask":        enc["attention_mask"].squeeze(0),
            "linguistic_features":   torch.tensor(rec["linguistic_features"],  dtype=torch.float32),
            "behavioral_features":   torch.tensor(rec["behavioral_features"],  dtype=torch.float32),
            "label":                 torch.tensor(rec["label"],                dtype=torch.float32),
            "conv_id":               rec["conv_id"],
            "window_index":          rec["window_index"],
            "first_message_index":   rec["first_message_index"],
        }
