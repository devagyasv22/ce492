import os
import wfdb
import numpy as np
import torch
import csv
import matplotlib.pyplot as plt

# ===============================================
# Imports from DeepOD (assumes DeepOD is installed)
# ===============================================
from deepod.core.base_model import BaseDeepAD
from deepod.core.networks.base_networks import MLPnet, ConvNet, LinearBlock, get_network

# ===============================================
# Helper Functions and Classes
# ===============================================
def load_data(sample_path):
    sig, fields = wfdb.rdsamp(sample_path)
    length = len(sig)
    fs = fields['fs']
    return sig, length, fs

class RefInfo():
    def __init__(self, sample_path):
        self.sample_path = sample_path
        self.fs, self.len_sig, self.beat_loc, self.af_starts, self.af_ends, self.class_true = self._load_ref()
        self.endpoints_true = np.dstack((self.af_starts, self.af_ends))[0, :, :]
        if self.class_true in [1, 2]:
            self.onset_score_range, self.offset_score_range = self._gen_endpoint_score_range()
        else:
            self.onset_score_range, self.offset_score_range = None, None

    def _load_ref(self):
        sig, fields = wfdb.rdsamp(self.sample_path)
        ann_ref = wfdb.rdann(self.sample_path, 'atr')
        fs = fields['fs']
        length = len(sig)
        sample_descrip = fields['comments']
        beat_loc = np.array(ann_ref.sample)
        ann_note = np.array(ann_ref.aux_note)
        af_start_scripts = np.where((ann_note=='(AFIB') | (ann_note=='(AFL'))[0]
        af_end_scripts = np.where(ann_note=='(N')[0]
        if 'non atrial fibrillation' in sample_descrip:
            class_true = 0
        elif 'persistent atrial fibrillation' in sample_descrip:
            class_true = 1
        elif 'paroxysmal atrial fibrillation' in sample_descrip:
            class_true = 2
        else:
            print('Error: the recording is out of range!')
            return -1
        return fs, length, beat_loc, af_start_scripts, af_end_scripts, class_true
    
    def _gen_endpoint_score_range(self):
        onset_range = np.zeros((self.len_sig,), dtype=float)
        offset_range = np.zeros((self.len_sig,), dtype=float)
        for i, af_start in enumerate(self.af_starts):
            if self.class_true == 2:
                if max(af_start-1, 0) == 0:
                    onset_range[: self.beat_loc[af_start+2]] += 1
                elif max(af_start-2, 0) == 0:
                    onset_range[self.beat_loc[af_start-1]: self.beat_loc[af_start+2]] += 1
                    onset_range[: self.beat_loc[af_start-1]] += 0.5
                else:
                    onset_range[self.beat_loc[af_start-1]: self.beat_loc[af_start+2]] += 1
                    onset_range[self.beat_loc[af_start-2]: self.beat_loc[af_start-1]] += 0.5
                onset_range[self.beat_loc[af_start+2]: self.beat_loc[af_start+3]] += 0.5
            elif self.class_true == 1:
                onset_range[: self.beat_loc[af_start+2]] += 1
                onset_range[self.beat_loc[af_start+2]: self.beat_loc[af_start+3]] += 0.5
        for i, af_end in enumerate(self.af_ends):
            if self.class_true == 2:
                if min(af_end+1, len(self.beat_loc)-1) == len(self.beat_loc)-1:
                    offset_range[self.beat_loc[af_end-2]:] += 1
                elif min(af_end+2, len(self.beat_loc)-1) == len(self.beat_loc)-1:
                    offset_range[self.beat_loc[af_end-2]: self.beat_loc[af_end+1]] += 1
                    offset_range[self.beat_loc[af_end+1]:] += 0.5
                else:
                    offset_range[self.beat_loc[af_end-2]: self.beat_loc[af_end+1]] += 1
                    offset_range[self.beat_loc[af_end+1]: min(self.beat_loc[af_end+2], self.len_sig-1)] += 0.5
                offset_range[self.beat_loc[af_end-3]: self.beat_loc[af_end-2]] += 0.5 
            elif self.class_true == 1:
                offset_range[self.beat_loc[af_end-2]:] += 1
                offset_range[self.beat_loc[af_end-3]: self.beat_loc[af_end-2]] += 0.5
        return onset_range, offset_range

# ===============================================
# Data Processing: Build ECG Segments
# ===============================================
DATA_PATH = "/Users/devagyavats/Downloads/PAF"
test_set = open(os.path.join(DATA_PATH, 'RECORDS'), 'r').read().splitlines()
window_size = 30 * 200  # 7680 samples per window
ecg_data_segments = []
N = 0  # Counter for Normal class

for rec in test_set:
    print(f"Processing record: {rec}")
    sample_path = os.path.join(DATA_PATH, rec)
    try:
        sig, _, fs = load_data(sample_path)
        lead2 = sig[:, 1]
        d = RefInfo(sample_path)
        num_windows = lead2.shape[0] // window_size  # Ensure full windows
        segs = lead2[:num_windows * window_size].reshape(num_windows, -1)
        if d.class_true == 0:
            # For normal class, take only after 600 samples
            if N >= 600:
                ecg_data_segments.append(segs)
            N += 1
        else:
            ecg_data_segments.append(segs)
    except Exception as e:
        print(f"Error processing {sample_path}: {e}")
        continue

test_data = np.vstack(ecg_data_segments)
print("Stacked test data shape:", test_data.shape)  # Expected: (27147, 6000)

# ===============================================
# Model Inference & Event Detection
# ===============================================
MODEL_PATH = "/Users/devagyavats/Downloads/model_normal.pth"
try:
    clf = torch.load(MODEL_PATH, map_location=torch.device("cpu"), weights_only=False)
    if hasattr(clf, "device"):
        clf.device = torch.device("cpu")
    print("Model loaded successfully on CPU!")
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

def get_anomaly_scores(data_array):
    data_tensor = torch.tensor(data_array, dtype=torch.float32).to(torch.device("cpu"))
    with torch.no_grad():
        if hasattr(clf, "decision_function"):
            scores = clf.decision_function(data_tensor)
        elif hasattr(clf, "predict_score"):
            scores = clf.predict_score(data_tensor)
        else:
            print("Model does not have a known inference method (decision_function or predict_score).")
            return None
    return scores.numpy().flatten()

anomaly_scores = get_anomaly_scores(test_data)
if anomaly_scores is None:
    print("No anomaly scores were computed.")
else:
    print("Anomaly scores computed, shape:", anomaly_scores.shape)
    print("First 10 anomaly scores:", anomaly_scores[:10])

def detect_onset_offset(scores, threshold):
    abnormal = scores < threshold
    events = []
    in_event = False
    for i, is_abnormal in enumerate(abnormal):
        if is_abnormal and not in_event:
            onset = i
            in_event = True
        elif not is_abnormal and in_event:
            offset = i - 1
            events.append((onset, offset))
            in_event = False
    if in_event:
        events.append((onset, len(scores) - 1))
    return events

threshold = np.percentile(anomaly_scores, 10)
print("Threshold set at:", threshold)
events = detect_onset_offset(anomaly_scores, threshold)
print("Detected abnormal events (onset, offset indices):")
for onset, offset in events:
    print(f"Onset: {onset}, Offset: {offset}")

output_csv = "predictions.csv"
with open(output_csv, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Record", "Anomaly_Scores", "Mean_Anomaly_Score"])
    for rec in test_set:
        sample_path = os.path.join(DATA_PATH, rec)
        try:
            record = wfdb.rdrecord(sample_path)
            sig = record.p_signal
            lead = sig[:, 1] if sig.shape[1] >= 2 else sig[:, 0]
            num_windows = lead.shape[0] // window_size
            if num_windows == 0:
                print(f"Not enough data in {rec}")
                continue
            segs = lead[:num_windows * window_size].reshape(num_windows, -1)
            scores = get_anomaly_scores(segs)
            if scores is not None:
                mean_score = np.mean(scores)
                scores_str = ";".join(map(str, scores))
                writer.writerow([rec, scores_str, mean_score])
                print(f"Saved predictions for {rec}")
            else:
                print(f"No scores computed for {rec}")
        except Exception as e:
            print(f"Error processing {rec}: {e}")

print(f"Predictions saved to {output_csv}")

plt.figure(figsize=(12, 4))
plt.plot(anomaly_scores, label="Anomaly Score")
plt.axhline(y=threshold, color='red', linestyle='--', label="Threshold")
for onset, offset in events:
    plt.axvspan(onset, offset, color='orange', alpha=0.3)
plt.xlabel("Window Index")
plt.ylabel("Anomaly Score")
plt.title("Anomaly Scores and Detected Abnormal Events")
plt.legend()
plt.show()
