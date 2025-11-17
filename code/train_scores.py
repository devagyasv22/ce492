import scipy
import deepod
import numpy as np
import os
import torch
from deepod.models import ICL
import wfdb
import csv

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
        # self.endpoints_true = np.concatenate((self.af_starts, self.af_ends), axis=-1)

        if self.class_true == 1 or self.class_true == 2:
            self.onset_score_range, self.offset_score_range = self._gen_endpoint_score_range()
        else:
            self.onset_score_range, self.offset_score_range = None, None

    def _load_ref(self):
        sig, fields = wfdb.rdsamp(self.sample_path)
        ann_ref = wfdb.rdann(self.sample_path, 'atr')

        fs = fields['fs']
        length = len(sig)
        sample_descrip = fields['comments']

        beat_loc = np.array(ann_ref.sample) # r-peak locations
        ann_note = np.array(ann_ref.aux_note) # rhythm change flag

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
        """

        """
        onset_range = np.zeros((self.len_sig, ),dtype=float)
        offset_range = np.zeros((self.len_sig, ),dtype=float)
        for i, af_start in enumerate(self.af_starts):
            if self.class_true == 2:
                if max(af_start-1, 0) == 0:
                    onset_range[: self.beat_loc[af_start+2]] += 1
                elif max(af_start-2, 0) == 0:
                    onset_range[self.beat_loc[af_start-1]: self.beat_loc[af_start+2]] += 1
                    onset_range[: self.beat_loc[af_start-1]] += .5
                else:
                    onset_range[self.beat_loc[af_start-1]: self.beat_loc[af_start+2]] += 1
                    onset_range[self.beat_loc[af_start-2]: self.beat_loc[af_start-1]] += .5
                onset_range[self.beat_loc[af_start+2]: self.beat_loc[af_start+3]] += .5
            elif self.class_true == 1:
                onset_range[: self.beat_loc[af_start+2]] += 1
                onset_range[self.beat_loc[af_start+2]: self.beat_loc[af_start+3]] += .5
        for i, af_end in enumerate(self.af_ends):
            if self.class_true == 2:
                if min(af_end+1, len(self.beat_loc)-1) == len(self.beat_loc)-1:
                    offset_range[self.beat_loc[af_end-2]: ] += 1
                elif min(af_end+2, len(self.beat_loc)-1) == len(self.beat_loc)-1:
                    offset_range[self.beat_loc[af_end-2]: self.beat_loc[af_end+1]] += 1
                    offset_range[self.beat_loc[af_end+1]: ] += 0.5
                else:
                    offset_range[self.beat_loc[af_end-2]: self.beat_loc[af_end+1]] += 1
                    offset_range[self.beat_loc[af_end+1]: min(self.beat_loc[af_end+2], self.len_sig-1)] += .5
                offset_range[self.beat_loc[af_end-3]: self.beat_loc[af_end-2]] += .5 
            elif self.class_true == 1:
                offset_range[self.beat_loc[af_end-2]: ] += 1
                offset_range[self.beat_loc[af_end-3]: self.beat_loc[af_end-2]] += .5
        
        return onset_range, offset_range
    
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
    return scores.flatten()

    
DATA_PATH = "/home/stud1/Desktop/nidhi/Devagya/Paraxysmal_data"
test_set = open(os.path.join(DATA_PATH, 'RECORDS'), 'r').read().splitlines()
N=0
P=0
Pa=0
window_size = 10 * 200  # 7680 samples per window
ecg_data_segments=[]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')  # Mac doesn't support CUDA
MODEL_PATH = "model_normal_10.pth"

clf = torch.load(MODEL_PATH, map_location=device, weights_only=False)
#labels=list()
output_csv = "trainscores_10.csv"
with open(output_csv, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Record", "Anomaly_Scores", "Mean_Anomaly_Score"])
    for i in test_set:
        print(i)
        sample_path = os.path.join(DATA_PATH, i)
        sig, _, fs = load_data(sample_path)
        lead2 = sig[:,1]
        d=RefInfo(sample_path)
        try:
            if d.class_true == 0 and N<600:
                num_windows = lead2.shape[0] // window_size  # Ensure full windows
                segs = lead2[:num_windows * window_size].reshape(num_windows, -1)
                ecg_data_segments.append(segs)
                N=N+1
                scores = get_anomaly_scores(segs)
                if scores is not None:
                    mean_score = np.mean(scores)
                    scores_str = ";".join(map(str, scores))
                    writer.writerow([i, scores_str, mean_score])
                    print(f"Saved predictions for {i}")
                else:
                    print(f"No scores computed for {i}")
            
        except: 
            continue




