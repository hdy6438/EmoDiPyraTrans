# This is the processing script of DREAMER dataset
import os.path as osp

import numpy as np
import scipy.io as sio

from base.prepare_data import PrepareData


class DREAMER(PrepareData):
    """Prepare DREAMER EEG data."""

    SOURCE_SAMPLING_RATE = 128
    TRIAL_DURATION_SECONDS = 60
    NUM_SUBJECTS = 23
    NUM_TRIALS = 18
    NUM_EEG_CHANNELS = 14

    def __init__(self, args):
        super(DREAMER, self).__init__(args)

        self.original_order = [
            'AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1',
            'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'
        ]
        self.graph_idx = self.get_graph_index(args.graph_type)

        configured_channels = getattr(args, 'num_channel', len(self.graph_idx))
        if configured_channels != len(self.graph_idx):
            raise ValueError(
                'graph_type={} uses {} channels, but num_channel={}. '
                'Please keep the data and model channel counts consistent.'.format(
                    args.graph_type, len(self.graph_idx), configured_channels
                )
            )

        if int(self.args.sampling_rate) != self.SOURCE_SAMPLING_RATE:
            raise ValueError(
                'DREAMER EEG is sampled at {} Hz, but sampling_rate={} was requested. '
                'Please resample the source data first or set --sampling-rate {}.'.format(
                    self.SOURCE_SAMPLING_RATE,
                    self.args.sampling_rate,
                    self.SOURCE_SAMPLING_RATE
                )
            )

        if self.args.data_format == 'raw':
            self.filter_bank = [[1, 45]]
            self.filter_allowance = [[0.2, 2]]
        else:
            self.filter_bank = [
                [1, 4], [4, 8], [8, 12],
                [12, 16], [16, 20], [20, 28], [30, 45]
            ]
            self.filter_allowance = [[0.2, 2]] + [[2, 2]] * 6

        self.label_index = {
            'V': 4,
            'A': 5,
            'D': 6,
        }

    def get_graph_index(self, graph_type):
        graph_type = str(graph_type).upper()
        if graph_type in {'BL', 'O', 'ORIGINAL'}:
            return self.original_order
        raise ValueError(
            'Unsupported DREAMER graph_type: {}. Supported values are BL, O and ORIGINAL.'.format(
                graph_type
            )
        )

    def _resolve_mat_path(self):
        candidates = [
            self.data_path,
            osp.join(self.data_path, 'DREAMER.mat'),
            osp.join(self.data_path, 'DREAMER', 'DREAMER.mat'),
        ]
        for path in candidates:
            if osp.isfile(path):
                return path
        raise FileNotFoundError(
            'Cannot find DREAMER.mat. Checked: {}'.format(', '.join(candidates))
        )

    def _load_mat(self):
        mat_path = self._resolve_mat_path()
        print('Loading file: {}'.format(mat_path))
        mat = sio.loadmat(mat_path)
        if 'DREAMER' not in mat:
            raise KeyError('DREAMER.mat must contain key "DREAMER".')
        return mat['DREAMER'][0][0]

    def process_data(self, trials):
        trials = np.asarray(trials, dtype=np.float32)
        if trials.ndim != 3:
            raise ValueError(
                'DREAMER trials should have shape (trial, time, channel), got {}.'.format(
                    trials.shape
                )
            )
        if trials.shape[-1] != self.NUM_EEG_CHANNELS:
            raise ValueError(
                'DREAMER EEG should have {} channels, got {}.'.format(
                    self.NUM_EEG_CHANNELS, trials.shape[-1]
                )
            )

        trials = np.transpose(trials, (0, 2, 1))
        trials = self.reorder_channel(
            data=trials,
            graph_type=self.args.graph_type,
            graph_idx=self.graph_idx
        )
        trials = np.asarray(trials, dtype=np.float32)
        trials = np.transpose(trials, (0, 2, 1))
        return [np.asarray(trial, dtype=np.float32) for trial in trials]

    def process_rating(self, scores):
        scores = np.asarray(scores).reshape(-1)
        if self.label_type not in self.label_index:
            raise ValueError(
                'Unsupported DREAMER label_type: {}. Use A, V or D.'.format(
                    self.label_type
                )
            )
        if self.args.num_class != 2:
            raise NotImplementedError(
                'DREAMER preprocessing currently supports binary classification only.'
            )

        threshold = float(getattr(self.args, 'label_threshold', 3.0))
        label = np.where(scores <= threshold, 0, 1).astype(np.int64)
        print('Binary label generated with threshold {}.'.format(threshold))
        return label

    def load_data_per_subject(self, sub):
        sub = int(sub)
        if sub < 0 or sub >= self.NUM_SUBJECTS:
            raise IndexError(
                'DREAMER subject index {} is out of range [0, {}].'.format(
                    sub, self.NUM_SUBJECTS - 1
                )
            )

        dreamer = self._load_mat()
        eeg_channel_names = [item[0] for item in list(dreamer[3])[0]]

        if len(eeg_channel_names) != self.NUM_EEG_CHANNELS:
            raise ValueError(
                'Unexpected DREAMER channel count {} (expected {}).'.format(
                    len(eeg_channel_names), self.NUM_EEG_CHANNELS
                )
            )

        subject_info = dreamer[0][0][sub][0][0]
        target_samples = int(self.TRIAL_DURATION_SECONDS * self.SOURCE_SAMPLING_RATE)
        eeg_trials = []
        for trial_idx in range(self.NUM_TRIALS):
            trial = subject_info[2][0][0][1][trial_idx][0]
            trial = np.asarray(trial, dtype=np.float32)
            if trial.shape[0] < target_samples:
                raise ValueError(
                    'DREAMER subject {} trial {} has {} samples, shorter than the '
                    'requested last {}s ({} samples).'.format(
                        sub,
                        trial_idx,
                        trial.shape[0],
                        self.TRIAL_DURATION_SECONDS,
                        target_samples
                    )
                )
            trial = trial[-target_samples:, :]
            eeg_trials.append(trial)

        eeg_trials = np.stack(eeg_trials, axis=0)
        data = self.process_data(eeg_trials)

        score_index = self.label_index[self.label_type]
        scores = [subject_info[score_index][trial_idx][0] for trial_idx in range(self.NUM_TRIALS)]
        label = self.process_rating(scores)

        if len(data) != len(label):
            raise ValueError(
                'DREAMER data/label trial counts differ: {} versus {}.'.format(
                    len(data), len(label)
                )
            )

        return data, label

    def _prepare_feature_trials(self, data):
        feature_type = self.args.data_format
        prepared = []

        if feature_type in {'PSD', 'rPSD'}:
            for trial in data:
                trial = np.asarray(trial)
                if trial.ndim == 2:
                    trial = trial[np.newaxis, np.newaxis, ...]
                elif trial.ndim == 3:
                    trial = trial[:, np.newaxis, ...]
                elif trial.ndim != 4:
                    raise ValueError(
                        '{} expects trial shape [segment, sequence, time, channel], got {}.'.format(
                            feature_type, trial.shape
                        )
                    )
                prepared.append(trial)
            return prepared

        if feature_type in {'DE', 'power', 'rpower'}:
            for trial in data:
                trial = np.asarray(trial)
                if trial.ndim == 3:
                    trial = trial[np.newaxis, np.newaxis, ...]
                elif trial.ndim == 4:
                    trial = trial[:, np.newaxis, ...]
                elif trial.ndim != 5:
                    raise ValueError(
                        '{} expects band-filtered trial shape '
                        '[segment, sequence, time, channel, band], got {}.'.format(
                            feature_type, trial.shape
                        )
                    )
                prepared.append(trial)
            return prepared

        raise NotImplementedError(
            'DREAMER feature type {} is not implemented by base.prepare_data. '
            'Supported feature types are DE, power, rpower, PSD and rPSD.'.format(
                feature_type
            )
        )

    def _format_raw_trials(self, data):
        raw_trials = []
        for trial in data:
            trial = np.asarray(trial)
            if trial.ndim >= 3 and trial.shape[-1] == 1:
                trial = np.squeeze(trial, axis=-1)

            if trial.ndim == 2:
                trial = trial.T[np.newaxis, np.newaxis, ...]
            elif trial.ndim == 3:
                trial = np.transpose(trial, (0, 2, 1))[:, np.newaxis, ...]
            elif trial.ndim == 4:
                trial = np.transpose(trial, (0, 1, 3, 2))
            else:
                raise ValueError(
                    'Unsupported DREAMER raw trial shape: {}.'.format(trial.shape)
                )
            raw_trials.append(np.asarray(trial, dtype=np.float32))
        return raw_trials

    @staticmethod
    def _wrap_trial_labels(label):
        return [np.asarray([item], dtype=np.int64) for item in label]

    @staticmethod
    def _validate_prepared_trials(data, label):
        if len(data) != len(label):
            raise ValueError(
                'Prepared DREAMER trial counts differ: {} data trials and {} label trials.'.format(
                    len(data), len(label)
                )
            )
        for trial_index, (trial_data, trial_label) in enumerate(zip(data, label)):
            if trial_data.shape[0] != trial_label.shape[0]:
                raise ValueError(
                    'Prepared DREAMER trial {} has {} samples but {} labels.'.format(
                        trial_index, trial_data.shape[0], trial_label.shape[0]
                    )
                )

    @staticmethod
    def _drop_abnormal_windows(data, label):
        data_clean = []
        label_clean = []
        dropped_windows = 0

        for trial_index, (trial_data, trial_label) in enumerate(zip(data, label)):
            arr = np.asarray(trial_data, dtype=np.float32)
            lbl = np.asarray(trial_label)

            if arr.shape[0] != lbl.shape[0]:
                raise ValueError(
                    'DREAMER trial {} has {} windows but {} labels before cleaning.'.format(
                        trial_index, arr.shape[0], lbl.shape[0]
                    )
                )

            flat = arr.reshape(arr.shape[0], -1)
            keep_mask = np.isfinite(flat).all(axis=1)
            drop_count = int((~keep_mask).sum())
            dropped_windows += drop_count

            if not np.any(keep_mask):
                raise ValueError(
                    'DREAMER trial {} has no valid windows after dropping NaN/Inf windows.'.format(
                        trial_index
                    )
                )

            data_clean.append(arr[keep_mask])
            label_clean.append(lbl[keep_mask])

        if dropped_windows > 0:
            print('DREAMER sanitize: dropped {} abnormal windows (NaN/Inf).'.format(dropped_windows))
        return data_clean, label_clean

    @staticmethod
    def _drop_degenerate_raw_windows(data, label, eps=1e-12):
        data_clean = []
        label_clean = []
        dropped_segments = 0

        for trial_index, (trial_data, trial_label) in enumerate(zip(data, label)):
            arr = np.asarray(trial_data, dtype=np.float32)
            lbl = np.asarray(trial_label)

            if arr.ndim == 4:
                std_tc = np.std(arr, axis=-2)
                degenerate_seq = np.any(std_tc <= eps, axis=-1)
                keep_mask = ~np.any(degenerate_seq, axis=1)
            elif arr.ndim == 3:
                std_tc = np.std(arr, axis=-2)
                keep_mask = ~np.any(std_tc <= eps, axis=-1)
            else:
                keep_mask = np.ones(arr.shape[0], dtype=bool)

            if arr.shape[0] != lbl.shape[0]:
                raise ValueError(
                    'DREAMER trial {} has {} segments but {} labels before raw filtering.'.format(
                        trial_index, arr.shape[0], lbl.shape[0]
                    )
                )

            dropped_here = int((~keep_mask).sum())
            dropped_segments += dropped_here

            if not np.any(keep_mask):
                raise ValueError(
                    'DREAMER trial {} has no valid segments after dropping zero-variance raw windows.'.format(
                        trial_index
                    )
                )

            data_clean.append(arr[keep_mask])
            label_clean.append(lbl[keep_mask])

        if dropped_segments > 0:
            print('DREAMER raw filter: dropped {} degenerate segments (zero-variance channel).'.format(dropped_segments))
        return data_clean, label_clean

    def create_dataset(self, subject_list, split=False, sub_split=False,
                       feature=False, band_pass_first=True):
        feature_type = self.args.data_format

        if feature_type == 'raw' and feature:
            raise ValueError('Raw DREAMER input must use --extract-feature 0.')
        if feature_type != 'raw' and not feature:
            raise ValueError(
                '{} input requires --extract-feature 1 in this project.'.format(
                    feature_type
                )
            )
        if feature and feature_type in {'PSD', 'rPSD'} and band_pass_first:
            raise ValueError(
                '{} computes its own frequency bands; set band_pass_first=False.'.format(
                    feature_type
                )
            )
        if feature and feature_type in {'DE', 'power', 'rpower'} and not band_pass_first:
            raise ValueError(
                '{} requires filter-bank data; set band_pass_first=True.'.format(
                    feature_type
                )
            )

        for sub in subject_list:
            data_, label_ = self.load_data_per_subject(sub)

            if band_pass_first:
                data_ = self.get_filter_banks(
                    data=data_,
                    fs=self.args.sampling_rate,
                    cut_frequency=self.filter_bank,
                    allowance=self.filter_allowance
                )

            if split:
                sub_segment = int(getattr(self.args, 'sub_segment', 0)) if sub_split else 0
                sub_overlap = float(getattr(self.args, 'sub_overlap', 0.0)) if sub_segment else 0.0
                data_, label_ = self.split_trial(
                    data=data_,
                    label=label_,
                    segment_length=self.args.segment,
                    overlap=self.args.overlap,
                    sampling_rate=self.args.sampling_rate,
                    sub_segment=sub_segment,
                    sub_overlap=sub_overlap
                )
            else:
                label_ = self._wrap_trial_labels(label_)

            if feature and feature_type in {'PSD', 'rPSD'}:
                data_, label_ = self._drop_degenerate_raw_windows(data_, label_)

            if feature:
                data_ = self._prepare_feature_trials(data_)
                data_ = self.get_features(
                    data=data_,
                    feature_type=feature_type
                )
                data_ = [np.asarray(trial, dtype=np.float32) for trial in data_]
            else:
                data_ = self._format_raw_trials(data_)

            data_, label_ = self._drop_abnormal_windows(data_, label_)

            label_ = [np.asarray(trial, dtype=np.int64) for trial in label_]
            self._validate_prepared_trials(data_, label_)

            sample_shape = data_[0].shape if data_ else None
            sample_count = sum(trial.shape[0] for trial in data_)
            print(
                'Data and label for sub{} prepared: {} samples, trial shape {}.'.format(
                    sub, sample_count, sample_shape
                )
            )
            self.save(data_, label_, sub)
