# This is the processing script of DEAP dataset
import os.path as osp
import pickle

import numpy as np
import scipy.io as sio

from base.prepare_data import PrepareData


class DEAP(PrepareData):
    """Prepare the official preprocessed DEAP EEG files for this project.

    The class accepts either the MATLAB release (``s01.mat``) or the Python
    release (``s01.dat``). It converts each trial to the shapes expected by
    ``base.cross_validation.CrossValidation`` and the project models.
    """

    SOURCE_SAMPLING_RATE = 128
    NUM_SUBJECTS = 32
    NUM_EEG_CHANNELS = 32

    def __init__(self, args):
        super(DEAP, self).__init__(args)

        self.original_order = [
            'Fp1', 'AF3', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7',
            'CP5', 'CP1', 'P3', 'P7', 'PO3', 'O1', 'Oz', 'Pz',
            'Fp2', 'AF4', 'Fz', 'F4', 'F8', 'FC6', 'FC2', 'Cz',
            'C4', 'T8', 'CP6', 'CP2', 'P4', 'P8', 'PO4', 'O2'
        ]
        self.TS = [
            'Fp1', 'AF3', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7',
            'CP5', 'CP1', 'P3', 'P7', 'PO3', 'O1',
            'Fp2', 'AF4', 'F4', 'F8', 'FC6', 'FC2', 'C4', 'T8',
            'CP6', 'CP2', 'P4', 'P8', 'PO4', 'O2'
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

        if self.args.sampling_rate != self.SOURCE_SAMPLING_RATE:
            raise ValueError(
                'Official preprocessed DEAP files are sampled at {} Hz, but '
                'sampling_rate={} was requested. Resample the files first or '
                'set --sampling-rate {}.'.format(
                    self.SOURCE_SAMPLING_RATE,
                    self.args.sampling_rate,
                    self.SOURCE_SAMPLING_RATE
                )
            )

        # Official preprocessed DEAP EEG has already been filtered to 4-45 Hz.
        if self.args.data_format == 'raw':
            self.filter_bank = [[4, 45]]
            self.filter_allowance = [[2, 2]]
        else:
            self.filter_bank = [
                [4, 8], [8, 12], [12, 16],
                [16, 20], [20, 28], [30, 45]
            ]
            self.filter_allowance = [[2, 2]] * len(self.filter_bank)

        self.label_index = {
            'V': 0,
            'A': 1,
            'D': 2,
            'L': 3,
        }

    def get_graph_index(self, graph_type):
        """Return the EEG channel order used by the selected graph."""
        graph_type = str(graph_type).upper()
        if graph_type in {'BL', 'O', 'ORIGINAL'}:
            return self.original_order
        if graph_type == 'TS':
            return self.TS
        raise ValueError(
            'Unsupported DEAP graph_type: {}. Supported values are BL, O and TS.'.format(
                graph_type
            )
        )

    def _load_subject_file(self, sub):
        """Load one official DEAP preprocessed subject file."""
        sub = int(sub)
        if sub < 0 or sub >= self.NUM_SUBJECTS:
            raise IndexError(
                'DEAP subject index {} is out of range [0, {}].'.format(
                    sub, self.NUM_SUBJECTS - 1
                )
            )

        sub_code = 's{:02d}'.format(sub + 1)
        data_source = str(getattr(self.args, 'data_source', 'auto')).lower()
        if data_source not in {'auto', 'matlab', 'python'}:
            raise ValueError(
                'Unsupported data_source: {}. Use auto, matlab or python.'.format(
                    data_source
                )
            )

        matlab_candidates = [
            osp.join(self.data_path, 'data_preprocessed_matlab', sub_code + '.mat'),
            osp.join(self.data_path, sub_code + '.mat'),
        ]
        python_candidates = [
            osp.join(self.data_path, 'data_preprocessed_python', sub_code + '.dat'),
            osp.join(self.data_path, sub_code + '.dat'),
        ]

        candidates = []
        if data_source in {'auto', 'matlab'}:
            candidates.extend(('matlab', path) for path in matlab_candidates)
        if data_source in {'auto', 'python'}:
            candidates.extend(('python', path) for path in python_candidates)

        for source_type, path in candidates:
            if not osp.isfile(path):
                continue

            print('Loading file: {}'.format(path))
            if source_type == 'matlab':
                dataset = sio.loadmat(path)
            else:
                with open(path, 'rb') as file:
                    dataset = pickle.load(file, encoding='latin1')

            if 'data' not in dataset or 'labels' not in dataset:
                raise KeyError(
                    'DEAP file {} must contain both data and labels.'.format(path)
                )
            return np.asarray(dataset['data']), np.asarray(dataset['labels'])

        expected = [path for _, path in candidates]
        raise FileNotFoundError(
            'Cannot find DEAP subject {} under {}. Checked: {}'.format(
                sub_code, self.data_path, ', '.join(expected)
            )
        )

    def process_data(self, data):
        """Select EEG channels, remove baseline, reorder, and return trials.

        Input shape is ``(trial, channel, time)``. Returned trials have shape
        ``(time, channel)`` so they can be consumed by ``PrepareData``.
        """
        data = np.asarray(data)
        if data.ndim != 3:
            raise ValueError(
                'DEAP data should have shape (trial, channel, time), got {}.'.format(
                    data.shape
                )
            )
        if data.shape[1] < self.NUM_EEG_CHANNELS:
            raise ValueError(
                'DEAP data contains {} channels; at least {} EEG channels are required.'.format(
                    data.shape[1], self.NUM_EEG_CHANNELS
                )
            )

        data = data[:, :self.NUM_EEG_CHANNELS, :]

        if bool(getattr(self.args, 'drop_baseline', True)):
            baseline_points = 3 * self.SOURCE_SAMPLING_RATE
            if data.shape[-1] <= baseline_points:
                raise ValueError(
                    'DEAP trial length {} is not longer than the {}-sample baseline.'.format(
                        data.shape[-1], baseline_points
                    )
                )
            data = data[:, :, baseline_points:]

        data = self.reorder_channel(
            data=data,
            graph_type=self.args.graph_type,
            graph_idx=self.graph_idx
        )
        data = np.asarray(data)
        data = np.moveaxis(data, 1, 2)
        return [np.asarray(trial, dtype=np.float32) for trial in data]

    def process_rating(self, labels):
        """Select one DEAP rating dimension and generate binary labels."""
        labels = np.asarray(labels)
        if labels.ndim != 2 or labels.shape[1] < 4:
            raise ValueError(
                'DEAP labels should have shape (trial, 4), got {}.'.format(
                    labels.shape
                )
            )
        if self.label_type not in self.label_index:
            raise ValueError(
                'Unsupported DEAP label_type: {}. Use A, V, D or L.'.format(
                    self.label_type
                )
            )
        if self.args.num_class != 2:
            raise NotImplementedError(
                'DEAP preprocessing currently supports binary classification only.'
            )

        scores = labels[:, self.label_index[self.label_type]]
        threshold = float(getattr(self.args, 'label_threshold', 5.0))
        label = np.where(scores <= threshold, 0, 1).astype(np.int64)
        print('Binary label generated with threshold {}.'.format(threshold))
        return label

    def load_data_per_subject(self, sub):
        """Load and preprocess one 0-based DEAP subject."""
        data, labels = self._load_subject_file(sub)
        if data.shape[0] != labels.shape[0]:
            raise ValueError(
                'DEAP data/label trial counts differ: {} versus {}.'.format(
                    data.shape[0], labels.shape[0]
                )
            )

        data = self.process_data(data)
        label = self.process_rating(labels)
        return data, label

    def sliding_window(self, data, window_length, overlap):
        """Split data into complete windows, including an exact final window."""
        window_length = int(window_length)
        overlap = float(overlap)
        if window_length <= 0:
            raise ValueError('window_length must be positive.')
        if overlap < 0 or overlap >= 1:
            raise ValueError('overlap must satisfy 0 <= overlap < 1.')
        if data.shape[0] < window_length:
            raise ValueError(
                'Window length {} exceeds trial length {}.'.format(
                    window_length, data.shape[0]
                )
            )

        step = int(round(window_length * (1 - overlap)))
        if step <= 0:
            raise ValueError(
                'The overlap {} makes the sliding-window step zero.'.format(overlap)
            )

        starts = range(0, data.shape[0] - window_length + 1, step)
        windows = [data[start:start + window_length] for start in starts]
        return np.stack(windows, axis=0)

    def _prepare_feature_trials(self, data):
        """Add missing segment/sequence axes required by get_features."""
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
            'DEAP feature type {} is not implemented by base.prepare_data. '
            'Supported feature types are DE, power, rpower, PSD and rPSD.'.format(
                feature_type
            )
        )

    def _format_raw_trials(self, data):
        """Convert raw windows to [segment, sequence, channel, time]."""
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
                    'Unsupported DEAP raw trial shape: {}.'.format(trial.shape)
                )
            raw_trials.append(np.asarray(trial, dtype=np.float32))
        return raw_trials

    @staticmethod
    def _wrap_trial_labels(label):
        """Represent one unsplit trial as one sample for CrossValidation."""
        return [np.asarray([item], dtype=np.int64) for item in label]

    @staticmethod
    def _validate_prepared_trials(data, label):
        if len(data) != len(label):
            raise ValueError(
                'Prepared DEAP trial counts differ: {} data trials and {} label trials.'.format(
                    len(data), len(label)
                )
            )
        for trial_index, (trial_data, trial_label) in enumerate(zip(data, label)):
            if trial_data.shape[0] != trial_label.shape[0]:
                raise ValueError(
                    'Prepared DEAP trial {} has {} samples but {} labels.'.format(
                        trial_index, trial_data.shape[0], trial_label.shape[0]
                    )
                )

    def create_dataset(self, subject_list, split=False, sub_split=False,
                       feature=False, band_pass_first=True):
        """Create and save one processed ``.pkl`` file per subject."""
        feature_type = self.args.data_format

        if feature_type == 'raw' and feature:
            raise ValueError('Raw DEAP input must use --extract-feature 0.')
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
                sub_overlap = float(getattr(self.args, 'sub_overlap', 0.0)) if sub_segment > 0 else 0.0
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

            if feature:
                data_ = self._prepare_feature_trials(data_)
                data_ = self.get_features(
                    data=data_,
                    feature_type=feature_type
                )
                data_ = [np.asarray(trial, dtype=np.float32) for trial in data_]
            else:
                data_ = self._format_raw_trials(data_)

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