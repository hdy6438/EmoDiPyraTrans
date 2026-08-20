# This is the processing script of the new_datas dataset.
import os

import h5py
import numpy as np

from base.prepare_data import PrepareData


class NewDatas(PrepareData):
    GROUP_DIRS = {
        'HC': '正常人',
        'DEP': '抑郁症患者',
    }

    SUBJECT_FILES = {
        'HC': [
            'HC1003timedata.mat', 'HC1005timedata.mat', 'HC1006timedata.mat', 'HC1007timedata.mat',
            'HC1010timedata.mat', 'HC1011timedata.mat', 'HC1013timedata.mat', 'HC1014timedata.mat',
            'HC1015timedata.mat', 'HC1016timedata.mat', 'HC1017timedata.mat', 'HC1018timedata.mat',
            'HC1019timedata.mat', 'HC1021timedata.mat', 'HC1022timedata.mat', 'HC1024timedata.mat',
            'HC1025timedata.mat', 'HC1026timedata.mat', 'HC1028timedata.mat', 'HC1029timedata.mat',
            'HC1032timedata.mat', 'HC1033timedata.mat', 'HC1034timedata.mat', 'HC1035timedata.mat',
            'HC1038timedata.mat', 'HC1039timedata.mat', 'HC1040timedata.mat', 'HC1042timedata.mat',
            'HC1046timedata.mat', 'HC1047timedata.mat', 'HC1048timedata.mat', 'HC1049timedata.mat',
            'HC1050timedata.mat', 'HC1051timedata.mat', 'HC1053timedata.mat', 'HC1054timedata.mat',
            'HC1056timedata.mat', 'HC1057timedata.mat', 'HC1067timedata.mat', 'HC1068timedata.mat',
        ],
        'DEP': [
            'DEP1003timedata.mat', 'DEP1008timedata.mat', 'DEP1010timedata.mat', 'DEP1011timedata.mat',
            'DEP1015timedata.mat', 'DEP1016timedata.mat', 'DEP1018timedata.mat', 'DEP1019timedata.mat',
            'DEP1021timedata.mat', 'DEP1022timedata.mat', 'DEP1023timedata.mat', 'DEP1024timedata.mat',
            'DEP1025timedata.mat', 'DEP1027timedata.mat', 'DEP1028timedata.mat', 'DEP1030timedata.mat',
            'DEP1031timedata.mat', 'DEP1032timedata.mat', 'DEP1033timedata.mat', 'DEP1034timedata.mat',
        ],
    }

    EMOTION_KEYS = (
        ('EEG_data_neu', 0),
        ('EEG_data_pos', 1),
    )

    def __init__(self, args):
        super(NewDatas, self).__init__(args)
        self.original_order = [
            'FP1', 'FP2', 'F7', 'F3', 'FZ', 'F4', 'F8', 'FT7', 'FC3', 'FCZ',
            'FC4', 'FT8', 'T3', 'C3', 'CZ', 'C4', 'T4', 'TP7', 'CP3', 'CPZ',
            'CP4', 'TP8', 'T5', 'P3', 'PZ', 'P4', 'T6', 'O1', 'OZ', 'O2'
        ]
        self.graph_idx = self.get_graph_index(args.graph_type)
        self.filter_bank = [[1, 45]] if self.args.data_format == 'raw' else [
            [1, 4], [4, 8], [8, 12], [12, 16], [16, 20], [20, 28], [30, 45]
        ]
        self.filter_allowance = [[0.2, 2]] if self.args.data_format == 'raw' else [
            [0.2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]
        ]
        self.group = args.group
        self.subject_files = self.SUBJECT_FILES[self.group]

    def get_graph_index(self, graph_type):
        """
        This function gets the graph index according to the graph_type.
        """
        if graph_type == 'BL':
            graph_idx = self.original_order
        else:
            print("Unknown graph type!")
            graph_idx = None
        return graph_idx

    def _load_mat_variable(self, subject_path, key):
        """
        Load a variable from MATLAB v7.3/HDF5 .mat files.
        """
        with h5py.File(subject_path, 'r') as mat:
            return np.array(mat[key])

    def _to_time_channel(self, data, subject_path, key):
        data = np.asarray(data)
        data = np.squeeze(data)
        if np.iscomplexobj(data):
            data = np.real(data)

        if data.ndim != 2:
            raise ValueError(
                '{} in {} should be a 2-D EEG matrix, but got shape {}'.format(
                    key, subject_path, data.shape
                )
            )

        if data.shape[0] == self.args.num_channel:
            data = data.T
        elif data.shape[1] == self.args.num_channel:
            pass
        else:
            raise ValueError(
                '{} in {} should contain {} channels, but got shape {}'.format(
                    key, subject_path, self.args.num_channel, data.shape
                )
            )
        return data.astype(np.float32, copy=False)

    def _split_emotion_trials(self, data, label, subject_path, key):
        trials_per_emotion = int(self.args.trials_per_emotion)
        if trials_per_emotion <= 0:
            raise ValueError('--trials-per-emotion must be greater than 0')

        configured_samples = int(round(self.args.trial_duration * self.args.sampling_rate))
        if configured_samples > 0:
            samples_per_trial = configured_samples
        else:
            samples_per_trial = data.shape[0] // trials_per_emotion

        expected_samples = samples_per_trial * trials_per_emotion
        if data.shape[0] < expected_samples:
            raise ValueError(
                '{} in {} has {} samples, fewer than expected {}'.format(
                    key, subject_path, data.shape[0], expected_samples
                )
            )

        if data.shape[0] > expected_samples:
            data = data[:expected_samples]

        trials = []
        labels = []
        for trial_id in range(trials_per_emotion):
            start = trial_id * samples_per_trial
            end = start + samples_per_trial
            trials.append(data[start:end])
            labels.append(label)
        return trials, labels

    def load_data_per_subject(self, sub):
        """
        Load one subject's EEG data.

        Returns
        -------
        data: list of 8 trials shaped (time, channel)
        label: ndarray shaped (8,), 0 for neutral and 1 for positive
        """
        subject_path = os.path.join(
            self.data_path, '数据', self.GROUP_DIRS[self.group], self.subject_files[int(sub)]
        )
        data = []
        label = []

        for key, emotion_label in self.EMOTION_KEYS:
            emotion_data = self._load_mat_variable(subject_path, key)
            emotion_data = self._to_time_channel(emotion_data, subject_path, key)
            trials, labels = self._split_emotion_trials(
                emotion_data, emotion_label, subject_path, key
            )
            data.extend(trials)
            label.extend(labels)

        data = np.asarray(data)
        data = np.moveaxis(data, -1, 1)
        data = self.reorder_channel(data=data, graph_type=self.args.graph_type, graph_idx=self.graph_idx)
        data = np.asarray(data)
        data = np.moveaxis(data, -1, 1)
        data = list(data)
        label = np.asarray(label, dtype=np.int64)
        return data, label

    def create_dataset(self, subject_list, split=False, sub_split=False, feature=False, band_pass_first=True):
        """
        Parameters
        ----------
        subject_list: the subjects need to be processed
        split: (bool) whether to split one trial's data into shorter segments
        sub_split: (bool) whether to split one segment into shorter sub-segments
        feature: (bool) whether to extract features or not
        """
        for sub in subject_list:
            data_, label_ = self.load_data_per_subject(sub)

            if band_pass_first:
                data_ = self.get_filter_banks(
                    data=data_, fs=self.args.sampling_rate,
                    cut_frequency=self.filter_bank, allowance=self.filter_allowance
                )

            if split:
                if self.args.sub_segment > 0:
                    assert sub_split > 0, "Please set the sub-split as 1 to split the segment into sub-segment"
                data_, label_ = self.split_trial(
                    data=data_, label=label_, segment_length=self.args.segment,
                    overlap=self.args.overlap, sampling_rate=self.args.sampling_rate,
                    sub_segment=self.args.sub_segment, sub_overlap=self.args.sub_overlap
                )

            if feature:
                data_ = self.get_features(
                    data=data_, feature_type=self.args.data_format
                )
            else:
                data_squeezed = []
                for trial in data_:
                    trial = np.asarray(trial)
                    if trial.ndim > 0 and trial.shape[-1] == 1:
                        trial = np.squeeze(trial, axis=-1)
                    if self.args.data_format == 'raw':
                        trial = np.swapaxes(trial, -1, -2)
                    data_squeezed.append(trial)
                data_ = data_squeezed

            print('Data and label for {} sub{} prepared!'.format(self.group, sub))
            self.save(data_, label_, sub)
