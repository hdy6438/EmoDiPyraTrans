# This is the processing script of MAHNOB-HCI dataset
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from base.prepare_data import PrepareData


class MAHNOB_HCI(PrepareData):
    def __init__(self, args):
        super(MAHNOB_HCI, self).__init__(args)
        self.original_order = [
            'Fp1', 'AF3', 'F3', 'F7', 'FC5', 'FC1', 'C3', 'T7', 'CP5', 'CP1', 'P3', 'P7', 'PO3', 'O1', 'Oz', 'Pz',
            'Fp2', 'AF4', 'Fz', 'F4', 'F8', 'FC6', 'FC2', 'Cz', 'C4', 'T8', 'CP6', 'CP2', 'P4', 'P8', 'PO4', 'O2'
        ]
        self.drop_channels = [
            'EXG1', 'EXG2', 'EXG3', 'EXG4', 'EXG5', 'EXG6', 'EXG7', 'EXG8', 'GSR1', 'GSR2', 'Erg1', 'Erg2', 'Resp', 'Temp', 'Status'
        ]
        self.graph_idx = self.get_graph_index(args.graph_type)
        self.filter_bank = [[1, 4], [4, 8], [8, 12], [12, 16], [16, 20], [20, 28], [30, 45]]
        self.filter_allowance = [[0.2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2], [2, 2]]
        self.preprocessing_band = [0.3, 45]
        self.crop_head = 30
        self.crop_tail = 30
        self.label_map = {'A': 'feltArsl', 'V': 'feltVlnc'}
        self.sessions_by_subject = self._build_session_index()
        self.subject_ids = [
            subject_id for subject_id in sorted(self.sessions_by_subject.keys())
            if any(self.process_rating(session['attrs']) is not None
                   for session in self.sessions_by_subject[subject_id])
        ]

    def get_graph_index(self, graph_type):
        """
        This function get the graph index according to the graph_type
        """
        if graph_type == 'BL':
            graph_idx = self.original_order
        else:
            print("Unknown graph type!")
            graph_idx = None
        return graph_idx

    def _build_session_index(self):
        sessions_root = Path(self.data_path) / 'Sessions'
        if not sessions_root.exists():
            raise FileNotFoundError('Cannot find MAHNOB-HCI Sessions directory: {}'.format(sessions_root))

        sessions_by_subject = {}
        for session_xml in sessions_root.glob('*/session.xml'):
            root = ET.parse(session_xml).getroot()
            if root.attrib.get('experimentType') != 'emotion elicitation':
                continue
            if root.attrib.get('isStim') != '1':
                continue

            subject = root.find('subject')
            if subject is None or 'id' not in subject.attrib:
                continue

            bdf_name = None
            for track in root.findall('track'):
                if track.attrib.get('type') == 'Physiological':
                    bdf_name = track.attrib.get('filename')
                    break
            if bdf_name is None:
                bdf_files = sorted(session_xml.parent.glob('*.bdf'))
                if not bdf_files:
                    continue
                bdf_path = bdf_files[0]
            else:
                bdf_path = session_xml.parent / bdf_name
                if not bdf_path.exists():
                    continue

            subject_id = int(subject.attrib['id'])
            session_id = int(root.attrib.get('sessionId', session_xml.parent.name))
            sessions_by_subject.setdefault(subject_id, []).append({
                'session_id': session_id,
                'xml_path': session_xml,
                'bdf_path': bdf_path,
                'attrs': dict(root.attrib),
            })

        for subject_id in sessions_by_subject:
            sessions_by_subject[subject_id].sort(key=lambda item: item['session_id'])
        return sessions_by_subject

    def process_rating(self, session_attrs):
        """
        Select one MAHNOB-HCI affective rating and create a binary label.
        MAHNOB-HCI ratings use a 1-9 SAM-like scale.
        """
        if self.label_type not in self.label_map:
            raise ValueError('Unsupported label_type {} for MAHNOB-HCI'.format(self.label_type))

        raw_score = session_attrs.get(self.label_map[self.label_type], '')
        if raw_score == '':
            return None

        score = int(raw_score)
        if self.args.num_class != 2:
            raise NotImplementedError('MAHNOB-HCI currently supports binary labels only.')

        threshold = getattr(self.args, 'label_threshold', 5)
        if score == threshold:
            return None
        return int(score > threshold)

    def process_data(self, bdf_path):
        """
        Read one BDF trial and apply the requested MAHNOB-HCI preprocessing:
        crop 30s at both ends, remove non-EEG channels, 0.3-45 Hz band-pass,
        50 Hz notch, and resample to args.sampling_rate.
        """
        try:
            import mne
        except ImportError as exc:
            raise ImportError(
                'MAHNOB-HCI preprocessing needs MNE. Install it in your project environment, '
                'for example: pip install mne'
            ) from exc

        raw = mne.io.read_raw_bdf(str(bdf_path), preload=True, verbose=False)

        channels_to_drop = [ch for ch in self.drop_channels if ch in raw.ch_names]
        if channels_to_drop:
            raw.drop_channels(channels_to_drop)

        missing_channels = [ch for ch in self.original_order if ch not in raw.ch_names]
        if missing_channels:
            raise ValueError('Missing EEG channels in {}: {}'.format(bdf_path, missing_channels))

        raw.pick(self.original_order)
        raw.reorder_channels(self.original_order)
        raw.set_channel_types({ch: 'eeg' for ch in self.original_order})
        raw.set_eeg_reference(ref_channels='average', projection=False, verbose=False)

        tmax = raw.times[-1] - self.crop_tail
        if tmax <= self.crop_head:
            return None
        raw.crop(tmin=self.crop_head, tmax=tmax, include_tmax=False)

        raw.filter(
            l_freq=self.preprocessing_band[0],
            h_freq=self.preprocessing_band[1],
            verbose=False
        )
        raw.notch_filter(freqs=[50], verbose=False)

        if not np.isclose(raw.info['sfreq'], self.args.sampling_rate):
            raw.resample(self.args.sampling_rate, npad='auto', verbose=False)

        data = raw.get_data().T * 1e6
        min_samples = int(self.args.segment * self.args.sampling_rate)
        if data.shape[0] < min_samples:
            return None
        return data

    def load_data_per_subject(self, sub):
        """
        This function loads the target subject's original files.
        The public MAHNOB-HCI subject id 26 is absent in this copy, so `sub`
        is a contiguous 0-based index mapped to available subject ids.
        """
        if sub < 0 or sub >= len(self.subject_ids):
            raise IndexError(
                'Subject index {} is out of range. MAHNOB-HCI has {} usable subjects: {}'.format(
                    sub, len(self.subject_ids), self.subject_ids
                )
            )

        actual_subject_id = self.subject_ids[sub]
        sessions = self.sessions_by_subject[actual_subject_id]

        data = []
        label = []
        skipped = 0
        for session in sessions:
            label_this_session = self.process_rating(session['attrs'])
            if label_this_session is None:
                skipped += 1
                continue

            data_this_session = self.process_data(session['bdf_path'])
            if data_this_session is None:
                skipped += 1
                continue

            data.append(data_this_session)
            label.append(label_this_session)

        print(
            'Loaded MAHNOB-HCI subject index {} (actual id {}): {} sessions, {} skipped'.format(
                sub, actual_subject_id, len(data), skipped
            )
        )
        return data, label

    def get_raw_windows(self, data):
        raw_windows = []
        for trial in data:
            if trial.ndim == 3:
                raw_windows.append(np.transpose(trial[:, np.newaxis, :, :], (0, 1, 3, 2)))
            elif trial.ndim == 4:
                raw_windows.append(np.transpose(trial, (0, 1, 3, 2)))
            else:
                raise ValueError('Unsupported raw window shape: {}'.format(trial.shape))
        return raw_windows

    def create_dataset(self, subject_list, split=False, sub_split=False, feature=False, band_pass_first=True):
        """
        Parameters
        ----------
        subject_list: the subjects need to be processed
        split: (bool) whether to split one trial's data into shorter segment
        sub_split: kept for interface compatibility
        feature: (bool) whether to extract features or not

        Returns
        -------
        The processed data will be saved './data_<data_format>_<dataset>_<label_type>/sub0.pkl'
        """
        for sub in subject_list:
            data_, label_ = self.load_data_per_subject(sub)

            if band_pass_first:
                data_ = self.get_filter_banks(
                    data=data_, fs=self.args.sampling_rate,
                    cut_frequency=self.filter_bank, allowance=self.filter_allowance
                )

            if split:
                sub_segment = self.args.sub_segment if self.args.sub_segment > 0 else 0
                sub_overlap = self.args.sub_overlap if sub_segment > 0 else 0
                data_, label_ = self.split_trial(
                    data=data_, label=label_, segment_length=self.args.segment,
                    overlap=self.args.overlap, sampling_rate=self.args.sampling_rate,
                    sub_segment=sub_segment, sub_overlap=sub_overlap
                )

            if feature:
                if self.args.data_format in ['PSD', 'rPSD']:
                    data_ = [trial[:, np.newaxis, ...] if trial.ndim == 3 else trial for trial in data_]
                else:
                    data_ = [trial[:, np.newaxis, ...] if trial.ndim == 4 else trial for trial in data_]
                data_ = self.get_features(data=data_, feature_type=self.args.data_format)
            elif self.args.data_format == 'raw':
                data_ = self.get_raw_windows(data_)

            print('Data and label for sub{} prepared!'.format(sub))
            self.save(data_, label_, sub)
