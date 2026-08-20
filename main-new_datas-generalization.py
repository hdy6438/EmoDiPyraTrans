import argparse
import os
import os.path as osp
import pickle

import numpy as np
import torch

from base.cross_validation import CrossValidation
from base.train_model import train, test
from base.utils import get_metrics, seed_all, set_gpu
from datasets_define.new_data import NewDatas

current_dir = os.getcwd()

HC_DATASET = 'new_datas_HC'
DEP_DATASET = 'new_datas_DEP'
HC_SUBJECTS = 40
DEP_SUBJECTS = 20


def load_processed_subject(args, dataset, sub):
    data_type = 'data_{}_{}_{}'.format(args.data_format, dataset, args.label_type)
    path = osp.join(args.ROOT, 'data_processed', data_type, 'sub{}.pkl'.format(sub))
    if not osp.isfile(path):
        raise FileNotFoundError(
            'Processed data does not exist: {}. Run with --data-exist 0 first.'.format(path)
        )

    with open(path, 'rb') as file:
        dataset_per_subject = pickle.load(file)
    return dataset_per_subject['data'], dataset_per_subject['label']


def load_processed_subjects(args, dataset, subjects):
    data, label = [], []
    for sub in subjects:
        data_sub, label_sub = load_processed_subject(args, dataset, sub)
        data.extend(data_sub)
        label.extend(label_sub)
    return data, label


def make_group_labels(label, group_id):
    return [
        np.full(np.asarray(label_trial).shape, group_id, dtype=np.int64)
        for label_trial in label
    ]


def split_balance_group_class(data, label, group_label, train_rate):
    label_np = label.cpu().numpy() if torch.is_tensor(label) else np.asarray(label)
    group_label = np.asarray(group_label)

    assert len(label_np) == len(group_label)

    idx_train, idx_val = [], []
    group_names = {0: 'HC', 1: 'DEP'}

    print('按 group + class 划分后的数据:')
    for group_id in sorted(np.unique(group_label)):
        for class_id in sorted(np.unique(label_np)):
            idx = np.where((group_label == group_id) & (label_np == class_id))[0]
            train_count = int(len(idx) * train_rate)
            val_count = len(idx) - train_count
            print(
                '{} 类别 {}: 训练集 {} 个, 验证集 {} 个'.format(
                    group_names.get(group_id, str(group_id)),
                    class_id,
                    train_count,
                    val_count
                )
            )
            idx_train.extend(idx[:train_count])
            idx_val.extend(idx[train_count:])

    train = data[idx_train]
    train_label = label[idx_train]
    val = data[idx_val]
    val_label = label[idx_val]

    print('训练集总数: {}'.format(len(train_label)))
    print('验证集总数: {}'.format(len(val_label)))
    return train, train_label, val, val_label


def prepare_group_dataset(args, group, dataset, subjects):
    dataset_args = argparse.Namespace(**vars(args))
    dataset_args.group = group
    dataset_args.dataset = dataset
    dataset_args.subjects = subjects

    pd = NewDatas(dataset_args)
    pd.create_dataset(
        np.arange(subjects),
        split=dataset_args.split,
        sub_split=dataset_args.sub_split,
        feature=dataset_args.extract_feature,
        band_pass_first=False if dataset_args.data_format in ['PSD', 'rPSD'] else True
    )


def prepare_processed_data(args):
    prepare_group_dataset(args, 'HC', HC_DATASET, HC_SUBJECTS)
    prepare_group_dataset(args, 'DEP', DEP_DATASET, DEP_SUBJECTS)


def run_hc_to_dep_loso(args):
    args.dataset = 'new_datas_HC_to_DEP'
    args.source_dataset = HC_DATASET
    args.target_dataset = DEP_DATASET
    args.subjects = DEP_SUBJECTS
    args.save_path = osp.join(args.ROOT, 'save_new_datas_generalization', 'hc_to_dep')
    args.load_path = osp.join(args.save_path, 'candidate.pth')
    args.reproduce = 0

    if not args.data_exist:
        prepare_processed_data(args)

    cv = CrossValidation(args)
    cv.log2txt(
        'HC2DEP generalization: train all HC + DEP n-1, test held-out DEP subject'
    )

    test_accs, test_f1s, val_accs = [], [], []
    all_preds, all_acts = [], []

    for dep_test_sub in range(DEP_SUBJECTS):
        dep_train_subjects = [sub for sub in range(DEP_SUBJECTS) if sub != dep_test_sub]

        data_hc_train, label_hc_train = load_processed_subjects(
            args=args,
            dataset=HC_DATASET,
            subjects=range(HC_SUBJECTS)
        )
        data_dep_train, label_dep_train = load_processed_subjects(
            args=args,
            dataset=DEP_DATASET,
            subjects=dep_train_subjects
        )
        group_train_label = make_group_labels(label_hc_train, 0)
        group_train_label.extend(make_group_labels(label_dep_train, 1))

        data_train = data_hc_train + data_dep_train
        label_train = label_hc_train + label_dep_train

        data_test, label_test = load_processed_subject(
            args=args,
            dataset=DEP_DATASET,
            sub=dep_test_sub
        )

        data_train, label_train, data_test, label_test = cv.prepare_data(
            data_train=data_train,
            label_train=label_train,
            data_test=data_test,
            label_test=label_test
        )
        group_train_label = np.concatenate(group_train_label)
        data_train, label_train, data_val, label_val = split_balance_group_class(
            data=data_train,
            label=label_train,
            group_label=group_train_label,
            train_rate=0.8,
        )

        print(
            'Fold DEP sub{} | Train:{} Val:{} Test:{}'.format(
                dep_test_sub, data_train.size(), data_val.size(), data_test.size()
            )
        )

        fold_name = 'DEP_sub{}'.format(dep_test_sub)
        acc_val = train(
            args=args,
            data_train=data_train,
            label_train=label_train,
            data_val=data_val,
            label_val=label_val,
            subject=fold_name,
            trial=0,
            exp_name='mnd_pseudo_ablation'
        )
        _, pred, act = test(
            args=args,
            data=data_test,
            label=label_test,
            reproduce=0,
            subject=fold_name,
            trial=0
        )

        acc, f1, cm = get_metrics(y_pred=pred, y_true=act)
        result = 'DEP sub{} Acc={} F1={} Val={} CM={}'.format(
            dep_test_sub, acc, f1, acc_val, cm.tolist()
        )
        print(result)
        cv.log2txt(result)

        test_accs.append(acc)
        test_f1s.append(f1)
        val_accs.append(acc_val)
        all_preds.extend(pred)
        all_acts.extend(act)

    overall_acc, overall_f1, overall_cm = get_metrics(y_pred=all_preds, y_true=all_acts)
    summary = (
        'HC2DEP LOSO Test mAcc={}({}) mF1={}({}) Val mAcc={} '
        'Overall Acc={} Overall F1={} CM={}'
    ).format(
        np.mean(test_accs),
        np.std(test_accs),
        np.mean(test_f1s),
        np.std(test_f1s),
        np.mean(val_accs),
        overall_acc,
        overall_f1,
        overall_cm.tolist()
    )
    print(summary)
    cv.log2txt(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    ######## Data ########
    parser.add_argument('--ROOT', type=str, default=current_dir)
    parser.add_argument('--data-path', type=str, default='./new_data')
    parser.add_argument('--data-exist', type=int, default=1)

    parser.add_argument('--num-class', type=int, default=2, choices=[2])
    parser.add_argument('--label-type', type=str, default='emotion')
    parser.add_argument('--trials-per-emotion', type=int, default=4)
    parser.add_argument('--trial-duration', type=float, default=50.0)
    parser.add_argument('--segment', type=int, default=20)
    parser.add_argument('--overlap', type=float, default=0.8)
    parser.add_argument('--sub-segment', type=int, default=4)
    parser.add_argument('--sub-overlap', type=float, default=0.75)
    parser.add_argument('--sampling-rate', type=int, default=250)
    parser.add_argument('--num-channel', type=int, default=30)
    parser.add_argument('--num-time', type=int, default=1000)
    parser.add_argument('--num-feature', type=int, default=7)
    parser.add_argument('--data-format', type=str, default='rPSD',
                        choices=['raw', 'DE', 'power', 'rpower', 'PSD', 'rPSD'])
    parser.add_argument('--split', type=int, default=1)
    parser.add_argument('--sub-split', type=int, default=1)
    parser.add_argument('--extract-feature', type=int, default=1)

    ######## Training Process ########
    parser.add_argument('--random-seed', type=int, default=2022)
    parser.add_argument('--max-epoch', type=int, default=50)
    parser.add_argument('--patient', type=int, default=10)
    parser.add_argument('--patient-cmb', type=int, default=2)
    parser.add_argument('--max-epoch-cmb', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--learning-rate', type=float, default=3e-4)
    parser.add_argument('--step-size', type=int, default=5)
    parser.add_argument('--dropout', type=float, default=0.25)
    parser.add_argument('--alpha', type=float, default=0.4)
    parser.add_argument('--LS', type=int, default=1)
    parser.add_argument('--LS-rate', type=float, default=0.1)

    parser.add_argument('--gpu', default='0')
    parser.add_argument('--save-model', type=int, default=1)

    ######## Model Parameters ########
    parser.add_argument('--model', type=str, default='EmoDiPyraTrans')
    parser.add_argument('--graph-type', type=str, default='BL', choices=['BL'])
    parser.add_argument('--layers-graph', type=list, default=[1, 2])
    parser.add_argument('--layers-transformer', type=int, default=8)
    parser.add_argument('--hidden-graph', type=int, default=32)
    parser.add_argument('--num-head', '--num_head', dest='num_head', type=int, default=8)
    parser.add_argument('--K', type=int, default=4)
    parser.add_argument('--pseudo-start', type=float, default=0.8)
    parser.add_argument('--conf-start', type=float, default=0.9)
    parser.add_argument('--reproduce', type=int, default=0)
    args = parser.parse_args()

    if torch.cuda.is_available():
        set_gpu(args.gpu)
    seed_all(args.random_seed)
    run_hc_to_dep_loso(args)
