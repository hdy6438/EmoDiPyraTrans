import itertools
import os.path as osp

import torch
import torch.nn as nn
from tqdm import tqdm

from base.utils import Averager, set_gpu, ensure_path, get_dataloader, get_model, \
    LabelSmoothing, get_metrics, Timer, MMDLoss, is_logit_baseline
from model.MLP import MLP

CUDA = torch.cuda.is_available()


def train_one_epoch(data_loader, y_loader, net, loss_fn, optimizer, task_classifier, args,
                    find_biomarker_space_node=False, exp_name = None, find_biomarker_freq_bin=False):
    net.train()
    tl = Averager()
    pred_train = []
    act_train = []

    if find_biomarker_space_node or find_biomarker_freq_bin:
        pbar = tqdm(data_loader)
        for x_batch, y_batch in pbar:
            # 如果在CUDA环境下，将数据转移到GPU
            if CUDA:
                x_batch = x_batch.cuda()
                y_batch = y_batch.cuda()

            source_feature = net(x_batch)
            source_out = task_classifier(source_feature)

            mask = torch.sigmoid(net.chan_mask) if find_biomarker_space_node else torch.sigmoid(net.freq_mask)

            task_loss = loss_fn(source_out, y_batch)

            # 稀疏性（强力）：
            NMS_loss = mask.mean()  # L1 penalty

            # 熵（推0/1）：
            eps = 1e-12
            NME_loss = (- mask * torch.log(mask + eps)
                        - (1 - mask) * torch.log(1 - mask + eps)).mean()

            # KL 稀疏目标（少量激活）
            rho = 0.05
            KL_loss = rho * torch.log(rho / (mask.mean() + eps)) \
                      + (1 - rho) * torch.log((1 - rho) / (1 - mask.mean() + eps))

            total_loss = task_loss + 5.0 * NMS_loss + 0.1 * NME_loss + 1.0 * KL_loss

            # 获取预测结果
            _, pred = torch.max(source_out, 1)

            # 更新训练统计
            tl.add(total_loss)
            pred_train.extend(pred.data.tolist())
            act_train.extend(y_batch.data.tolist())

            # 反向传播
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        return tl.item(), pred_train, act_train

    if exp_name == "mnd_pseudo_ablation":
        pbar = tqdm(data_loader)
        pbar.set_description(f"mnd_pseudo_ablation")
        for x_batch, y_batch in pbar:
            # 如果在CUDA环境下，将数据转移到GPU
            if CUDA:
                x_batch = x_batch.cuda()
                y_batch = y_batch.cuda()

            if x_batch.size(0) == 1:
                continue

            source_feature = net(x_batch)
            source_out = task_classifier(source_feature)

            total_loss = loss_fn(source_out, y_batch)

            # 获取预测结果
            _, pred = torch.max(source_out, 1)

            # 更新训练统计
            tl.add(total_loss)
            pred_train.extend(pred.data.tolist())
            act_train.extend(y_batch.data.tolist())

            # 反向传播
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()
        return tl.item(), pred_train, act_train


    pbar = tqdm(zip(data_loader, itertools.cycle(y_loader)), total=len(data_loader))
    for (x_batch, y_batch), (target_batch, _) in pbar:
        # 如果在CUDA环境下，将数据转移到GPU
        if CUDA:
            x_batch = x_batch.cuda()
            y_batch = y_batch.cuda()
            target_batch = target_batch.cuda()

        if x_batch.size(0) == 1:
            # 如果当前批次只有一个样本，跳过该批次
            continue

        # 获取模型输出和 MMD 损失
        source_feature = net(x_batch)
        target_feature = net(target_batch)

        source_out = task_classifier(source_feature)
        task_loss = loss_fn(source_out, y_batch)

        source_acc = torch.argmax(source_out, dim=1).eq(y_batch).float().mean()
        if source_acc > args.pseudo_start:
            target_out = task_classifier(target_feature)
            conf, pseudo_label = torch.max(torch.softmax(target_out, dim=1), 1)
            mask = conf > args.conf_start
            if mask.sum() == 0:
                pseudo_loss = 0
                pbar.set_description(f"no pseudo")
            else:
                pbar.set_description(f"start pseudo loss with mask: {mask.sum()} and acc: {source_acc}")
                pseudo_loss = loss_fn(target_out[mask], pseudo_label[mask])
        else:
            pseudo_loss = 0
            pbar.set_description(f"no pseudo")

        # 计算原始损失

        mnd_loss = MMDLoss()(source_feature, target_feature)

        mnd_weight = 0.5
        pseudo_weight = 0.5

        if exp_name == "mnd_ablation":
            mnd_weight = 0
            pbar.set_description(f"mnd_ablation")

        elif exp_name == "pseudo_ablation":
            pseudo_weight = 0
            pbar.set_description(f"pseudo_ablation")


        # 合并损失
        total_loss = task_loss + mnd_weight * mnd_loss + pseudo_weight * pseudo_loss

        # 获取预测结果
        _, pred = torch.max(source_out, 1)

        # 更新训练统计
        tl.add(total_loss)
        pred_train.extend(pred.data.tolist())
        act_train.extend(y_batch.data.tolist())

        # 反向传播
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()

    return tl.item(), pred_train, act_train


def predict(data_loader, net, loss_fn, task_classifier):
    net.eval()
    task_classifier.eval()

    pred_val = []
    act_val = []
    vl = Averager()
    with torch.no_grad():
        for data_batch in tqdm(data_loader):
            if CUDA:
                x_batch, y_batch = data_batch[0].cuda(), data_batch[1].cuda()
            else:
                x_batch, y_batch = data_batch[0], data_batch[1]

            out = net(x_batch)
            out = task_classifier(out)
            loss = loss_fn(out, y_batch)
            _, pred = torch.max(out, 1)
            vl.add(loss.item())
            pred_val.extend(pred.data.tolist())
            act_val.extend(y_batch.data.tolist())
    return vl.item(), pred_val, act_val


def set_up(args):
    if CUDA:
        set_gpu(args.gpu)
    ensure_path(args.save_path)
    torch.manual_seed(args.random_seed)
    torch.backends.cudnn.deterministic = True


def train(args, data_train, label_train, data_val, label_val, subject, trial, find_biomarker_space_node = None,
          channel_select_mask = None, exp_name = None,find_biomarker_freq_bin = None,freq_ablation=None):
    save_name = '_sub' + str(subject) + '_trial' + str(trial)
    set_up(args)

    train_loader = get_dataloader(
        data=data_train, label=label_train,
        batch_size=args.batch_size
    )

    val_loader = get_dataloader(
        data=data_val, label=label_val,
        batch_size=args.batch_size)

    model = get_model(args)
    task_classifier = nn.Identity() if is_logit_baseline(args.model) else MLP(
        in_feature=args.hidden_graph,
        out_feature=args.num_class
    )

    if find_biomarker_space_node or find_biomarker_freq_bin:
        model_name_reproduce = 'sub' + str(subject) + '_trial' + str(trial) + '.pth'
        data_type = 'model_' + args.data_format + '_' + args.label_type
        load_path_final = osp.join(args.save_path, data_type, model_name_reproduce)
        model.model.load_state_dict(torch.load(load_path_final)["FE"])
        model.model.requires_grad = False
        task_classifier.load_state_dict(torch.load(load_path_final)["MLP"])
        task_classifier.requires_grad = False
        print("Loaded pretrained model for biomarker space node finding or freq bin finding.")

    if CUDA:
        model = model.cuda()
        task_classifier = task_classifier.cuda()

    optimizer = torch.optim.AdamW(list(model.parameters()) +
                                  list(task_classifier.parameters()),
                                  lr=args.learning_rate)

    if args.LS:
        loss_fn = LabelSmoothing(args.LS_rate)
    else:
        loss_fn = nn.CrossEntropyLoss()

    def save_model(name):
        torch.save({"FE": model.state_dict(), "MLP": task_classifier.state_dict()},
                   osp.join(args.save_path, name + '.pth'))

        # save the model for reproduction here
        if find_biomarker_space_node:
            model_name_reproduce = 'bio_sub' + str(subject) + '_trial' + str(trial)
        elif find_biomarker_freq_bin:
            model_name_reproduce = 'bio_f_sub' + str(subject) + '_trial' + str(trial)
        elif channel_select_mask is not None:
            model_name_reproduce = f'{channel_select_mask[1]}_sub' + str(subject) + '_trial' + str(trial)
        elif exp_name is not None:
            model_name_reproduce = f'{exp_name}_sub' + str(subject) + '_trial' + str(trial)
        elif freq_ablation is not None:
            model_name_reproduce = f'{freq_ablation}_sub' + str(subject) + '_trial' + str(trial)
        else:
            model_name_reproduce = 'sub' + str(subject) + '_trial' + str(trial)

        data_type = 'model_' + args.data_format + '_' + args.label_type
        ensure_path(osp.join(args.save_path, data_type))
        model_name_reproduce = osp.join(data_type, model_name_reproduce)
        torch.save({"FE": model.state_dict(), "MLP": task_classifier.state_dict()},
                   osp.join(args.save_path, model_name_reproduce + '.pth'))

    trlog = {}
    trlog['args'] = vars(args)
    trlog['train_loss'] = []
    trlog['val_loss'] = []
    trlog['train_acc'] = []
    trlog['val_acc'] = []
    trlog['max_acc'] = 0.0

    timer = Timer()
    patient = args.patient
    counter = 0
    model_saved = False

    for epoch in range(1, args.max_epoch + 1):
        loss_train, pred_train, act_train = train_one_epoch(
            data_loader=train_loader, y_loader=val_loader, net=model,
            loss_fn=loss_fn, optimizer=optimizer, task_classifier=task_classifier, args=args,
            find_biomarker_space_node=find_biomarker_space_node, exp_name = exp_name,
            find_biomarker_freq_bin = find_biomarker_freq_bin
        )

        acc_train, f1_train, _ = get_metrics(y_pred=pred_train, y_true=act_train)
        print('epoch {}, loss={:.4f} acc={:.4f} f1={:.4f}'
              .format(epoch, loss_train, acc_train, f1_train))

        loss_val, pred_val, act_val = predict(
            data_loader=val_loader, net=model,
            loss_fn=loss_fn, task_classifier=task_classifier
        )
        acc_val, f1_val, _ = get_metrics(y_pred=pred_val, y_true=act_val)
        print('epoch {}, val, loss={:.4f} acc={:.4f} f1={:.4f}'.
              format(epoch, loss_val, acc_val, f1_val))

        if acc_val >= trlog['max_acc']:
            trlog['max_acc'] = acc_val
            save_model('candidate')
            print('Model saved!:{}'.format(acc_val))
            model_saved = True
            counter = 0
        else:
            counter += 1

        if model_saved and epoch >= args.max_epoch:
            print("Reach initial max epoch")
            break
        elif model_saved and counter >= patient:
            print("Reach max epoch: {}".format(counter))
            break

        trlog['train_loss'].append(loss_train)
        trlog['train_acc'].append(acc_train)
        trlog['val_loss'].append(loss_val)
        trlog['val_acc'].append(acc_val)

        print('ETA:{}/{} SUB:{} TRIAL:{}'.format(timer.measure(), timer.measure(epoch / args.max_epoch),
                                                 subject, trial))

    assert model_saved, "No model is saved!!!"
    save_name_ = 'trlog' + save_name
    ensure_path(osp.join(args.save_path, 'log_train'))
    torch.save(trlog, osp.join(args.save_path, 'log_train', save_name_))

    return trlog['max_acc']


def test(args, data, label, reproduce, subject, trial, model_to_load='candidate.pth',
         find_biomarker_space=False, freq_ablation = None):
    set_up(args)

    test_loader = get_dataloader(
        data=data, label=label,
        batch_size=1)

    model = get_model(args)
    task_classifier = nn.Identity() if is_logit_baseline(args.model) else MLP(
        in_feature=args.hidden_graph,
        out_feature=args.num_class
    )

    if CUDA:
        model = model.cuda()
        task_classifier = task_classifier.cuda()

    loss_fn = nn.CrossEntropyLoss()

    if reproduce:
        if freq_ablation is not None:
            model_name_reproduce = str(freq_ablation) + '_sub' + str(subject) + '_trial' + str(trial) + '.pth'
        else:
            model_name_reproduce = 'sub' + str(subject) + '_trial' + str(trial) + '.pth'
        data_type = 'model_' + args.data_format + '_' + args.label_type
        load_path_final = osp.join(args.save_path, data_type, model_name_reproduce)
        model.load_state_dict(torch.load(load_path_final)["FE"])
        task_classifier.load_state_dict(torch.load(load_path_final)["MLP"])
    else:
        model.load_state_dict(torch.load(osp.join(args.save_path, model_to_load))["FE"])
        task_classifier.load_state_dict(torch.load(osp.join(args.save_path, model_to_load))["MLP"])

    attention_weights1 = []
    attention_weights2 = []
    attention_weights3 = []
    attention_weights4 = []

    def get_attention_weights1(module, input, output):
        attention_weights1.append(output.detach().cpu().numpy())  # (batch, num_heads, N, N)

    def get_attention_weights2(module, input, output):
        attention_weights2.append(output.detach().cpu().numpy())  # (batch, num_heads, N, N)

    def get_attention_weights3(module, input, output):
        attention_weights3.append(output.detach().cpu().numpy())  # (batch, num_heads, N, N)

    def get_attention_weights4(module, input, output):
        attention_weights4.append(output.detach().cpu().numpy())  # (batch, num_heads, N, N)

    if find_biomarker_space:
        model.GE1.cross_attention.attn_hook_helper.register_forward_hook(get_attention_weights1)
        model.GE2.cross_attention.attn_hook_helper.register_forward_hook(get_attention_weights2)

        model.GE1.self_attention.attn_hook_helper.register_forward_hook(get_attention_weights3)
        model.GE2.self_attention.attn_hook_helper.register_forward_hook(get_attention_weights4)

    loss, pred, act = predict(
        data_loader=test_loader, net=model,
        loss_fn=loss_fn, task_classifier=task_classifier
    )
    acc, f1, _ = get_metrics(y_pred=pred, y_true=act)
    print('>>> Test:  loss={:.4f} acc={:.4f} f1={:.4f}'.format(loss, acc, f1))

    if find_biomarker_space:
        return acc, pred, act, attention_weights1, attention_weights2, attention_weights3, attention_weights4
    return acc, pred, act
