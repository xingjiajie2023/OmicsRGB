import random

import numpy as np
import torch
import pickle
import os
seed = 10
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
from load_data import *
from process_data import *
import argparse
import time
from model import *
from myutils import metrics_graph
import pandas as pd
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter
writer = SummaryWriter('./runs')
torch.set_num_threads(3)

parser = argparse.ArgumentParser(description="Run")
parser.add_argument('--device', type=str, default="cpu", help='cuda:number or cpu')
parser.add_argument('--valid_ratio', type=float, default=0.2, help="the ratio for valid set")
parser.add_argument('--test_ratio', type=float, default=0.2, help="the ratio for test set")
parser.add_argument('--outfile', type=str, default="Omics2Image_gdsc", help="output file")
parser.add_argument('--save_model', type=bool, default=None, help="save the model checkpoint")

parser.add_argument('--seed', type=int, default=2023, help='random seed that divides the dataset')
parser.add_argument('--epochs', type=int, default=2000, help="the epochs for model")
parser.add_argument('--lr', type=float, default=0.0001, help="the learning rate")
parser.add_argument('--dropout', type=float, default=0.64, help="drop out rate")
parser.add_argument('--numk', type=int, default=5, help="knn sim graph")
parser.add_argument('--dim_feat', type=int, default=100, help="Dimension of the latent representation")
parser.add_argument('--layers', type=int, default=2, help="Layers of gnn in attribute branch")
parser.add_argument('--rd', type=float, default=0.5, help="Coefficient of representation distillation loss")
parser.add_argument('--pd', type=float, default=1.5, help="Coefficient of prediction distillation loss")
parser.add_argument('--alpha', type=float, default=8, help="The scaling parameter of sigmoid activation")
parser.add_argument('--dim_image', type=int, nargs='+', default=[561,18, 18, 3],help='Input image dimensions, in the format of height, width, number of channels')
parser.add_argument('--num_filters', type=int, default=32,help='Number of filters used in the convolutional layer, default value is 32')
parser.add_argument('--filter_size', type=int, default=3,help='Convolution kernel size, default value is 3')
parser.add_argument('--pool_size', type=int, default=2,help='Pooling layer size, default value is 2')
parser.add_argument('--num_conv_layers', type=int, default=3,help='Number of convolutional layers, default value is 3')
args = parser.parse_args()
start_time = time.time()

if args.device != "cpu":
    device = torch.device("cuda:"+args.device if torch.cuda.is_available() else "cpu")
else:
    device = "cpu"


Drug_info_file = 'data/Drug/1.Drug_listMon Jun 24 09_00_55 2019.csv'
IC50_threds_file = 'data/Drug/drug_threshold.txt'
Drug_feature_file = 'data/Drug/drug_graph_feat'
Cell_line_info_file = 'data/Celline/Cell_lines_annotations.txt'
Mult_omsic_file = 'data/Cell/sample_images'
Cancer_response_exp_file = 'data/Celline/GDSC_IC50.csv'
Gene_network_file = 'data/Gene/PPI_all.txt'


cache_file = 'data/data_cache2.pkl'


if os.path.exists(cache_file):
    print("Loading data from cache...")
    with open(cache_file, 'rb') as f:
        drug_feature, img_array_stack, data_new, Gene_network, bs_celllines, bs_drugs = pickle.load(f)
else:
    print("Loading data from raw file and saving to cache...")
    drug_feature, img_array_stack, data_new, Gene_network, bs_celllines, bs_drugs = LoadData(
        Drug_info_file, Drug_feature_file, Cell_line_info_file, Mult_omsic_file, Cancer_response_exp_file, IC50_threds_file, Gene_network_file
    )

    with open(cache_file, 'wb') as f:
        pickle.dump((drug_feature, img_array_stack, data_new, Gene_network, bs_celllines, bs_drugs), f)
drug_set, cellline_set, allpairs, atom_shape,img_tensor, gene_x, genedata, gene_node_to_index = process(drug_feature, img_array_stack,Gene_network, data_new, bs_celllines, bs_drugs)

res = []
valid_res = []
ep = []
args_list = 'ep' + str(args.epochs) + '_' + 'lr' + str(args.lr) + '_' + 'drop' + str(args.dropout) + '_' + 'numk' \
            + str(args.numk) + '_' + 'rd' + str(args.rd) + '_' + 'pd' + str(args.pd) + '_' + 'dim' + str(args.dim_feat) + '_' + 'ratio' + str(args.test_ratio) + '_' + 'alpha' + str(args.alpha)
print(args_list)

if not os.path.exists("save"):
    os.mkdir("save")

# The experiment is repeated with 10 random seeds
for seed in range(2023, 2033):
    print('seed: ' + str(seed))

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train_mask, valid_mask, test_mask, train_edge, label_pos = process_label_random(
        allpairs, 
        bs_celllines, 
        bs_drugs, 
        1 - args.valid_ratio - args.test_ratio, 
        args.valid_ratio, 
        seed
    )

    # Convert to tensor
    train_mask = torch.from_numpy(train_mask).view(-1)
    valid_mask = torch.from_numpy(valid_mask).view(-1)
    test_mask = torch.from_numpy(test_mask).view(-1)

    model = Omics2Image(
        atom_shape,
        [256,256,256],
        args.dim_feat,
        100,
        bs_celllines,
        bs_drugs,
        4,
        args.numk,
        args.layers,
        args.dropout,
        args.alpha,
        img_tensor,
        True,
        True,
        False,
        0.2,
        device=device,
        channels=3
    )
    #Learning rate, loss, label calculation
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=0.00001)
    #Initialize learning rate, optimizer, learning rate scheduler
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',
    factor=0.5,
    patience=20,
    min_lr=1e-5,
    verbose=True
)
    
    bceloss = nn.BCEWithLogitsLoss().to(device)
    label_pos = label_pos.to(device)

    best_AUC = 0; best_epoch = 0;
    final_AUC = 0; final_AUPR = 0; final_F1 = 0; final_ACC = 0; final_P = 0; final_R = 0; final_M = 0
    
    for epoch in tqdm(range(args.epochs)):
        for batch, (drug, cell) in enumerate(zip(drug_set, cellline_set)):
            drug.x, drug.edge_index, drug.batch = drug.x.to(device), drug.edge_index.to(device), drug.ptr.to(device)
           # print('drug:',drug.x.shape, drug.edge_index.shape, drug.batch.shape) #drug: torch.Size([7015, 75]) torch.Size([2, 15326]) torch.Size([223])
            img_tensor=img_tensor.to(device)
           # print('img:',img_tensor.shape) #torch.Size([1122, 4, 50, 50])
           # print('train_edge:',train_edge.shape) #train_edge: (120686, 3)
            
            #cell.x, cell.edge_index, cell.batch = cell.x.to(device), cell.edge_index.to(device), cell.ptr.to(device)
            model.train()
            loss_temp = 0
            output, rd_loss, pd_loss = model(drug.x, drug.edge_index, drug.batch, img_tensor, train_edge) #x、什么的，都是干嘛的，参数是多少   这是药物的 x是特征 边 batch oi
            optimizer.zero_grad()
            print(len(output),len(label_pos))
            pos_loss = bceloss(output[train_mask], label_pos[train_mask])
            loss = pos_loss + args.rd*rd_loss + args.pd*pd_loss
            loss.backward()
            #Gradient monitoring
            total_norm = 0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.detach().data.norm(2)
                    total_norm += param_norm.item() ** 2
            total_norm = total_norm ** 0.5
            print(f"Gradient Norm: {total_norm:.4f}")
            
            optimizer.step()
            loss_temp += loss.item()

            writer.add_scalar('Loss/train', loss.item(), epoch)

            if epoch % 10 == 0:
                print(pos_loss, rd_loss, pd_loss)

            # valid and test
            with torch.no_grad():
                model.eval()
                output, rd_loss, pd_loss = model(drug.x, drug.edge_index, drug.batch, img_tensor, train_edge)
                pos_loss = bceloss(output[valid_mask], label_pos[valid_mask])
                vloss = pos_loss + args.rd*rd_loss + args.pd*pd_loss
                yvalid_p = output[valid_mask]
                yvalid_t = label_pos[valid_mask]
                valid_auc, valid_aupr, valid_f1, valid_acc, valid_precision, valid_recall, valid_mcc = metrics_graph(yvalid_t, yvalid_p)
                #Update learning rate using AUPR as the monitoring metric
                scheduler.step(valid_aupr)
                writer.add_scalar('AUC/valid', valid_auc, epoch)
                writer.add_scalar('F1/valid', valid_f1, epoch)
                writer.add_scalar('Accuracy/valid', valid_acc, epoch)
                scheduler.step(valid_aupr)
                current_lr = optimizer.param_groups[0]['lr']
                writer.add_scalar('Learning Rate', current_lr, epoch) 

                ytest_p = output[test_mask]
                ytest_t = label_pos[test_mask]
                test_auc, test_aupr, test_f1, test_acc, test_precision, test_recall, test_mcc = metrics_graph(ytest_t, ytest_p)
                results_file = 'results.txt'
                valid_results = (
                        f'valid auc: {round(valid_auc, 4)}  '
                        f'valid aupr: {round(valid_aupr, 4)}  '
                        f'valid f1: {np.round(valid_f1, 4)}  '
                        f'valid acc: {np.round(valid_acc, 4)}  '
                        f'valid p: {np.round(valid_precision, 4)}  '
                        f'valid r: {np.round(valid_recall, 4)}  '
                        f'valid mcc: {np.round(valid_mcc, 4)}'
                    )

                test_results = (
                        f'test auc: {round(test_auc, 4)}  '
                        f'test aupr: {round(test_aupr, 4)}  '
                        f'test f1: {np.round(test_f1, 4)}  '
                        f'test acc: {np.round(test_acc, 4)}  '
                        f'test p: {np.round(test_precision, 4)}  '
                        f'test r: {np.round(test_recall, 4)}  '
                        f'test mcc: {np.round(test_mcc, 4)}'
                )
                with open(results_file, 'a') as f:
                    f.write(f'Epoch {epoch}:\n')
                    f.write(valid_results + '\n')
                    f.write(test_results + '\n\n')
                print(f"结果已保存到 {results_file}")
                writer.add_scalar('AUC/test', test_auc, epoch)
                writer.add_scalar('F1/test', test_f1, epoch)
                writer.add_scalar('Accuracy/test', test_acc, epoch)

                if valid_auc > best_AUC:
                    best_AUC = valid_auc; best_epoch = epoch
                    final_AUC = test_auc; final_AUPR = test_aupr; final_F1 = test_f1; final_ACC = test_acc; final_P = test_precision; final_R = test_recall; final_M = test_mcc
                    if args.save_model:
                        torch.save(model.state_dict(), 'save/Omics2Image_' + args_list + '.model' + str(args.seed))
    writer.close()

    tmp = [args.seed, final_AUC, final_AUPR, final_F1, final_ACC, final_P, final_R, final_M]
    res.append(tmp)
    print(tmp)
    print(best_epoch)
    valid_res.append(best_AUC)
    ep.append(best_epoch)


if not os.path.exists("out"):
    os.mkdir("out")
output_path = "out/" + args.outfile + ".csv"
res_mean = np.array(res).mean(axis=0)
res_mean = list(res_mean)
res_mean[0] = 'mean'
res.append(res_mean)
res.append([np.mean(np.array(valid_res)), 'each: ', valid_res])
res.append([ep])
res.append(['  '])

df = pd.DataFrame(data=[args_list])
df.to_csv(output_path, header=False, index=False, mode='a')
df = pd.DataFrame(data=res)
df.to_csv(output_path, header=['seed', 'auc', 'aupr', 'f1', 'acc', 'prec', 'recall', 'mcc'], index=False, mode='a')








