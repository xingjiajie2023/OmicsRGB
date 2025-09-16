import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_scatter import segment_csr
from torch_geometric.nn import GCNConv
from torch_sparse import SparseTensor

from torchnssd import BiMamba2_2D,Mamba2_cell

seed = 10

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


def CalculateSimilarity(emb):
    similarity = emb / (torch.norm(emb, dim=-1, keepdim=True) + 1e-10)
    similarity = torch.mm(similarity, similarity.T)
    return similarity


def torch_corr_x_y(tensor1, tensor2):
    assert tensor1.size()[1] == tensor2.size()[1], "Different size!"
    tensor2 = torch.t(tensor2)
    mean1 = torch.mean(tensor1, dim=1).view([-1, 1])
    mean2 = torch.mean(tensor2, dim=0).view([1, -1])
    lxy = torch.mm(torch.sub(tensor1, mean1), torch.sub(tensor2, mean2))
    lxx = torch.diag(torch.mm(torch.sub(tensor1, mean1), torch.t(torch.sub(tensor1, mean1))))
    lyy = torch.diag(torch.mm(torch.t(torch.sub(tensor2, mean2)), torch.sub(tensor2, mean2)))
    std_x_y = torch.mm(torch.sqrt(lxx).view([-1, 1]), torch.sqrt(lyy).view([1, -1]))
    corr_x_y = torch.div(lxy, std_x_y)
    return corr_x_y


def scale_sigmoid(tensor, alpha):
    alpha = torch.tensor(alpha, dtype=torch.float32, device=tensor.device)
    output = torch.sigmoid(torch.mul(alpha, tensor))
    return output


# Obtain the topk neighbors for each cell line
class SimGraphConstruction(nn.Module):
    def __init__(self, k, device):
        super(SimGraphConstruction, self).__init__()
        self.k = k
        self.device = device

    def forward(self, feature):
        sim = feature / (torch.norm(feature, dim=-1, keepdim=True) + 1e-10)
        sim = torch.mm(sim, sim.T)

        diag = torch.diag(sim)
        diag = torch.diag_embed(diag)
        sim = sim - diag

        tmp = torch.topk(sim, dim=1, k=self.k)
        index = torch.arange(tmp.values.shape[0]).unsqueeze(1).to(self.device)
        edge = torch.empty((tmp.values.shape[0] * self.k, 2), dtype=int)
        for i in range(self.k):
            index_tmp = torch.cat((index, tmp.indices[:, i].unsqueeze(1)), 1)
            edge[tmp.values.shape[0] * i:tmp.values.shape[0] * (i + 1), :] = index_tmp
        edge = edge.T.to(self.device)

        edge_weights = tmp.values.t().reshape(-1).to(self.device)

        return edge, edge_weights


class AttributeBranch(nn.Module):
    def __init__(
        self,
        dim_drug,
        drug_layer,
        dim_feat,
        out_mamba,
        hidden_dim,
        dropout,
        use_bn_at,
        negative_slope,
        img_mamba_reshape,
        device
    ):
        super(AttributeBranch, self).__init__()
        self.device = device
        self.dropout = dropout
        self.leakyRelu = nn.LeakyReLU(negative_slope)
        self.use_bn_at = use_bn_at

        # Drug encoder
        self.drug_conv1 = GCNConv(dim_drug, drug_layer[0])
        self.graph_bn1 = nn.BatchNorm1d(drug_layer[0])

        self.graph_conv = nn.ModuleList()
        self.graph_bn = nn.ModuleList()
        for i in range(len(drug_layer) - 1):
            self.graph_conv.append(GCNConv(drug_layer[i], drug_layer[i + 1]).to(device))
            self.graph_bn.append(nn.BatchNorm1d(drug_layer[i + 1]).to(device))

        self.conv_end = nn.Linear(drug_layer[-1], dim_feat)
        self.batch_end = nn.BatchNorm1d(dim_feat)

        self.weights = nn.Parameter(torch.zeros(4, 100).uniform_(-1, 1))
        
        if self.use_bn_at:
            self.batch_all = nn.BatchNorm1d(dim_feat)
        

    def forward(self, drug_feature, drug_adj, drug_batch, img_mamba_reshape, cell_feature, t=0.3):


        drug_adj = SparseTensor(row=drug_adj[0], col=drug_adj[1]).t()
        x_drug = self.drug_conv1(drug_feature, drug_adj)
        x_drug = F.relu(x_drug)
        x_drug = self.graph_bn1(x_drug)

        for i in range(len(self.graph_conv)):
            x_drug = self.graph_conv[i](x_drug, drug_adj)
            x_drug = F.relu(x_drug)
            x_drug = self.graph_bn[i](x_drug)

        x_drug = self.conv_end(x_drug)
        x_drug = F.relu(x_drug)
        x_drug = self.batch_end(x_drug)
        x_drug_all = segment_csr(x_drug, drug_batch, reduce='max')
        print(f"\033[93mDEBUG | x_drug_all.shape: {x_drug_all.shape}\033[0m")
        cell_feature=img_mamba_reshape   #1122 2500 4
        temp_fc1 = nn.Linear(cell_feature.shape[-1], 1)
        cell_feature = temp_fc1(cell_feature)
        cell_feature = nn.ReLU()(cell_feature.squeeze(2))
        temp_fc2 = nn.Linear(cell_feature.shape[-1], 100)
        x_cell_all = nn.ReLU()(temp_fc2(cell_feature))
        x_all = torch.cat((x_cell_all, x_drug_all), dim=0)

        if self.use_bn_at:
            x_all = self.batch_all(x_all)

        return x_all


class AssociationBranch(nn.Module):
    def __init__(self, in_channels, hidden_channels, dropout, num_cell, num_drug, use_bn_as, negative_slope, device):
        super(AssociationBranch, self).__init__()
        self.device = device
        self.dropout = dropout
        self.num_cell = num_cell
        self.num_drug = num_drug
        self.leakyRelu = nn.LeakyReLU(negative_slope)
        self.use_bn_as = use_bn_as

        # Sensitive graph
        self.sen_conv1 = GCNConv(in_channels, hidden_channels, add_self_loops=False)
        self.sen_conv2 = GCNConv(hidden_channels, hidden_channels, add_self_loops=False)
        self.sen_fc = nn.Linear(hidden_channels * 2 + in_channels, hidden_channels)
        self.sen_bn = nn.BatchNorm1d(hidden_channels)

        # Resistant graph
        self.res_conv1 = GCNConv(in_channels, hidden_channels, add_self_loops=False)
        self.res_conv2 = GCNConv(hidden_channels, hidden_channels, add_self_loops=False)
        self.res_fc = nn.Linear(hidden_channels * 2 + in_channels, hidden_channels)
        self.res_bn = nn.BatchNorm1d(hidden_channels)

        # Fusion of dual graph
        self.cell_fc = nn.Linear(hidden_channels * 2, hidden_channels)
        self.drug_fc = nn.Linear(hidden_channels * 2, hidden_channels)

    def forward(self, feature, edge):

        # Obtain the sensitive and resistant edge
        sen_edge = torch.from_numpy(edge[edge[:, 2] == 1, 0:2]).T.long().to(self.device)
        res_edge = torch.from_numpy(edge[edge[:, 2] == -1, 0:2]).T.long().to(self.device)

        sen_edge = SparseTensor(row=sen_edge[0], col=sen_edge[1],
                                sparse_sizes=(self.num_cell + self.num_drug, self.num_cell + self.num_drug)).t()
        res_edge = SparseTensor(row=res_edge[0], col=res_edge[1],
                                sparse_sizes=(self.num_cell + self.num_drug, self.num_cell + self.num_drug)).t()

        # Sensitive graph representation
        x_sen = self.sen_conv1(feature, sen_edge)
        x_sen = self.leakyRelu(x_sen)
        x_sen = F.dropout(x_sen, self.dropout, training=self.training)
        x_sen2 = self.sen_conv2(x_sen, sen_edge)
        x_sen2 = self.leakyRelu(x_sen2)
        x_sen2 = F.dropout(x_sen2, self.dropout, training=self.training)

        x_sen_all = torch.cat((feature, x_sen, x_sen2), 1)
        x_sen_all = self.sen_fc(x_sen_all)
        x_sen_all = F.relu(x_sen_all)
        if self.use_bn_as:
            x_sen_all = self.sen_bn(x_sen_all)

        # Resistant graph representation
        x_res = self.res_conv1(feature, res_edge)
        x_res = self.leakyRelu(x_res)
        x_res = F.dropout(x_res, self.dropout, training=self.training)
        x_res2 = self.res_conv2(x_res, res_edge)
        x_res2 = self.leakyRelu(x_res2)
        x_res2 = F.dropout(x_res2, self.dropout, training=self.training)

        x_res_all = torch.cat((feature, x_res, x_res2), 1)
        x_res_all = self.res_fc(x_res_all)
        x_res_all = F.relu(x_res_all)
        if self.use_bn_as:
            x_res_all = self.res_bn(x_res_all)

        # Final representations of cell lines and drugs in the association branch
        x_sen_cell = x_sen_all[:self.num_cell, ]
        x_sen_drug = x_sen_all[self.num_cell:, ]
        x_res_cell = x_res_all[:self.num_cell, ]
        x_res_drug = x_res_all[self.num_cell:, ]

        x_cell = self.cell_fc(torch.cat((x_sen_cell, x_res_cell), 1))
        x_drug = self.drug_fc(torch.cat((x_sen_drug, x_res_drug), 1))
        x_cell = nn.ReLU()(x_cell)
        x_drug = nn.ReLU()(x_drug)
        return x_cell, x_drug


class Omics2Image(nn.Module):
    def __init__(
            self,
            dim_drug,
            drug_layer,#[256,256,256]
            dim_feat,#
            dim_out,#
            num_cell,#nb_celllines
            num_drug,#nb_drugs
            out_mamba,
            k,#args.numk
            num_layers,#args.layers
            dropout,#args.dropout
            alpha,#args.alpha,
            img_mamba_reshape,#torch.Size([1122, 2500, 222])
            use_bn_at,#True
            use_bn_as,#True
            use_bn_fu,#False
            negative_slope,#0.2
            device,#device
            channels
    ):
        super(Omics2Image, self).__init__()
        self.device = device
        self.num_cell = 561
        self.num_drug = num_drug
        self.alpha = alpha
        self.Relu = nn.ReLU()
        self.use_bn_fu = use_bn_fu

        self.mamba = BiMamba2_2D(4, num_drug, 4)

        self.branch_at = AttributeBranch(
            dim_drug,
            drug_layer,
            dim_feat,
            out_mamba,
            16,
            dropout,
            use_bn_at,
            negative_slope,
            img_mamba_reshape,
            device
        )
        self.branch_as = AssociationBranch(dim_feat, dim_out, dropout, num_cell, num_drug, use_bn_as, negative_slope,
                                            device)

        self.dual_cell_fc = nn.Linear(dim_out * 2, dim_out)
        self.dual_drug_fc = nn.Linear(dim_out * 2, dim_out)

        self.final_cell_fc = nn.Linear(dim_feat + dim_out, dim_out)
        self.final_drug_fc = nn.Linear(dim_feat + dim_out, dim_out)

        self.C_emb = nn.Parameter(torch.rand(num_cell, dim_feat), requires_grad=True)
        self.D_emb = nn.Parameter(torch.rand(num_drug, dim_feat), requires_grad=True)

        self.bn_final_c = nn.BatchNorm1d(dim_feat)
        self.bn_final_d = nn.BatchNorm1d(dim_feat)


    def forward(self, drug_feature, drug_adj, drug_batch, image_tensor, x_all):
        #image_tensor = torch.stack((red_channel, green_channel, blue_channel), dim=1)
        print('image_tensor shape:', image_tensor.shape)
        image_mamba = self.mamba(image_tensor)
        print("--------------------------------------------",(image_mamba.shape))  #([1122, 222, 50, 50])
        b,c,h,w=image_mamba.size()
        image_mamba_reshape=image_mamba.reshape(b,h*w,c)
        print("image_mamba shape--------------:", image_mamba_reshape.shape) #torch.Size([1122, 2500, 222])

        # image_mamba = self.mamba_cell(image_tensor)
        feat_at = self.branch_at(
            drug_feature,
            drug_adj,
            drug_batch,
            image_mamba_reshape, ##torch.Size([1122, 2500, 222])
            x_all
        )

        feat_at_cell = feat_at[:self.num_cell, ]
        feat_at_drug = feat_at[self.num_cell:, ]
        print('self.num_cell:',self.num_cell,'feat_at_len:',len(feat_at))
        # The representation of cell lines and drugs in the association branch
        initial_feature = torch.cat((self.C_emb, self.D_emb), 0) #initial_feature: torch.Size([783, 100])
        print('initial_feature:',initial_feature.shape,self.C_emb.shape, self.D_emb.shape)
        feat_as_cell, feat_as_drug = self.branch_as(initial_feature, x_all)
        print('feat_as_cell:',feat_as_cell.shape,'feat_as_drug:',feat_as_drug.shape) #feat_as_cell: torch.Size([561, 100]) feat_as_drug: torch.Size([222, 100])
     
        # feat_as_cell = torch.cat((feat_as_cell,feat_as_cell),0)
        
        print('feat_at_cell:',feat_at_cell.shape,'feat_as_cell:',feat_as_cell.shape)
        final_cell = torch.cat((feat_at_cell, feat_as_cell), 1)
        print('feat_at_drug:',feat_at_drug.shape,'feat_as_drug:',feat_as_drug.shape)
        final_drug = torch.cat((feat_at_drug, feat_as_drug), 1)
        # final_drug = torch.cat((feat_at_drug, feat_as_drug), 0)

        final_cell = self.final_cell_fc(final_cell)
        final_drug = self.final_drug_fc(final_drug)
        final_cell = self.Relu(final_cell)
        final_drug = self.Relu(final_drug)
        if self.use_bn_fu:
            final_cell = self.bn_final_c(final_cell)
            final_drug = self.bn_final_d(final_drug)

        # Prediction probability of fusion module
        corr = torch_corr_x_y(final_cell, final_drug)
        final_prob = scale_sigmoid(corr, alpha=self.alpha)

        # Prediction probability of each branch
        corr_at = torch_corr_x_y(feat_at_cell, feat_at_drug)
        corr_as = torch_corr_x_y(feat_as_cell, feat_as_drug)
        at_prob = scale_sigmoid(corr_at, alpha=self.alpha)
        as_prob = scale_sigmoid(corr_as, alpha=self.alpha)

        # Representation distillation
        cell_similarity_at = CalculateSimilarity(feat_at_cell)
        drug_similarity_at = CalculateSimilarity(feat_at_drug)

        cell_similarity_as = CalculateSimilarity(feat_as_cell)
        drug_similarity_as = CalculateSimilarity(feat_as_drug)

        cell_similarity_fusion = CalculateSimilarity(final_cell)
        drug_similarity_fusion = CalculateSimilarity(final_drug)

        loss_mse = torch.nn.MSELoss().to(self.device)
        rd_loss = loss_mse(cell_similarity_at, cell_similarity_fusion) + loss_mse(drug_similarity_at,
                                                                                  drug_similarity_fusion) \
                  + loss_mse(cell_similarity_as, cell_similarity_fusion) + loss_mse(drug_similarity_as,
                                                                                    drug_similarity_fusion)

        # Prediction distillation
        pd_loss = loss_mse(final_prob.view(-1), at_prob.view(-1)) + loss_mse(final_prob.view(-1), as_prob.view(-1))

        return final_prob.view(-1), rd_loss, pd_loss
