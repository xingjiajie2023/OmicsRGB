import numpy as np
import pandas as pd
import torch
import torch.utils.data as Data
from scipy.sparse import coo_matrix
from torch.utils.data import DataLoader
from torch.utils.data import TensorDataset
from torch_geometric.data import InMemoryDataset, Data, Batch

from myutils import GraphDataset, collate
from torchnssd import BiMamba2_2D


def CalculateGraphFeat(feat_mat, adj_list):
    assert feat_mat.shape[0] == len(adj_list)
    adj_mat = np.zeros((len(adj_list), len(adj_list)), dtype='float32')
    for i in range(len(adj_list)):
        nodes = adj_list[i]
        for each in nodes:
            adj_mat[i, int(each)] = 1
    assert np.allclose(adj_mat, adj_mat.T)
    x, y = np.where(adj_mat == 1)
    adj_index = np.array(np.vstack((x, y)))
    return [feat_mat, adj_index]


def FeatureExtract(drug_feature):
    drug_data = [[] for item in range(len(drug_feature))]
    for i in range(len(drug_feature)):
        feat_mat, adj_list, _ = drug_feature.iloc[i]
        drug_data[i] = CalculateGraphFeat(feat_mat, adj_list)
    return drug_data

class GraphDataset(InMemoryDataset):
    def __init__(self, graphs_dict, transform=None):
        """
        Initialize the dataset.
        :param graphs_dict: A dictionary containing graph data, where each graph is a list containing features and adjacency indices.
        :param transform: Optional graph data transformation function.
        """
        super(GraphDataset, self).__init__(transform=transform)
        self.graphs_dict = graphs_dict
        self.data_list = self._process_graphs()

    def _process_graphs(self):
        """
        Convert graphs_dict to a list of torch_geometric.data.Data objects.
        """
        data_list = []
        for feat_mat, adj_index in self.graphs_dict:
            x = torch.tensor(feat_mat, dtype=torch.float)  # Node features
            edge_index = torch.tensor(adj_index, dtype=torch.long)  # Edge indices
            data = Data(x=x, edge_index=edge_index)
            data_list.append(data)
        return data_list

    def __len__(self):
        """
        Return the size of the dataset.
        """
        return len(self.data_list)

    def __getitem__(self, idx):
        """
        Return graph data by index.
        """
        return self.data_list[idx]


def collate(batch):
    return Batch.from_data_list(batch)

# Transform the data into inputs
def process(drug_feature, img_array_stack, Gene_network,data_new, batch_size_celllines, batch_size_drugs):
    # construct cell line-drug response pairs
    cellineid = list(set([item[0] for item in data_new]))
    cellineid.sort()
    pubmedid = list(set([item[1] for item in data_new]))
    pubmedid.sort()
    cellmap = list(zip(cellineid, list(range(len(cellineid)))))
    pubmedmap = list(zip(pubmedid, list(range(len(cellineid), len(cellineid) + len(pubmedid)))))
    cellline_num = np.squeeze([[j[1] for j in cellmap if i[0] == j[0]] for i in data_new])
    pubmed_num = np.squeeze([[j[1] for j in pubmedmap if i[1] == j[0]] for i in data_new])
    IC_num = np.squeeze([i[2] for i in data_new])
    allpairs = np.vstack((cellline_num, pubmed_num, IC_num)).T
    allpairs = allpairs[allpairs[:, 2].argsort()]

    # process drug feature
    pubid = [item[0] for item in pubmedmap]
    drug_feature = pd.DataFrame(drug_feature).T
    drug_feature = drug_feature.loc[pubid]
    atom_shape = drug_feature[0][0].shape[-1]
    drug_data = FeatureExtract(drug_feature)

    # Create GraphDataset object
    graph_dataset = GraphDataset(graphs_dict=drug_data)
    # Create DataLoader object
    drug_set = DataLoader(
        dataset=graph_dataset,
        collate_fn=collate,
        batch_size=batch_size_drugs,
        shuffle=False,
        num_workers=0
    )
    #drug_set = Data.DataLoader(dataset=GraphDataset(graphs_dict=drug_data), collate_fn=collate, batch_size=batch_size_drugs, shuffle=False, num_workers=0)

    # Process image features
    img_tensor = torch.tensor(img_array_stack, dtype=torch.float32).cuda()
    batch_size, height, width, channels = img_tensor.shape
    net_n = BiMamba2_2D(channels, 128, 32).cuda()
    net_n.eval()
    img_tensor = img_tensor.permute(0, 3, 1, 2)
    #print(img_tensor.shape)#torch.Size([924, 3, 18, 18])
    # Create DataLoader
    cellline_set =DataLoader(
        dataset=TensorDataset(img_tensor),
        batch_size=batch_size_celllines,
        shuffle=False,
        num_workers=0
    )

    all_nodes = set(Gene_network['NodeName']).union(*Gene_network['Nebir'].str.split(','))
    node_to_index = {node: idx for idx, node in enumerate(all_nodes)}
    # Build edge list (edge_index) and edge type (edge_type)
    edge_index = []
    edge_type = []
    for _, row in Gene_network.iterrows():
        src = node_to_index[row['NodeName']]
        neighbors = row['Nebir'].split(',')
        for neighbor in neighbors:
            if neighbor in node_to_index:  # Ensure neighbor node is in index mapping
                dst = node_to_index[neighbor]
                edge_index.append([src, dst])

                # Assume edge type is stored in the "EdgeType" column
                if 'EdgeType' in Gene_network.columns:
                    edge_type.append(row['EdgeType'])
                else:
                    edge_type.append(0)
    # Convert to PyTorch tensors
    genedata = torch.tensor(edge_index, dtype=torch.long).t()  # Transpose to [2, num_edges]
    gene_node_to_index = torch.tensor(edge_type, dtype=torch.long)  # Edge type tensor
    # Create node features
    num_nodes = len(node_to_index)
    gene_x = torch.eye(num_nodes, dtype=torch.float)  # Identity matrix, one-hot encoding feature for each node
    print("Processing complete") # Translated "完成process"

    return drug_set, cellline_set, allpairs, atom_shape, img_tensor, gene_x, genedata, gene_node_to_index


def cmask(num, train_ratio, valid_ratio, seed):
    mask = np.zeros(num)
    mask[0:int(train_ratio * num)] = 0
    mask[int(train_ratio * num):int((train_ratio+valid_ratio) * num)] = 1
    mask[int((train_ratio + valid_ratio) * num):] = 2
    np.random.seed(seed)
    np.random.shuffle(mask)
    train_mask = (mask == 0)
    valid_mask = (mask == 1)
    test_mask = (mask == 2)
    return train_mask, valid_mask, test_mask


# Split the response into train/valid/test set
def process_label_random(allpairs, nb_celllines, nb_drugs, train_ratio=0.6, valid_ratio=0.2, seed=100):
    # split into positive and negative pairs
    pos_pairs = allpairs[allpairs[:, 2] == 1]
    neg_pairs = allpairs[allpairs[:, 2] == -1]
    pos_num = len(pos_pairs)
    neg_num = len(neg_pairs)

    # random
    train_mask, valid_mask, test_mask = cmask(len(allpairs), train_ratio, valid_ratio, seed)
    train = allpairs[train_mask][:, 0:3]
    valid = allpairs[valid_mask][:, 0:3]
    test = allpairs[test_mask][:, 0:3]

    train_edge = np.vstack((train, train[:, [1, 0, 2]]))
    train[:, 1] -= nb_celllines
    test[:, 1] -= nb_celllines
    valid[:, 1] -= nb_celllines

    train_mask = coo_matrix((np.ones(train.shape[0], dtype=bool), (train[:, 0], train[:, 1])), shape=(nb_celllines, nb_drugs)).toarray()
    valid_mask = coo_matrix((np.ones(valid.shape[0], dtype=bool), (valid[:, 0], valid[:, 1])), shape=(nb_celllines, nb_drugs)).toarray()
    test_mask = coo_matrix((np.ones(test.shape[0], dtype=bool), (test[:, 0], test[:, 1])), shape=(nb_celllines, nb_drugs)).toarray()

    pos_pairs[:, 1] -= nb_celllines
    neg_pairs[:, 1] -= nb_celllines
    label_pos = coo_matrix((np.ones(pos_pairs.shape[0]), (pos_pairs[:, 0], pos_pairs[:, 1])), shape=(nb_celllines, nb_drugs)).toarray()
    label_pos = torch.from_numpy(label_pos).type(torch.FloatTensor).view(-1)

    return train_mask, valid_mask, test_mask, train_edge, label_pos