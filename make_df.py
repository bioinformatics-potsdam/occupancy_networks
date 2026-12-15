import os
import sys
import glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler


def is_numeric_or_list(col):
    # keep normal numeric columns
    if np.issubdtype(col.dtype, np.number):
        return True
    # check if it's a list-of-numbers column
    return col.apply(lambda x: isinstance(x, (list, np.ndarray))).all()


seed = 0

### model path
path = '/work/masoomy/Apps/occupancy_networks/out/'+str(seed)+'_air-method-onet-input_type-voxels-dim-3-input_length-64-points_subsample-1024-decoder-cbatchnorm2-encoder-coordvoxel_simple-encoder_latent-simple-c_dim-512-z_dim-0-batch_size-64-n_epochs-200-threshold-0.4/eval'
split = 'test' # 'train', 'val', 'test'

files = glob.glob(os.path.join(path, str(seed)+'_'+split+'*.pkl'))

df = pd.read_pickle(files[0])  # first file

df['genotype'] = df['modelname'].str.split('_').str[0]
df['replicate'] = df['modelname'].str.split('_').str[1]
df['sample'] = df['modelname'].str.split('_').str[-2:].str.join('_')

expanded = df['c'].apply(pd.Series)
expanded.columns = [f"f{i}" for i in range(expanded.shape[1])]
df = pd.concat([df.drop(columns=['c']), expanded], axis=1)

cols = ['genotype', 'replicate', 'sample'] + expanded.columns.tolist()
df = df[cols]

df.to_csv(os.path.join(path, split+'_FV.csv'), index=False)

sys.exit()

# stack vectors into matrix
C = np.stack(df['c'].values)
C = C.reshape(C.shape[0], -1)

### pca
#pca = PCA(n_components=2)
#C_2d = pca.fit_transform(C)

### tsne
C = StandardScaler().fit_transform(C)
tsne = TSNE(n_components=2, perplexity=30, random_state=42)
C_2d = tsne.fit_transform(C)

df['pc1'] = C_2d[:, 0]
df['pc2'] = C_2d[:, 1]

plt.scatter(df['pc1'], df['pc2'], c=df['genotype'], cmap='tab10', alpha=0.7)
plt.xlabel("#1")
plt.ylabel("#2")
plt.title("c embeddings colored by genotype")
plt.colorbar(label="genotype")
plt.tight_layout()
plt.savefig(os.path.join(path, 'pcs.jpg'))
plt.close()

print('done.')
